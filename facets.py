import argparse
import csv
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from joblib import dump, load
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from benchmark import gold_documents, metrics
from compact_quotes import DESTINATION as COMPACT, compact
from prepare import OUT, ROOT, load_json, write_json
from quotes import (
    CAP, DESTINATION as QUOTES, BriefContext, allocate, bigrams, create_option, fact_ci,
    features_for_excerpt, prepare_fold, resources, score_groups,
)
from retrieval import canonical, lexemes

DESTINATION = OUT / "facets"
SPLIT = re.compile(
    r"\s*(?:;|\b(?:while|whereas|versus|compared (?:to|with))\b|"
    r",\s*(?=(?:and|whereas|while|was|were|is|are|did|does|do|how|what|which|who|according)\b)|"
    r"\band\s+(?=(?:the|in|according to|does|did|was|were|which|a)\b))\s*",
    re.I,
)
FOCUS = re.compile(r"^(?:and\s+)?(?:was|were|is|are|did|does|do|how|what|which|who|can|would)\b", re.I)


@dataclass(frozen=True)
class Part:
    words: frozenset
    pairs: frozenset
    prefixes: frozenset
    sources: frozenset


def prefix(word):
    return word[:6] if len(word) >= 7 else word


def contains_phrase(text, phrase):
    return bool(phrase) and f" {phrase} " in f" {text} "


def part(text, names):
    words = lexemes(text)
    normal = canonical(text)
    return Part(frozenset(words), bigrams(words), frozenset(map(prefix, words)),
                frozenset(name for name, key in names if contains_phrase(normal, key)))


def question_parts(question, source_names):
    names = [(name, canonical(name)) for name in source_names]
    segments = [value.strip(" ,?;") for value in SPLIT.split(question)]
    segments = [value for value in segments if len(set(lexemes(value))) >= 3]
    if len(segments) < 2:
        return []
    pieces = [part(value, names) for value in segments]
    tail = pieces[-1]
    if len(pieces) > 2 and FOCUS.search(segments[-1]) and not tail.sources:
        pieces = [
            Part(item.words | tail.words, item.pairs | tail.pairs,
                 item.prefixes | tail.prefixes, item.sources)
            for item in pieces[:-1]
        ]
    return list(dict.fromkeys(pieces))


def preferred(parts, source):
    explicit = [item for item in parts if source in item.sources]
    return explicit or [item for item in parts if not item.sources] or parts


def matching(terms, pairs, stems, item, weights):
    matched = sum(weights.get(word, 1.0) for word in sorted(terms & item.words))
    phrase_hits = len(pairs & item.pairs)
    partial = len(stems & item.prefixes)
    total = sum(weights.get(word, 1.0) for word in sorted(item.words))
    return matched, phrase_hits, partial, matched / max(total, 1.0)


def facet_score(features):
    exact, phrase, partial, normalized = features
    return exact + 1.5 * phrase + .38 * partial + 2.0 * normalized


def focused_candidates(entries, focused, weights):
    pool = {}
    for item in focused:
        ranked = []
        for entry in entries:
            found = matching(entry.terms, entry.bigrams, frozenset(map(prefix, entry.terms)), item, weights)
            ranked.append((facet_score(found), entry))
        ranked.sort(key=lambda pair: (-pair[0], pair[1].position, pair[1].length))
        for width in (34, 52, 70, 82):
            best = next((entry for score, entry in ranked if entry.length <= width and score > 0), None)
            if best:
                pool.setdefault(best.text, best)
    return list(pool.values())


def extra_features(text, parts, focused, weights, found_by_facet):
    words = lexemes(text)
    terms, pairs, stems = frozenset(words), bigrams(words), frozenset(map(prefix, words))
    if not parts:
        return (0.0,) * 12
    best = max((matching(terms, pairs, stems, item, weights) for item in focused), key=facet_score)
    all_matches = [matching(terms, pairs, stems, item, weights) for item in parts]
    strongest = max(all_matches, key=facet_score)
    return (*best, *strongest, len(parts), sum(match[0] > 0 for match in all_matches),
            float(any(item.sources for item in focused)), float(found_by_facet))


def expand(rows, articles, retriever, sentences, weights):
    context = BriefContext()
    result = []
    counts = []
    for row in rows:
        parts = question_parts(row.question, retriever.graph.named_sources(row.question))
        full = set(lexemes(row.question))
        pairs = bigrams(lexemes(row.question))
        counts.append(len(parts))
        groups = []
        for rank, group in enumerate(row.options):
            doc = group[0].article
            article = articles[doc]
            local = preferred(parts, article["source"])
            options = {}
            for original in group:
                body = original.block.partition("\n")[2]
                enriched = extra_features(body, parts, local, weights, False)
                options[original.block] = replace(original, features=original.features + enriched)
            header = group[0].block.partition("\n")[0]
            probability = group[0].features[5]
            for sentence in focused_candidates(sentences[doc], local, weights):
                length = sentence.length
                features = matching(sentence.terms, sentence.bigrams,
                                    frozenset(map(prefix, sentence.terms)),
                                    Part(frozenset(full), pairs, frozenset(map(prefix, full)), frozenset()),
                                    weights)
                original_features = (features[0], features[1], features[0] / max(1, np.sqrt(length)),
                                     len(sentence.terms & full))
                item = create_option(doc, header, sentence.text, context, original_features,
                                     probability, rank, "sentence", sentence.position, sentence.pair)
                if item.block not in options:
                    enriched = extra_features(sentence.text, parts, local, weights, True)
                    options[item.block] = replace(item, features=item.features + enriched,
                                                  kind="facet_sentence")
                else:
                    current = options[item.block]
                    options[item.block] = replace(current, features=(*current.features[:-1], 1.0))
            groups.append(list(options.values()))
        result.append(replace(row, options=groups))
    return result, counts


def fit(rows, queries, articles):
    ids_by_url = {article["url"]: i for i, article in enumerate(articles)}
    data, labels = [], []
    for row in rows:
        refs = defaultdict(list)
        for evidence in queries[row.index]["evidence_list"]:
            refs[ids_by_url[evidence["url"]]].append(f" {canonical(evidence['fact'])} ")
        for group in row.options:
            for item in group:
                data.append(item.features)
                labels.append(any(ref in f" {item.facts} " for ref in refs[item.article]))
    y = np.array(labels)
    weights = np.where(y, (1 - y.mean()) / y.mean(), 1)
    model = HistGradientBoostingClassifier(
        max_iter=110, max_leaf_nodes=19, min_samples_leaf=65, l2_regularization=1.5,
        early_stopping=False, random_state=42,
    )
    model.fit(np.array(data), y, sample_weight=weights)
    print(f"Fitted facet scorer on {len(y)} excerpt variants ({int(y.sum())} with evidence)", flush=True)
    return model


def predictions(model, rows, columns=None):
    options = [option for row in rows for group in row.options for option in group]
    probabilities = iter(model.predict_proba([item.features[:columns] for item in options])[:, 1])
    return [[np.fromiter((next(probabilities) for _ in group), dtype=float, count=len(group))
             for group in row.options] for row in rows]


def pick(row, scores, config, context):
    chosen = allocate(row, scores, config["penalty"], config["stay_bonus"])
    used = context.count(context.prompt(row.question, [option.block for option in chosen]))
    return [group[0] for group in row.options] if used > CAP else chosen


def pack(rows, expanded, counts, prior, prior_extended, next_scores, config, baseline_cfg, articles):
    context = BriefContext()
    output = []
    for original, row, count, current_scores, old_scores, new_scores in zip(
        rows, expanded, counts, prior, prior_extended, next_scores,
    ):
        if count < config["min_parts"] or config["blend"] == 0:
            chosen = pick(original, current_scores, baseline_cfg, context)
        else:
            blend = config["blend"]
            scores = [(1 - blend) * old + blend * new for old, new in zip(old_scores, new_scores)]
            chosen = pick(row, scores, config, context)
        format_name, _, evidence, tokens = compact(row.question, chosen, articles, context)
        assert tokens <= CAP
        references = row.references
        normalized = f" {canonical(evidence)} "
        output.append({
            "id": row.index, "articles": [choice.article for choice in chosen], "tokens": tokens,
            "fact_recall": (sum(f" {reference} " in normalized for reference in references) / len(references)
                            if references else None),
            "parts": count, "format": format_name, "facet_excerpts": sum(x.kind == "facet_sentence" for x in chosen),
        })
    return output


def summarize(rows, gold):
    tokens = [row["tokens"] for row in rows]
    facts = [row["fact_recall"] for row in rows if row["fact_recall"] is not None]
    rankings = metrics({row["id"]: row["articles"] for row in rows}, gold, [row["id"] for row in rows])
    return {
        **rankings, "exact_fact_recall": float(np.mean(facts)) if facts else None,
        "mean_tokens": float(np.mean(tokens)), "max_tokens": max(tokens),
        "p95_tokens": float(np.percentile(tokens, 95)), "n": len(rows),
        "n_with_parts": sum(row["parts"] >= 2 for row in rows),
        "n_using_facet_excerpts": sum(row["facet_excerpts"] > 0 for row in rows),
    }


def select(inputs, baseline_cfg, articles, gold):
    candidates = []
    for blend, penalty, count in product((.35, .65, 1.), (.0008, .0015, .0025), (2, 3)):
        settings = {"blend": blend, "penalty": penalty, "stay_bonus": 0.0, "min_parts": count}
        score = summarize(pack(*inputs, settings, baseline_cfg, articles), gold)
        candidates.append((settings, score))
    return max(candidates, key=lambda pair: (pair[1]["exact_fact_recall"], -pair[1]["mean_tokens"]))


def type_breakdown(base, after, queries):
    groups = defaultdict(list)
    for before, current in zip(base, after):
        if before["fact_recall"] is not None:
            groups[queries[before["id"]]["question_type"]].append(
                (before["fact_recall"], current["fact_recall"]),
            )
    return {
        kind: {"n": len(values), "baseline": float(np.mean(values, axis=0)[0]),
               "facet": float(np.mean(values, axis=0)[1])}
        for kind, values in sorted(groups.items())
    }


def save_results(base, after, config, validation, gold, queries):
    with (COMPACT / "predictions.csv").open(encoding="utf-8") as file:
        compact_reference = {int(row["id"]): row for row in csv.DictReader(file)}
    for left, right in zip(base, after):
        stored = compact_reference[left["id"]]
        assert left["articles"] == right["articles"] == list(map(int, stored["articles"].split()))
        assert left["tokens"] == int(stored["tokens"])
        if left["fact_recall"] is not None:
            assert abs(left["fact_recall"] - float(stored["quote_recall"])) < 1e-12
    with (DESTINATION / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("id", "parts", "articles", "old_tokens", "new_tokens",
                                                  "old_recall", "new_recall", "facet_excerpts"))
        writer.writeheader()
        for before, current in zip(base, after):
            writer.writerow({
                "id": current["id"], "parts": current["parts"], "articles": " ".join(map(str, current["articles"])),
                "old_tokens": before["tokens"], "new_tokens": current["tokens"],
                "old_recall": before["fact_recall"], "new_recall": current["fact_recall"],
                "facet_excerpts": current["facet_excerpts"],
            })
    results = {
        "baseline": summarize(base, gold), "facet": summarize(after, gold),
        "validation": validation, "policy": config, "paired_citation_interval": fact_ci(base, after, gold),
        "by_type": type_breakdown(base, after, queries),
    }
    write_json(DESTINATION / "results.json", results)
    return results


def render_report(result):
    old, new = result["baseline"], result["facet"]
    change = result["paired_citation_interval"]
    low, high = change["ci95"]
    lines = [
        "# Поиск выдержек по частям вопроса",
        "",
        "Списки статей зафиксированы для каждого из 639 контрольных вопросов. Сравнивается только "
        "выбор выдержек. Исходная версия ранжирует выдержки по вопросу целиком. Новая версия также "
        "ищет полные предложения по отдельным частям вопроса и связывает части с явно упомянутыми "
        "издателями. Список статей и лимит 450 WordPiece-токенов одинаковы у обеих версий.",
        "",
        "Ранжировщик выдержек обучен на dev. Вес новых признаков, порог включения декомпозиции и штраф "
        "за токены подобраны на отдельной групповой части dev. Контрольный сплит уже использовался "
        "в предыдущих экспериментах. Качество ответов генератора здесь не измерялось.",
        "",
        "| Режим | Токены, среднее | Максимум | Recall статей | Recall точных цитат |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, item in (("Искомые выдержки по всему вопросу", old), ("По всему вопросу и по частям", new)):
        lines.append(f"| {label} | {item['mean_tokens']:.1f} | {item['max_tokens']} | "
                     f"{100 * item['recall']:.2f}% | {100 * item['exact_fact_recall']:.2f}% |")
    lines += [
        "",
        f"Изменение Recall точных цитат {100 * change['delta']:+.2f} п.п., "
        f"95%-й парный групповой bootstrap-интервал [{100 * low:+.2f}; {100 * high:+.2f}] п.п. "
        f"Новые выдержки, найденные только по отдельной части вопроса, вошли в контекст "
        f"для {new['n_using_facet_excerpts']} вопросов.",
    ]
    if "by_type" in result:
        lines += [
            "",
            "| Тип вопроса | Число вопросов | Recall цитат до | Recall цитат после |",
            "|---|---:|---:|---:|",
        ]
        for kind, row in result["by_type"].items():
            lines.append(f"| {kind} | {row['n']} | {100 * row['baseline']:.2f}% | {100 * row['facet']:.2f}% |")
    lines += [
        "",
        "[Результаты JSON](../artifacts/facets/results.json) · "
        "[Проверка по каждому вопросу CSV](../artifacts/facets/predictions.csv)",
        "",
        "Повторить измерение можно командой python -B -X utf8 facets.py.",
        "",
        "Повторить измерение можно командой python -B -X utf8 facets.py.",
    ]
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    (output / "facets.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run():
    articles, queries, retriever, policy, sentences, weights = resources()
    gold = gold_documents(articles, queries)
    split = load_json(OUT / "split.json")
    vectors = np.load(OUT / "query_vectors.npy")
    baseline_cfg = load_json(QUOTES / "frozen.json")
    baseline_model = load(QUOTES / "scorer.joblib")
    dimensions = baseline_model.n_features_in_
    original = prepare_fold(retriever, queries, split["dev"], vectors, sentences, weights, policy)
    extended, counts = expand(original, articles, retriever, sentences, weights)
    print("Dev question parts and excerpt candidates prepared", flush=True)
    groups = [",".join(map(str, sorted(gold[row.index]))) if gold[row.index] else f"null:{row.index}"
              for row in original]
    labels = [queries[row.index]["question_type"] for row in original]
    train_ids, val_ids = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=63)
                              .split(np.zeros(len(original)), labels, groups))
    model = fit([extended[i] for i in train_ids], queries, articles)
    validation, facets, facets_count = ([sequence[i] for i in val_ids]
                                        for sequence in (original, extended, counts))
    validation_input = (
        validation, facets, facets_count, score_groups(baseline_model, validation),
        predictions(baseline_model, facets, dimensions), predictions(model, facets),
    )
    config, valid_metrics = select(validation_input, baseline_cfg, articles, gold)
    print(f"Frozen policy: {config}, dev metrics: {valid_metrics}", flush=True)
    del original, extended, validation, facets, validation_input
    DESTINATION.mkdir(exist_ok=True)
    dump(model, DESTINATION / "scorer.joblib", compress=3)
    write_json(DESTINATION / "frozen.json", config)
    original = prepare_fold(retriever, queries, split["test"], vectors, sentences, weights, policy)
    extended, counts = expand(original, articles, retriever, sentences, weights)
    inputs = (original, extended, counts, score_groups(baseline_model, original),
              predictions(baseline_model, extended, dimensions), predictions(model, extended))
    baseline = pack(*inputs, {**config, "blend": 0}, baseline_cfg, articles)
    updated = pack(*inputs, config, baseline_cfg, articles)
    result = save_results(baseline, updated, config, valid_metrics, gold, queries)
    render_report(result)
    print("Test results:", result, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    run()
