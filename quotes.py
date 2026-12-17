import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from joblib import dump, load
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from adaptive import DESTINATION as ADAPTIVE, TIME_CUES, graph_rank, pct
from benchmark import TOP, Context, gold_documents, metrics
from bounded import DESTINATION as BOUNDED, WindowPolicy, relevant_windows
from followup import BriefContext
from prepare import BOUNDARY, OUT, ROOT, datasets, load_json, write_json
from retrieval import Retriever, canonical, lexemes

DESTINATION = OUT / "quotes"
CAP = 450
LENGTH_OPTIONS = (25, 36, 48, 64, 82)


@dataclass(frozen=True)
class Sentence:
    text: str
    terms: frozenset
    bigrams: frozenset
    length: int
    position: float
    pair: bool


@dataclass(frozen=True)
class Option:
    article: int
    block: str
    tokens: int
    facts: str
    features: tuple
    kind: str


@dataclass
class Query:
    index: int
    question: str
    options: list
    references: list
    prefix_tokens: int


def bigrams(words):
    return frozenset(zip(words, words[1:]))


def sentence_index(articles, context):
    corpus = []
    for article in articles:
        sentences = BOUNDARY.split(" ".join(article["body"].split()))
        entries = []
        seen = set()
        for i, current in enumerate(sentences):
            neighbors = (current, f"{current} {sentences[i + 1]}") if i + 1 < len(sentences) else (current,)
            for pair, text in enumerate(neighbors):
                if text in seen:
                    continue
                words = lexemes(text)
                if len(words) < 3:
                    continue
                tokens = context.count(text)
                if tokens > LENGTH_OPTIONS[-1]:
                    continue
                seen.add(text)
                entries.append(Sentence(text, frozenset(words), bigrams(words), tokens,
                                        i / max(1, len(sentences) - 1), bool(pair)))
        corpus.append(entries)
    return corpus


def overlap(terms, pairs, query_words, query_pairs, weights, length):
    match = terms.intersection(query_words)
    rarity = sum(weights.get(term, 1.0) for term in sorted(match))
    phrase_hits = len(pairs.intersection(query_pairs))
    density = rarity / max(1, np.sqrt(length))
    return rarity, phrase_hits, density, len(match)


def complete_options(entries, words, pairs, weights):
    ranked = []
    for entry in entries:
        rarity, phrase, density, matched = overlap(
            entry.terms, entry.bigrams, words, pairs, weights, entry.length,
        )
        value = rarity + 2.0 * phrase + .3 * density
        ranked.append((float(value), entry, (rarity, phrase, density, matched)))
    ranked.sort(key=lambda item: (-item[0], item[1].position, item[1].length))
    seen = set()
    options = []
    for limit in LENGTH_OPTIONS:
        count = 0
        for _, entry, features in ranked:
            if entry.length > limit or entry.text in seen:
                continue
            seen.add(entry.text)
            options.append((entry, features))
            count += 1
            if count == 2:
                break
    return options


def create_option(doc, header, quote, context, features, probability, rank, kind,
                  position=0.0, pair=False):
    block = f"{header}\n{quote}"
    tokens = context.count(block)
    return Option(
        doc, block, tokens, canonical(quote),
        (*features, tokens, float(probability), rank, position, float(pair),
         float(kind == "bounded"), float(kind == "legacy"), float(kind == "sentence")),
        kind,
    )


def features_for_excerpt(quote, context, words, pairs, weights):
    terms = lexemes(quote)
    return overlap(set(terms), bigrams(terms), words, pairs, weights, context.count(quote))


def article_options(retriever, context, standard, sentences, weights, signals,
                    question, row, doc, probability, rank, width):
    article = retriever.articles[doc]
    question_terms = lexemes(question)
    words, pairs = set(question_terms), bigrams(question_terms)
    chunk = retriever.chunks[retriever.pick(signals, row, doc, "graphrag")]["text"]
    header = f"[{doc}] {article['source']}"
    if TIME_CUES.search(question):
        header += f" {article['published_at'][:10]}"
    windows = relevant_windows(chunk, words, weights, context.tokenizer)
    original = windows[width]
    legacy = standard.snippet(article, chunk, doc, words, True).partition("\n")[2]
    result = []
    for kind, body in (("bounded", original), ("legacy", legacy), ("short_window", windows[32])):
        features = features_for_excerpt(body, context, words, pairs, weights)
        result.append(create_option(doc, header, body, context, features, probability, rank, kind))
    for entry, features in complete_options(sentences[doc], words, pairs, weights):
        result.append(create_option(doc, header, entry.text, context, features, probability, rank,
                                    "sentence", entry.position, entry.pair))
    unique = {}
    for option in result:
        unique.setdefault(option.block, option)
    return list(unique.values())


def prepare_fold(retriever, queries, ids, vectors, sentences, weights, policy):
    context, standard = BriefContext(), Context()
    questions = [queries[i]["query"] for i in ids]
    signals = retriever.signals(questions, vectors[ids])
    order, probabilities = graph_rank(retriever, signals, questions)
    caps, widths = policy.caps(probabilities), policy.widths()
    output = []
    for row, i in enumerate(ids):
        questions_refs = queries[i]["evidence_list"]
        refs = [canonical(item["fact"]) for item in questions_refs]
        question = questions[row]
        prefix = context.count(context.prompt(question, []))
        groups, used = [], prefix
        for rank, (doc, probability, width) in enumerate(zip(order[row], probabilities[row], widths)):
            if rank >= caps[row]:
                break
            options = article_options(retriever, context, standard, sentences, weights, signals,
                                      question, row, int(doc), probability, rank, width)
            if used + options[0].tokens <= policy.budget:
                used += options[0].tokens
                groups.append(options)
        output.append(Query(i, question, groups, refs, prefix))
    return output


def train(rows, queries, articles):
    url_to_doc = {article["url"]: i for i, article in enumerate(articles)}
    data, labels = [], []
    for row in rows:
        refs_by_doc = defaultdict(list)
        for ref in queries[row.index]["evidence_list"]:
            refs_by_doc[url_to_doc[ref["url"]]].append(f" {canonical(ref['fact'])} ")
        for group in row.options:
            for item in group:
                excerpt = f" {item.facts} "
                data.append(item.features)
                labels.append(any(ref in excerpt for ref in refs_by_doc[item.article]))
    y = np.array(labels)
    weights = np.where(y, (1 - y.mean()) / y.mean(), 1)
    model = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=15, min_samples_leaf=65,
                                           l2_regularization=1.5, early_stopping=False, random_state=42)
    model.fit(np.array(data), y, sample_weight=weights)
    print(f"Trained excerpt scorer on {len(y)} variants, {y.sum()} with reference evidence", flush=True)
    return model


def score_groups(model, rows):
    options = [option for row in rows for group in row.options for option in group]
    probabilities = iter(model.predict_proba([item.features for item in options])[:, 1])
    return [[np.fromiter((next(probabilities) for _ in group), dtype=float, count=len(group))
             for group in row.options] for row in rows]


def allocate(row, scores, penalty, stay_bonus):
    room = CAP - row.prefix_tokens
    values = np.full(room + 1, -np.inf)
    values[0] = 0.0
    trace = []
    for group, utilities in zip(row.options, scores):
        next_values = np.full(room + 1, -np.inf)
        choices = np.full(room + 1, -1, dtype=np.int16)
        for idx, (option, utility) in enumerate(zip(group, utilities)):
            price = option.tokens
            if price > room:
                continue
            score = utility - penalty * price + stay_bonus * (idx == 0)
            candidates = values[:room + 1 - price] + score
            best = candidates > next_values[price:]
            np.copyto(next_values[price:], candidates, where=best)
            np.copyto(choices[price:], np.int16(idx), where=best)
        values = next_values
        trace.append(choices)
    remaining = int(values.argmax())
    if not np.isfinite(values[remaining]):
        raise ValueError(f"No feasible context for question {row.index}")
    selected = []
    for group, choices in zip(reversed(row.options), reversed(trace)):
        index = int(choices[remaining])
        selected.append(group[index])
        remaining -= group[index].tokens
    return list(reversed(selected))


def measure(rows, scores=None, config=None):
    context = BriefContext()
    records = []
    for ordinal, row in enumerate(rows):
        chosen = ([group[0] for group in row.options] if scores is None else
                  allocate(row, scores[ordinal], config["penalty"], config["stay_bonus"]))
        excerpts = [option.block for option in chosen]
        used = context.count(context.prompt(row.question, excerpts))
        if used > CAP:
            chosen = [group[0] for group in row.options]
            excerpts = [option.block for option in chosen]
            used = context.count(context.prompt(row.question, excerpts))
        assert used <= CAP
        evidence = "\n".join(excerpts)
        normalized = f" {canonical(evidence)} "
        records.append({
            "id": row.index, "articles": [option.article for option in chosen],
            "tokens": used, "kinds": [option.kind for option in chosen],
            "fact_recall": (sum(f" {ref} " in normalized for ref in row.references) / len(row.references)
                            if row.references else None),
        })
    return records


def summarize(records, gold):
    counts = [row["tokens"] for row in records]
    quality = metrics({row["id"]: row["articles"] for row in records}, gold, [row["id"] for row in records])
    facts = [row["fact_recall"] for row in records if row["fact_recall"] is not None]
    return {
        **quality, "exact_fact_recall": float(np.mean(facts)),
        "mean_tokens": float(np.mean(counts)), "p95_tokens": float(np.percentile(counts, 95)),
        "max_tokens": max(counts), "n": len(records), "n_answerable": len(facts),
        "excerpt_types": dict(Counter(kind for row in records for kind in row["kinds"])),
    }


def choose_on_dev(rows, predicted, gold):
    probes = []
    for penalty in (.0, .0006, .0015, .003):
        for stay in (.0, .025, .06):
            config = {"penalty": penalty, "stay_bonus": stay}
            metric = summarize(measure(rows, predicted, config), gold)
            probes.append((config, metric))
    return max(probes, key=lambda pair: (pair[1]["exact_fact_recall"], -pair[1]["mean_tokens"]))


def fact_ci(base, after, gold):
    groups = defaultdict(list)
    for first, second in zip(base, after):
        if first["fact_recall"] is not None:
            groups[gold[first["id"]]].append(second["fact_recall"] - first["fact_recall"])
    sizes = np.array([len(group) for group in groups.values()])
    totals = np.array([sum(group) for group in groups.values()])
    draws = np.random.default_rng(42).integers(len(totals), size=(2000, len(totals)))
    samples = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {"delta": float(totals.sum() / sizes.sum()), "ci95": np.quantile(samples, [.025, .975]).tolist()}


def save_predictions(first, second):
    with (DESTINATION / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["id", "articles", "old_tokens", "new_tokens", "old_exact_fact_recall",
                  "new_exact_fact_recall", "new_excerpt_types"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for old, new in zip(first, second):
            writer.writerow({
                "id": old["id"], "articles": " ".join(map(str, new["articles"])),
                "old_tokens": old["tokens"], "new_tokens": new["tokens"],
                "old_exact_fact_recall": old["fact_recall"], "new_exact_fact_recall": new["fact_recall"],
                "new_excerpt_types": " ".join(new["kinds"]),
            })


def write_report(result):
    comparison = [
        ("Прежний адаптивный с запасом по цитатам", result["adaptive_reference"]),
        ("Исходный потолок 450", result["bounded_reference"]),
        ("Полные предложения и перераспределение", result["test"]),
    ]
    lines = [
        "# Точные цитаты при жёстком бюджете",
        "",
        "Базовый список статей зафиксирован для каждого вопроса: использованы документы из "
        "режима с потолком 450 и Recall статей 94,19%. Менялись только выдержки из этих статей.",
        "",
        "Для каждого документа оценивались исходный отрывок, прежняя выборка предложений и "
        "полные предложения из всего текста. При упаковке выбиралась одна выдержка на статью "
        "с учётом общего бюджета. Исходный отрывок всегда оставался допустимым вариантом.",
        "",
        "Оценка выдержек обучена на части dev по совпадениям с эталонной цитатой. "
        "Штраф за длину и приоритет исходных выдержек подбирались на отдельной части dev. "
        "Вопросы с одинаковыми наборами эталонных URL "
        "оставались в одной группе. Затем правило проверено на прежних 639 контрольных "
        "вопросах. Эталонные цитаты контроля использовались при подсчёте Recall.",
        "",
        "| Режим | Токены, среднее | Токены, p95 | Recall статей | Recall точных цитат |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in comparison:
        lines.append(f"| {name} | {row['mean_tokens']:.1f} | {row['p95_tokens']:.1f} | "
                     f"{pct(row['recall'])} | {pct(row['exact_fact_recall'])} |")
    delta = result["fact_ci_vs_bounded"]
    low, high = delta["ci95"]
    lines += [
        "",
        f"Фактический максимум нового режима {result['test']['max_tokens']} токенов. "
        f"Все {result['test']['n']} списков статей сохранены. Изменение Recall точных цитат к режиму "
        f"с потолком 450 составило {100 * delta['delta']:+.2f} п.п., 95%-й парный групповой "
        f"bootstrap-интервал [{100 * low:+.2f}; {100 * high:+.2f}] п.п.",
        "",
        "Токены посчитаны одним токенизатором WordPiece, с инструкциями, вопросом и выдержками. "
        "Recall точных цитат измеряет буквальное совпадение нормализованной эталонной выдержки. "
        "Ответы LLM и выходные токены здесь отдельно не оценивались.",
        "",
        "[Результаты JSON](../artifacts/quotes/results.json) · "
        "[Изменения по каждому вопросу CSV](../artifacts/quotes/predictions.csv)",
        "",
        "Повторить измерение можно командой `python -B -X utf8 quotes.py`. "
        "Команда `python -B -X utf8 quotes.py --example 91` показывает готовый контекст "
        "и длину промпта для одного вопроса.",
    ]
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    (output / "quotes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def resources():
    articles, queries = datasets()
    retriever = Retriever(articles, load_json(OUT / "passages.json"), persist_graph=False)
    policy = WindowPolicy(**load_json(BOUNDED / "frozen.json")["bounded_coverage"])
    sentences = sentence_index(articles, BriefContext())
    weights = {word: retriever.bm25.idf[j] for word, j in retriever.bm25.encoder.vocabulary_.items()
               if " " not in word}
    return articles, queries, retriever, policy, sentences, weights


def run():
    articles, queries, retriever, policy, sentences, weights = resources()
    gold = gold_documents(articles, queries)
    split = load_json(OUT / "split.json")
    vectors = np.load(OUT / "query_vectors.npy")
    dev = prepare_fold(retriever, queries, split["dev"], vectors, sentences, weights, policy)
    print("Dev excerpt alternatives prepared", flush=True)
    groups = [",".join(map(str, sorted(gold[row.index]))) if gold[row.index] else f"null:{row.index}"
              for row in dev]
    labels = [queries[row.index]["question_type"] for row in dev]
    train_ids, validate_ids = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=63)
                                   .split(np.zeros(len(dev)), labels, groups))
    model = train([dev[i] for i in train_ids], queries, articles)
    validation = [dev[i] for i in validate_ids]
    config, prior = choose_on_dev(validation, score_groups(model, validation), gold)
    print(f"Frozen token allocation: {config}, dev metrics: {prior}", flush=True)
    del dev, validation
    DESTINATION.mkdir(exist_ok=True)
    dump(model, DESTINATION / "scorer.joblib", compress=3)
    write_json(DESTINATION / "frozen.json", config)
    test = prepare_fold(retriever, queries, split["test"], vectors, sentences, weights, policy)
    original = measure(test)
    after = measure(test, score_groups(model, test), config)
    with (BOUNDED / "predictions.csv").open(encoding="utf-8") as file:
        expected = {int(row["id"]): row for row in csv.DictReader(file)}
    for old, new in zip(original, after):
        record = expected[old["id"]]
        assert old["articles"] == new["articles"] == list(map(int, record["bounded_coverage_articles"].split()))
        assert old["tokens"] == int(record["bounded_coverage_tokens"])
    bounded = summarize(original, gold)
    previous = load_json(BOUNDED / "results.json")["bounded_coverage"]["test"]
    assert all(abs(bounded[k] - previous[k]) < 1e-10
               for k in ("recall", "exact_fact_recall", "mean_tokens"))
    result = {
        "bounded_reference": bounded, "adaptive_reference": load_json(ADAPTIVE / "results.json")["adaptive_quotes"]["test"],
        "test": summarize(after, gold), "validation": prior, "policy": config,
        "fact_ci_vs_bounded": fact_ci(original, after, gold),
    }
    write_json(DESTINATION / "results.json", result)
    save_predictions(original, after)
    write_report(result)
    print("Frozen test results:", result["test"], result["fact_ci_vs_bounded"], flush=True)


def example(i):
    articles, queries, retriever, policy, sentences, weights = resources()
    if not 0 <= i < len(queries):
        raise SystemExit(f"Example id must be between 0 and {len(queries) - 1}.")
    model = load(DESTINATION / "scorer.joblib")
    config = load_json(DESTINATION / "frozen.json")
    row, = prepare_fold(retriever, queries, [i], np.load(OUT / "query_vectors.npy"), sentences, weights, policy)
    chosen = allocate(row, score_groups(model, [row])[0], config["penalty"], config["stay_bonus"])
    context = BriefContext()
    prompt = context.prompt(row.question, [option.block for option in chosen])
    print(f"{context.count(prompt)} WordPiece tokens, article ids={[option.article for option in chosen]}")
    print(prompt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--example", type=int)
    options = parser.parse_args()
    run() if options.example is None else example(options.example)
