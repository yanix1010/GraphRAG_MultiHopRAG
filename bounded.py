import argparse
import csv
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from adaptive import DESTINATION as ADAPTIVE, TIME_CUES, candidates_by_layout, graph_rank, paired, pct
from benchmark import TOP, Context, gold_documents, metrics
from followup import BriefContext
from prepare import BOUNDARY, OUT, ROOT, datasets, load_json, write_json
from retrieval import WORD, Retriever, canonical, lexemes

DESTINATION = OUT / "bounded"
WIDTHS = (32, 44, 56, 70)
VARIANTS = ("legacy", *WIDTHS)
DIGITS = re.compile(r"[0-9]")


@dataclass(frozen=True)
class WindowPolicy:
    budget: int
    head: int | str
    tail: int | str
    head_count: int
    threshold: float
    floor: int
    extra: int

    def widths(self):
        return (self.head,) * self.head_count + (self.tail,) * (TOP - self.head_count)

    def caps(self, probabilities):
        return np.clip((probabilities >= self.threshold).sum(axis=1) + self.extra, self.floor, TOP)


def relevant_windows(passage, question_words, weights, tokenizer):
    encoding = tokenizer.encode(passage, add_special_tokens=False)
    if not encoding.ids:
        return dict.fromkeys(WIDTHS, "")
    offsets = encoding.offsets
    starts = [start for start, _ in offsets]
    ends = [end for _, end in offsets]
    words = list(WORD.finditer(passage))
    word_starts = {min(bisect_right(ends, word.start()), len(ends) - 1) for word in words}
    word_ends = {min(bisect_right(ends, word.end()), len(ends)) for word in words}
    boundary_matches = list(BOUNDARY.finditer(passage))
    sentence_starts = {0, *(bisect_right(ends, match.end()) for match in boundary_matches)}
    sentence_ends = {len(ends), *(bisect_right(ends, match.start()) for match in boundary_matches)}
    token_weights = np.zeros(len(ends))
    for word in words:
        term = word.group().casefold()
        if term in question_words:
            index = min(bisect_right(ends, word.start()), len(ends) - 1)
            weight = weights.get(term, 1.0)
            token_weights[index] += weight if not DIGITS.search(term) else weight * .85
    prefix = np.r_[0, np.cumsum(token_weights)]
    starts_to_try = sorted(word_starts | sentence_starts)
    preferred_ends = sorted(word_ends | sentence_ends)
    options = {}
    for width in WIDTHS:
        if len(ends) <= width:
            options[width] = passage
            continue
        best = (float("-inf"), 0, width)
        for start in starts_to_try:
            current = bisect_right(preferred_ends, start + width) - 1
            if current < 0:
                continue
            end = preferred_ends[current]
            if end - start < width * .55:
                continue
            for candidate in (end, *(stop for stop in sentence_ends if start + width * .55 <= stop < end)):
                score = (prefix[candidate] - prefix[start] + .55 * (start in sentence_starts)
                         + .55 * (candidate in sentence_ends) - .021 * (candidate - start))
                if score > best[0]:
                    best = (score, start, candidate)
        _, start, end = best
        options[width] = passage[starts[start]:ends[end - 1]].strip()
    return options


def prepare_fold(retriever, queries, ids, vectors, gold):
    standard, context = Context(), BriefContext()
    questions = [queries[i]["query"] for i in ids]
    signals = retriever.signals(questions, vectors[ids])
    order, probabilities = graph_rank(retriever, signals, questions)
    layouts = {variant: [] for variant in VARIANTS}
    weights = {word: retriever.bm25.idf[j] for word, j in retriever.bm25.encoder.vocabulary_.items()
               if " " not in word}
    for row, question in enumerate(questions):
        _, original = candidates_by_layout(retriever, standard, context, signals, row, question, order[row])
        layouts["legacy"].append(original)
        candidates = {width: [] for width in WIDTHS}
        terms = set(lexemes(question))
        keep_date = bool(TIME_CUES.search(question))
        for doc in order[row]:
            article = retriever.articles[doc]
            chunk = retriever.pick(signals, row, doc, "graphrag")
            passage = retriever.chunks[chunk]["text"]
            header = f"[{doc}] {article['source']}"
            if keep_date:
                header += f" {article['published_at'][:10]}"
            windows = relevant_windows(passage, terms, weights, context.tokenizer)
            for width, excerpt in windows.items():
                block = f"{header}\n{excerpt}"
                candidates[width].append((int(doc), block, context.count(block)))
        for width, records in candidates.items():
            layouts[width].append(records)
    facts = [[canonical(e["fact"]) for e in queries[i]["evidence_list"]] for i in ids]
    prefixes = np.array([context.count(context.prompt(question, [])) for question in questions])
    answerable = np.array([bool(gold[i]) for i in ids])
    denominators = np.array([max(1, len(gold[i])) for i in ids])
    hits = np.array([[doc in gold[i] for doc in docs] for i, docs in zip(ids, order)])
    bitmasks, lengths = {}, {}
    for layout, articles in layouts.items():
        lengths[layout] = np.array([[candidate[2] for candidate in row] for row in articles])
        bitmasks[layout] = np.array([
            [sum(1 << j for j, fact in enumerate(row_facts) if f" {fact} " in snippet)
             for snippet in (" " + canonical(item[1]) + " " for item in row)]
            for row, row_facts in zip(articles, facts)
        ], dtype=np.uint8)
    return questions, probabilities, layouts, lengths, bitmasks, facts, prefixes, answerable, denominators, hits


def simulate(fold, policy):
    _, probabilities, _, lengths, bitmasks, facts, prefixes, answerable, denominators, hits = fold
    cap = policy.caps(probabilities)
    used = prefixes.copy()
    good = np.zeros(len(used), dtype=np.int16)
    mask = np.zeros(len(used), dtype=np.uint8)
    for rank, width in enumerate(policy.widths()):
        cost = lengths[width][:, rank]
        accept = (rank < cap) & (used + cost <= policy.budget)
        used += cost * accept
        good += hits[:, rank] & accept
        mask |= bitmasks[width][:, rank] * accept
    fact_counts = np.array([max(1, len(row)) for row in facts])
    bitcounts = np.array([i.bit_count() for i in range(256)])
    return {
        "recall": float(np.mean((good / denominators)[answerable])),
        "exact_fact_recall": float(np.mean((bitcounts[mask] / fact_counts)[answerable])),
        "mean_tokens": float(np.mean(used)),
    }


def select(dev, reference):
    grid = [
        WindowPolicy(budget, head, tail, n, cutoff, floor, extra)
        for budget, head, tail, n, cutoff, floor, extra in product(
            (365, 390, 410, 430, 450), (44, 56, 70, "legacy"), (32, 44, 56, "legacy"),
            (2, 4), (.0, .55, .70, .82), (4, 6), (0, 1),
        )
    ]
    scored = [(policy, simulate(dev, policy)) for policy in grid]
    base = reference["baseline"]["dev"]
    prior = reference["adaptive_quotes"]["dev"]
    qualified = [(policy, point) for policy, point in scored if
                 point["recall"] >= base["recall"] + .003 and
                 point["exact_fact_recall"] >= base["exact_fact_recall"] and
                 point["mean_tokens"] <= base["mean_tokens"]]
    if not qualified:
        raise RuntimeError("No bounded policy met the baseline recall constraints on dev")
    output = {
        "bounded_economy": min(qualified, key=lambda pair: pair[1]["mean_tokens"]),
        "bounded_coverage": max(qualified, key=lambda pair: (pair[1]["recall"], pair[1]["exact_fact_recall"])),
    }
    past = [(policy, point) for policy, point in qualified if
            point["recall"] >= prior["recall"] and point["exact_fact_recall"] >= prior["exact_fact_recall"]]
    if past:
        output["bounded_both"] = min(past, key=lambda pair: pair[1]["mean_tokens"])
    print(f"Frozen {len(output)} policies from {len(grid)} dev trials: {output}", flush=True)
    return output


def evaluate(fold, policy, gold, ids):
    questions, probabilities, layouts, _, _, facts, *_ = fold
    caps, widths = policy.caps(probabilities), policy.widths()
    context = BriefContext()
    records, fact_hits = {}, []
    for row, i in enumerate(ids):
        variants = [layouts[width][row][rank] for rank, width in enumerate(widths)]
        docs, prompt, tokens = context.render(questions[row], variants, policy.budget, top_k=int(caps[row]))
        assert tokens <= policy.budget <= 450
        if facts[row]:
            excerpt = prompt.partition("\n\nExcerpts:\n")[2]
            normalized = f" {canonical(excerpt)} "
            fact_hits.append(sum(f" {fact} " in normalized for fact in facts[row]) / len(facts[row]))
        records[i] = {"articles": docs, "tokens": tokens, "limit": int(caps[row])}
    summary = metrics({i: row["articles"] for i, row in records.items()}, gold, ids)
    counts = [row["tokens"] for row in records.values()]
    summary.update({"mean_tokens": float(np.mean(counts)), "p95_tokens": float(np.percentile(counts, 95)),
                    "max_tokens": max(counts), "exact_fact_recall": float(np.mean(fact_hits)) if fact_hits else None,
                    "article_counts": dict(sorted(Counter(len(row["articles"]) for row in records.values()).items()))})
    return summary, records


def previous_predictions():
    with (ADAPTIVE / "predictions.csv").open(encoding="utf-8") as file:
        return {int(row["id"]): row for row in csv.DictReader(file)}


def shorter_prompt(question, excerpts, articles, context):
    instructions = "Use excerpts. Cite [IDs]. If unsupported, say Insufficient information."
    prefix = f"{instructions}\n{question}\n\n"
    plain = prefix + "\n".join(block for _, block in excerpts)
    if not excerpts:
        return plain, context.count(plain), False
    publishers = defaultdict(list)
    compact_blocks = []
    for doc, block in excerpts:
        header, _, body = block.partition("\n")
        source = articles[doc]["source"]
        label = f"[{doc}]"
        header_prefix = f"{label} {source}"
        if not header.startswith(header_prefix):
            raise ValueError(f"Unexpected source header for article {doc}")
        publishers[source].append(doc)
        compact_blocks.append(f"{label}{header.removeprefix(header_prefix)}\n{body}")
    publisher_lines = ["Publishers:"]
    for publisher, docs in publishers.items():
        ids = ", ".join(str(doc) for doc in docs)
        publisher_lines.append(f"{publisher} [{ids}]")
    grouped = prefix + "\n".join(publisher_lines) + "\n\n" + "\n".join(compact_blocks)
    plain_tokens, grouped_tokens = context.count(plain), context.count(grouped)
    if grouped_tokens < plain_tokens:
        return grouped, grouped_tokens, True
    return plain, plain_tokens, False


def repack_fixed(retriever, queries, ids, vectors, gold, reference):
    records = previous_predictions()
    standard, context = Context(), BriefContext()
    questions = [queries[i]["query"] for i in ids]
    signals = retriever.signals(questions, vectors[ids])
    order, _ = graph_rank(retriever, signals, questions)
    packed, savings = {}, []
    fact_counts = []
    for row, i in enumerate(ids):
        question = questions[row]
        _, candidates = candidates_by_layout(retriever, standard, context, signals, row, question, order[row])
        selected, legacy_prompt, original_tokens = context.render(question, candidates, 450)
        expected = list(map(int, records[i]["fixed_articles"].split()))
        assert selected == expected and original_tokens == int(records[i]["fixed_tokens"])
        ordered = [(doc, block) for doc, block, _ in candidates if doc in selected]
        prompt, tokens, grouped = shorter_prompt(question, ordered, retriever.articles, context)
        if tokens > original_tokens:
            prompt, tokens, grouped = legacy_prompt, original_tokens, False
        facts = [canonical(e["fact"]) for e in queries[i]["evidence_list"]]
        if facts:
            evidence_text = prompt.partition("\n\n")[2]
            normalized = f" {canonical(evidence_text)} "
            fraction = sum(f" {fact} " in normalized for fact in facts) / len(facts)
            fact_counts.append(fraction)
        packed[i] = {"articles": selected, "tokens": tokens}
        savings.append({"id": i, "original_tokens": original_tokens, "repacked_tokens": tokens,
                        "grouped_publishers": grouped, "articles": " ".join(map(str, selected))})
    summary = metrics({i: row["articles"] for i, row in packed.items()}, gold, ids)
    token_counts = [row["tokens"] for row in packed.values()]
    summary.update({"mean_tokens": float(np.mean(token_counts)), "p95_tokens": float(np.percentile(token_counts, 95)),
                    "max_tokens": max(token_counts), "exact_fact_recall": float(np.mean(fact_counts)),
                    "article_counts": dict(sorted(Counter(len(row["articles"]) for row in packed.values()).items()))})
    assert abs(summary["recall"] - reference["fixed"]["test"]["recall"]) < 1e-12
    with (DESTINATION / "repacked.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(savings[0]))
        writer.writeheader()
        writer.writerows(savings)
    original = previous_predictions()
    baseline = {i: {"articles": list(map(int, original[i]["baseline_articles"].split()))} for i in ids}
    strict = {i: {"articles": list(map(int, original[i]["adaptive_quotes_articles"].split()))} for i in ids}
    print("repacked_fixed", summary, flush=True)
    return {"policy": {"budget": 450}, "test": summary,
            "paired_vs_fixed": paired(baseline, packed, gold),
            "paired_vs_adaptive_quotes": paired(strict, packed, gold),
            "repacked_from": "adaptive.fixed", "grouped_publishers": sum(row["grouped_publishers"] for row in savings)}


def save_results(dev, test, ids, gold, queries, reference):
    original = previous_predictions()
    baseline = {i: {"articles": list(map(int, original[i]["baseline_articles"].split()))} for i in ids}
    strict = {i: {"articles": list(map(int, original[i]["adaptive_quotes_articles"].split()))} for i in ids}
    document = {
        name: {"policy": asdict(policy), "dev": dev_metrics, "test": test[name][0],
               "paired_vs_fixed": paired(baseline, test[name][1], gold),
               "paired_vs_adaptive_quotes": paired(strict, test[name][1], gold)}
        for name, (policy, dev_metrics) in dev.items()
    }
    write_json(DESTINATION / "results.json", document)
    with (DESTINATION / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["id", "type", "gold", *(f"{name}_{field}" for name in test
                  for field in ("tokens", "limit", "articles"))]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for i in ids:
            row = {"id": i, "type": queries[i]["question_type"], "gold": " ".join(map(str, sorted(gold[i])))}
            for name, (_, records) in test.items():
                for field, value in records[i].items():
                    row[f"{name}_{field}"] = " ".join(map(str, value)) if isinstance(value, list) else value
            writer.writerow(row)
    write_report(document, reference)
    return document


def write_report(results, reference):
    names = {"bounded_economy": "Экономный с потолком", "bounded_coverage": "На покрытие с потолком",
             "bounded_both": "Уровень прежнего адаптивного на dev",
             "repacked_fixed": "Компактное оформление фиксированного"}
    lines = [
        "# GraphRAG с потолком промпта в 450 токенов",
        "",
        "Использованы те же первые десять статей нового ранжировщика. В каждой статье выбирается "
        "непрерывный фрагмент, который перекрывает больше редких слов вопроса. Фрагменты ограничены "
        "по длине и по возможности выровнены по предложениям. Формат сохраняет издателя и показывает "
        "дату при наличии временных маркеров. Правило выбирает, сколько статей помещать в промпт.",
        "",
        "Политики выбраны по 1 917 dev-вопросам и зафиксированы до расчёта на прежних 639 контрольных "
        "вопросах. Это повторный анализ того же бенчмарка. Ранний отказ выключен. Метрики статей "
        "и цитат рассчитаны на 564 вопросах с ответом, токены — на всех 639.",
        "",
        "| Режим | Токены, среднее | Токены, p95 | Recall статей | Recall точных цитат |",
        "|---|---:|---:|---:|---:|",
    ]
    comparators = [("Изначальный лимит 450", reference["baseline"]["test"]),
                   ("Адаптивный с запасом по цитатам", reference["adaptive_quotes"]["test"])]
    for name, row in comparators + [(names[name], result["test"]) for name, result in results.items()]:
        lines.append(f"| {name} | {row['mean_tokens']:.1f} | {row['p95_tokens']:.1f} | "
                     f"{pct(row['recall'])} | {pct(row['exact_fact_recall'])} |")
    if "repacked_fixed" in results:
        old = reference["fixed"]["test"]
        new = results["repacked_fixed"]["test"]
        lines += [
            "",
            "Компактное оформление — дополнительный контроль после проверки коротких окон. "
            "Оно использует ровно те же статьи и выдержки, что и ранее настроенный фиксированный режим. "
            "Сокращены инструкция и оформление издателей. "
            f"Средний расход изменился с {old['mean_tokens']:.1f} до {new['mean_tokens']:.1f}, а "
            f"Recall точных цитат — с {pct(old['exact_fact_recall'])} до {pct(new['exact_fact_recall'])}.",
        ]
    for name, data in results.items():
        row, interval = data["test"], data["paired_vs_adaptive_quotes"]
        lo, hi = interval["ci95"]
        lines += [
            "",
            f"**{names[name]}.** Потолок {data['policy']['budget']} токенов, "
            f"фактический максимум {row['max_tokens']}. "
            f"Разница Recall статей с прежним адаптивным режимом {100 * interval['delta']:+.2f} п.п. "
            f"95%-й парный групповой bootstrap-интервал [{100 * lo:+.2f}; {100 * hi:+.2f}] п.п.",
        ]
    lines += [
        "",
        "Токены посчитаны одним токенизатором WordPiece, включая инструкции, вопрос и выдержки. "
        "Вызовы LLM не требовались. Recall точных цитат использует буквальное совпадение нормализованного фрагмента.",
        "",
        "[Настройки и результаты JSON](../artifacts/bounded/results.json) · "
        "[Решения по каждому вопросу CSV](../artifacts/bounded/predictions.csv) · "
        "[Компактное оформление CSV](../artifacts/bounded/repacked.csv)",
        "",
        "Повторить измерение можно командой `python -B -X utf8 bounded.py`. "
        "`python -B -X utf8 bounded.py --example 91` показывает фактически упакованные статьи "
        "и длину промпта на одном вопросе.",
    ]
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    (output / "bounded.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run():
    articles, queries = datasets()
    gold = gold_documents(articles, queries)
    split = load_json(OUT / "split.json")
    reference = load_json(ADAPTIVE / "results.json")
    retriever = Retriever(articles, load_json(OUT / "passages.json"), persist_graph=False)
    vectors = np.load(OUT / "query_vectors.npy")
    dev_fold = prepare_fold(retriever, queries, split["dev"], vectors, gold)
    print("Dev evidence windows prepared", flush=True)
    chosen = select(dev_fold, reference)
    del dev_fold
    DESTINATION.mkdir(exist_ok=True)
    write_json(DESTINATION / "frozen.json", {name: asdict(policy) for name, (policy, _) in chosen.items()})
    test_fold = prepare_fold(retriever, queries, split["test"], vectors, gold)
    final = {name: evaluate(test_fold, policy, gold, split["test"])
             for name, (policy, _) in chosen.items()}
    results = save_results(chosen, final, split["test"], gold, queries, reference)
    for name, result in results.items():
        print(name, result["test"], flush=True)
    results["repacked_fixed"] = repack_fixed(retriever, queries, split["test"], vectors, gold, reference)
    write_json(DESTINATION / "results.json", results)
    write_report(results, reference)


def repack_only():
    articles, queries = datasets()
    gold = gold_documents(articles, queries)
    ids = load_json(OUT / "split.json")["test"]
    reference = load_json(ADAPTIVE / "results.json")
    retriever = Retriever(articles, load_json(OUT / "passages.json"), persist_graph=False)
    results = load_json(DESTINATION / "results.json")
    results["repacked_fixed"] = repack_fixed(retriever, queries, ids, np.load(OUT / "query_vectors.npy"),
                                           gold, reference)
    write_json(DESTINATION / "results.json", results)
    write_report(results, reference)


def example(i):
    articles, queries = datasets()
    if not 0 <= i < len(queries):
        raise SystemExit(f"Example id must be between 0 and {len(queries) - 1}.")
    gold = gold_documents(articles, queries)
    retriever = Retriever(articles, load_json(OUT / "passages.json"), persist_graph=False)
    fold = prepare_fold(retriever, queries, [i], np.load(OUT / "query_vectors.npy"), gold)
    print(queries[i]["query"])
    for name, config in load_json(DESTINATION / "frozen.json").items():
        _, records = evaluate(fold, WindowPolicy(**config), gold, [i])
        print(name, records[i])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--example", type=int)
    mode.add_argument("--repack-only", action="store_true")
    options = parser.parse_args()
    if options.repack_only:
        repack_only()
    elif options.example is not None:
        example(options.example)
    else:
        run()
