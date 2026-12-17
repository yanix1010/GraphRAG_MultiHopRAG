import argparse
import csv
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
from joblib import load
from scipy.special import expit

from benchmark import TOP, Context, gold_documents, metrics
from followup import FOLLOWUP, BriefContext, cached_candidates, candidate_documents, ranking_features
from prepare import OUT, ROOT, datasets, load_json, write_json
from retrieval import Retriever, canonical

DESTINATION = OUT / "adaptive"
TIME_CUES = re.compile(
    r"\b(?:when|date|year|before|after|earlier|later|first|last|since|until|published|on the same day|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|20\d\d)\b",
    re.I,
)


@dataclass(frozen=True)
class Policy:
    layout: str = "lean"
    base_budget: int = 450
    step: int = 0
    threshold: float = 0.0
    floor: int = TOP
    extra: int = 0

    def limits(self, probabilities, prefix_lengths):
        strong = (probabilities >= self.threshold).sum(axis=1)
        cap = np.clip(strong + self.extra, self.floor, TOP)
        budget = np.clip(self.base_budget + self.step * (cap - 5), 170, 650)
        return cap, np.maximum(budget, prefix_lengths)


def graph_rank(retriever, signals, questions):
    flat, graph, metadata = ranking_features(retriever, signals, questions)
    candidates = candidate_documents(metadata, signals["bm25_doc"], signals["dense_doc"], flat[8])
    rows, docs = np.where(candidates)
    design = np.column_stack([feature[rows, docs] for feature in flat + graph])
    classifier = load(FOLLOWUP / "learned_graph.joblib")
    scores = np.full(candidates.shape, -np.inf)
    scores[rows, docs] = classifier.decision_function(design)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :TOP]
    return order, expit(np.take_along_axis(scores, order, axis=1))


def candidates_by_layout(retriever, standard, context, signals, row, question, order):
    lean = cached_candidates(retriever, standard, context, signals, row, question, order)["lean"]
    if TIME_CUES.search(question):
        return lean, lean
    undated = []
    for doc, snippet, _ in lean:
        body = snippet.partition("\n")[2]
        text = f"[{doc}] {retriever.articles[doc]['source']}\n{body}"
        undated.append((doc, text, context.count(text)))
    return lean, undated


def prepare_fold(retriever, queries, ids, vectors, gold):
    standard, context = Context(), BriefContext()
    questions = [queries[i]["query"] for i in ids]
    signals = retriever.signals(questions, vectors[ids])
    order, probabilities = graph_rank(retriever, signals, questions)
    layouts = {"lean": [], "no_redundant_date": []}
    for row, question in enumerate(questions):
        pairs = candidates_by_layout(retriever, standard, context, signals, row, question, order[row])
        for records, candidates in zip(layouts.values(), pairs):
            records.append(candidates)
    facts = [[canonical(e["fact"]) for e in queries[i]["evidence_list"]] for i in ids]
    prefix_lengths = np.array([context.count(context.prompt(question, [])) for question in questions])
    answerable = np.array([bool(gold[i]) for i in ids])
    denominators = np.array([max(1, len(gold[i])) for i in ids])
    hit = np.array([[doc in gold[i] for doc in docs] for i, docs in zip(ids, order)])
    bitmasks, lengths = {}, {}
    for layout, articles in layouts.items():
        lengths[layout] = np.array([[candidate[2] for candidate in row] for row in articles])
        bitmasks[layout] = np.array([
            [sum(1 << j for j, fact in enumerate(row_facts) if f" {fact} " in snippet)
             for snippet in (" " + canonical(item[1]) + " " for item in row)]
            for row, row_facts in zip(articles, facts)
        ], dtype=np.uint8)
    return (questions, order, probabilities, layouts, lengths, bitmasks, facts, prefix_lengths,
            answerable, denominators, hit)


def simulate(fold, policy):
    (_, _, probabilities, _, lengths, bitmasks, facts, prefix_lengths,
     answerable, denominators, hits) = fold
    caps, budget = policy.limits(probabilities, prefix_lengths)
    used = prefix_lengths.copy()
    good = np.zeros(len(used), dtype=np.int16)
    mask = np.zeros(len(used), dtype=np.uint8)
    chosen = np.zeros(len(used), dtype=np.int16)
    for rank in range(TOP):
        cost = lengths[policy.layout][:, rank]
        accept = (rank < caps) & (used + cost <= budget)
        used += cost * accept
        good += hits[:, rank] & accept
        chosen += accept
        mask |= bitmasks[policy.layout][:, rank] * accept
    bitcounts = np.array([i.bit_count() for i in range(256)])
    fact_counts = np.array([max(1, len(row)) for row in facts])
    return {
        "recall": float(np.mean((good / denominators)[answerable])),
        "exact_fact_recall": float(np.mean((bitcounts[mask] / fact_counts)[answerable])),
        "mean_tokens": float(np.mean(used)), "mean_articles": float(np.mean(chosen)),
    }


def select(dev):
    baseline = simulate(dev, Policy())
    fixed = [
        Policy(layout, budget)
        for layout, budget in product(dev[4], (350, 375, 400, 425, 450, 475, 500))
    ]
    adaptive = [
        Policy(layout, budget, step, threshold, floor, extra)
        for layout, budget, step, threshold, floor, extra in product(
            dev[4], (375, 400, 425, 450, 475, 500), (10, 25, 45, 65),
            (.25, .40, .55, .70, .82, .90), (3, 4, 5), (0, 1, 2, 3),
        )
    ]
    output = {"baseline": (Policy(), baseline)}
    for name, grid in (("fixed", fixed), ("adaptive", adaptive)):
        scores = [(policy, simulate(dev, policy)) for policy in grid]
        required_recall = baseline["recall"] + .003
        qualified = [(policy, point) for policy, point in scores if
                     point["recall"] >= required_recall and
                     point["exact_fact_recall"] >= baseline["exact_fact_recall"]]
        if not qualified:
            raise RuntimeError(f"No {name} policy met the dev quality constraints")
        output[name] = min(qualified, key=lambda pair: pair[1]["mean_tokens"])
        print(f"Frozen {name} from {len(grid)} dev policies: {output[name]}", flush=True)
        if name == "adaptive":
            strict = [(policy, point) for policy, point in qualified
                      if point["exact_fact_recall"] >= baseline["exact_fact_recall"] + .0025]
            if strict:
                output["adaptive_quotes"] = min(strict, key=lambda pair: pair[1]["mean_tokens"])
                print(f"Frozen adaptive_quotes with a 0.25 pp dev margin: {output['adaptive_quotes']}",
                      flush=True)
    return output


def evaluate(fold, policy, gold, ids):
    questions, _, probabilities, layouts, _, _, facts, prefix_lengths, *_ = fold
    caps, budgets = policy.limits(probabilities, prefix_lengths)
    context = BriefContext()
    records, fact_hits = {}, []
    for row, i in enumerate(ids):
        doc_ids, prompt, tokens = context.render(
            questions[row], layouts[policy.layout][row], int(budgets[row]), top_k=int(caps[row]),
        )
        if tokens > budgets[row]:
            raise AssertionError(f"Budget exceeded for row {i}")
        if facts[row]:
            normalized = " " + canonical(prompt.partition("\n\nExcerpts:\n")[2]) + " "
            fact_hits.append(sum(f" {fact} " in normalized for fact in facts[row]) / len(facts[row]))
        records[i] = {"articles": doc_ids, "tokens": tokens, "limit": int(caps[row]), "budget": int(budgets[row])}
    summary = metrics({i: row["articles"] for i, row in records.items()}, gold, ids)
    token_counts = [row["tokens"] for row in records.values()]
    summary.update({"mean_tokens": float(np.mean(token_counts)), "p95_tokens": float(np.percentile(token_counts, 95)),
                    "mean_articles": float(np.mean([len(row["articles"]) for row in records.values()])),
                    "exact_fact_recall": float(np.mean(fact_hits)) if fact_hits else None,
                    "article_counts": dict(sorted(Counter(len(row["articles"]) for row in records.values()).items()))})
    return summary, records


def paired(baseline, new, gold):
    groups = defaultdict(list)
    for row, before in baseline.items():
        expected = gold[row]
        if expected:
            gain = len(expected.intersection(new[row]["articles"])) - len(expected.intersection(before["articles"]))
            groups[expected].append(gain / len(expected))
    sums = np.array([sum(values) for values in groups.values()])
    sizes = np.array([len(values) for values in groups.values()])
    draws = np.random.default_rng(42).integers(len(sizes), size=(2000, len(sizes)))
    bootstrap = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {"delta": float(sums.sum() / sizes.sum()),
            "ci95": np.quantile(bootstrap, (.025, .975)).tolist()}


def save_results(dev, rest, ids, gold, queries):
    document = {name: {"policy": asdict(policy), "dev": dev_point, "test": rest[name][0]}
                for name, (policy, dev_point) in dev.items()}
    for name in dev:
        if name != "baseline":
            document[name]["paired_recall"] = paired(rest["baseline"][1], rest[name][1], gold)
    write_json(DESTINATION / "results.json", document)
    with (DESTINATION / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["id", "type", "gold", *(f"{name}_{field}" for name in rest
                  for field in ("tokens", "limit", "budget", "articles"))]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for i in ids:
            row = {"id": i, "type": queries[i]["question_type"], "gold": " ".join(map(str, sorted(gold[i])))}
            for name, (_, records) in rest.items():
                for field, value in records[i].items():
                    row[f"{name}_{field}"] = " ".join(map(str, value)) if isinstance(value, list) else value
            writer.writerow(row)
    return document


def pct(value):
    return f"{100 * value:.2f}%".replace(".", ",")


def report(results):
    labels = {"baseline": "Фиксированный лимит 450", "fixed": "Фиксированный, настроенный на dev",
              "adaptive": "Адаптивное число статей и лимит",
              "adaptive_quotes": "Адаптивный с запасом по цитатам"}
    lines = [
        "# Адаптивный контекст GraphRAG",
        "",
        "Ранжировщик и первые десять кандидатов сохранены. Политики выбирались на 1 917 dev-вопросах, "
        "затем заморожены и оценены на тех же 639 контрольных вопросах. Recall учитывает только "
        "564 вопроса с ответом, средние токены — все 639. Ранний отказ выключен у всех вариантов. "
        "Это повторный анализ известного контрольного сплита.",
        "",
        "| Режим | Токены, среднее | Токены, p95 | Статей, среднее | Recall статей | Recall цитат |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        row = result["test"]
        lines.append(f"| {labels[name]} | {row['mean_tokens']:.1f} | {row['p95_tokens']:.1f} | "
                     f"{row['mean_articles']:.2f} | {pct(row['recall'])} | {pct(row['exact_fact_recall'])} |")
    before, after = results["baseline"]["test"], results["adaptive"]["test"]
    policy = results["adaptive"]["policy"]
    paired_result = results["adaptive"]["paired_recall"]
    lo, hi = paired_result["ci95"]
    if "adaptive_quotes" in results:
        strict = results["adaptive_quotes"]
        strict_after = strict["test"]
        strict_lo, strict_hi = strict["paired_recall"]["ci95"]
        lines += [
            "",
            "Вариант с запасом по цитатам — дополнительный анализ. Для него на dev также требовался "
            "прирост Recall точных цитат не меньше 0,25 п.п. Политика по этому правилу проверена "
            "на том же контроле после первого адаптивного прогона.",
            "",
            f"Для режима с запасом по цитатам изменение среднего расхода "
            f"{100 * (strict_after['mean_tokens'] / before['mean_tokens'] - 1):+.2f}%, "
            f"Recall статей {100 * strict['paired_recall']['delta']:+.2f} п.п., "
            f"95%-й парный групповой интервал [{100 * strict_lo:+.2f}; {100 * strict_hi:+.2f}] п.п. "
            "Он оставляет одну запасную статью и меняет потолок на 65 токенов на каждую статью "
            "сверх или ниже пяти. Средний расход снижается, верхний хвост растёт.",
        ]
    lines += [
        "",
        f"Для первой адаптивной политики изменение среднего расхода относительно исходного режима "
        f"{100 * (after['mean_tokens'] / before['mean_tokens'] - 1):+.2f}%. "
        f"Изменение Recall статей {100 * paired_result['delta']:+.2f} п.п., "
        f"95%-й парный групповой интервал [{100 * lo:+.2f}; {100 * hi:+.2f}] п.п.",
        "",
        f"Правило считает, сколько из топ-10 статей получили оценку ранжировщика от {policy['threshold']:.2f}. "
        f"Добавляет запас {policy['extra']} статей, ограничивает результат диапазоном "
        f"{policy['floor']}–10 и задаёт потолок {policy['base_budget']} + {policy['step']} × "
        "(лимит статей − 5) с допустимым диапазоном 170–650 токенов. "
        "Оценка ранжировщика служит сигналом для бюджета, её не калибровали как вероятность релевантности. "
        "При отборе на dev требовали запас +0,3 п.п. Recall статей и сохранение точных цитат. "
        "Короткий формат убирает дату только при отсутствии временных маркеров в вопросе.",
        "",
        "Здесь измерены WordPiece-токены готового промпта по всем вопросам. "
        "Ранжирование до упаковки не менялось. Генератор и стоимость ответа в этом сравнении не запускались.",
        "",
        "[Настройки и результаты JSON](../artifacts/adaptive/results.json) · "
        "[Решения по каждому вопросу CSV](../artifacts/adaptive/predictions.csv)",
        "",
        "Повторить измерение можно командой `python -B -X utf8 adaptive.py`. "
        "Команда `python -B -X utf8 adaptive.py --example 91` показывает настройки и "
        "фактически упакованные статьи для одного вопроса.",
    ]
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    (output / "adaptive.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run():
    articles, queries = datasets()
    gold = gold_documents(articles, queries)
    split = load_json(OUT / "split.json")
    retriever = Retriever(articles, load_json(OUT / "passages.json"), persist_graph=False)
    vectors = np.load(OUT / "query_vectors.npy")
    dev_fold = prepare_fold(retriever, queries, split["dev"], vectors, gold)
    print("Dev retrieval prepared", flush=True)
    chosen = select(dev_fold)
    del dev_fold
    DESTINATION.mkdir(exist_ok=True)
    write_json(DESTINATION / "frozen.json", {name: asdict(policy) for name, (policy, _) in chosen.items()})
    test_fold = prepare_fold(retriever, queries, split["test"], vectors, gold)
    final = {name: evaluate(test_fold, policy, gold, split["test"])
             for name, (policy, _) in chosen.items()}
    baseline = next(row for row in load_json(FOLLOWUP / "context.json") if
                    (row["method"], row["style"], row["budget"]) == ("learned_graph", "lean", 450))
    assert all(abs(final["baseline"][0][key] - baseline[key]) < 1e-10
               for key in ("recall", "exact_fact_recall", "mean_tokens"))
    results = save_results(chosen, final, split["test"], gold, queries)
    report(results)
    for name, result in results.items():
        print(name, result["test"], flush=True)


def example(i):
    articles, queries = datasets()
    if not 0 <= i < len(queries):
        raise SystemExit(f"Example id must be between 0 and {len(queries) - 1}.")
    gold = gold_documents(articles, queries)
    retriever = Retriever(articles, load_json(OUT / "passages.json"), persist_graph=False)
    fold = prepare_fold(retriever, queries, [i], np.load(OUT / "query_vectors.npy"), gold)
    configs = load_json(DESTINATION / "frozen.json")
    print(queries[i]["query"])
    for name in ("baseline", "adaptive", "adaptive_quotes"):
        if name not in configs:
            continue
        _, records = evaluate(fold, Policy(**configs[name]), gold, [i])
        print(name, records[i])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--example", type=int)
    options = parser.parse_args()
    run() if options.example is None else example(options.example)
