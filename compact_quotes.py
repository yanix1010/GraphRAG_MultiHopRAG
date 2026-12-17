import argparse
import csv
from collections import Counter, defaultdict
from datetime import date

import numpy as np
from joblib import load

from prepare import OUT, ROOT, load_json, write_json
from quotes import DESTINATION as QUOTES, BriefContext, allocate, prepare_fold, resources, score_groups
from retrieval import canonical

DESTINATION = OUT / "compact_quotes"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
INSTRUCTION = "Answer directly from excerpts, then cite [article IDs]. If unsupported, say Insufficient information."


def sources_and_bodies(options, articles):
    records = []
    for option in options:
        header, _, body = option.block.partition("\n")
        source = articles[option.article]["source"]
        expected = f"[{option.article}] {source}"
        if not header.startswith(expected):
            raise ValueError(f"Unexpected header for article {option.article}")
        day = header.removeprefix(expected).strip()
        records.append((option.article, source, date.fromisoformat(day) if day else None, body))
    return records


def date_label(day):
    return f" {day.day} {MONTHS[day.month - 1]} {day.year}" if day else ""


def section(records, mode):
    if mode == "inline":
        return "\n".join(f"[{doc}] {source}{date_label(day)}\n{body}"
                         for doc, source, day, body in records)
    index = defaultdict(list)
    separate_dates = mode == "publisher_index"
    for doc, source, day, _ in records:
        label = source if separate_dates else f"{source}{date_label(day)}"
        index[label].append(doc)
    lines = ["Publishers by ID:" if separate_dates else "Sources and dates by ID:"]
    for label, docs in index.items():
        lines.append(f"{label}: {', '.join(map(str, docs))}")
    lines.extend(f"[{doc}]{date_label(day) if separate_dates else ''}\n{body}"
                 for doc, _, day, body in records)
    return "\n".join(lines)


def compact(question, options, articles, context):
    source_data = sources_and_bodies(options, articles)
    old_evidence = "\n".join(option.block for option in options)
    old_prompt = context.prompt(question, [option.block for option in options])
    formats = []
    for mode in ("inline", "publisher_index", "metadata_index"):
        evidence = section(source_data, mode)
        prompt = f"{INSTRUCTION}\n{question}\n\n{evidence}"
        formats.append((mode, prompt, evidence, context.count(prompt)))
    formats.append(("original", old_prompt, old_evidence, context.count(old_prompt)))
    return min(formats, key=lambda row: row[3])


def allocated(row, scores, config, context):
    chosen = allocate(row, scores, config["penalty"], config["stay_bonus"])
    prompt = context.prompt(row.question, [option.block for option in chosen])
    return [group[0] for group in row.options] if context.count(prompt) > 450 else chosen


def old_predictions():
    with (QUOTES / "predictions.csv").open(encoding="utf-8") as file:
        return {int(row["id"]): row for row in csv.DictReader(file)}


def exact_ratio(evidence, references):
    normalized = f" {canonical(evidence)} "
    return sum(f" {quote} " in normalized for quote in references) / len(references) if references else None


def check_same_bodies(evidence, options):
    position = 0
    for option in options:
        body = option.block.partition("\n")[2]
        found = evidence.find(body, position)
        if found < 0:
            raise RuntimeError(f"Excerpt for article {option.article} changed")
        position = found + len(body)


def run(example):
    articles, queries, retriever, policy, sentences, weights = resources()
    if example is not None and not 0 <= example < len(queries):
        raise SystemExit(f"Example id must be between 0 and {len(queries) - 1}.")
    ids = load_json(OUT / "split.json")["test"] if example is None else [example]
    vectors = np.load(OUT / "query_vectors.npy")
    config = load_json(QUOTES / "frozen.json")
    rows = prepare_fold(retriever, queries, ids, vectors, sentences, weights, policy)
    scores = score_groups(load(QUOTES / "scorer.joblib"), rows)
    context = BriefContext()
    reference = old_predictions()
    records = []
    for row, values in zip(rows, scores):
        chosen = allocated(row, values, config, context)
        article_ids = " ".join(str(item.article) for item in chosen)
        mode, prompt, evidence, tokens = compact(row.question, chosen, articles, context)
        check_same_bodies(evidence, chosen)
        if example is not None:
            print(f"{mode}: {tokens} WordPiece tokens, article ids={article_ids}")
            print(prompt)
            return
        previous = reference[row.index]
        assert article_ids == previous["articles"]
        prior = int(previous["new_tokens"])
        assert tokens <= prior <= 450
        records.append({
            "id": row.index, "articles": article_ids, "prior_tokens": prior, "tokens": tokens,
            "tokens_saved": prior - tokens, "format": mode,
            "prior_quote_recall": float(previous["new_exact_fact_recall"]) if row.references else None,
            "quote_recall": exact_ratio(evidence, row.references),
        })
    previous = load_json(QUOTES / "results.json")["test"]
    counts = [row["tokens"] for row in records]
    after = {
        "n": len(records), "recall": previous["recall"], "mean_tokens": float(np.mean(counts)),
        "p95_tokens": float(np.percentile(counts, 95)), "max_tokens": max(counts),
        "exact_fact_recall": float(np.mean([row["quote_recall"] for row in records if row["quote_recall"] is not None])),
        "format_counts": dict(Counter(row["format"] for row in records)),
        "queries_with_savings": sum(row["tokens_saved"] > 0 for row in records),
        "queries_with_quote_metric_change": sum(row["prior_quote_recall"] != row["quote_recall"] for row in records),
    }
    assert abs(float(np.mean([row["prior_tokens"] for row in records])) - previous["mean_tokens"]) < 1e-10
    DESTINATION.mkdir(exist_ok=True)
    with (DESTINATION / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    result = {"before": previous, "after": after}
    write_json(DESTINATION / "results.json", result)
    report(result)
    print(after, flush=True)


def report(results):
    before, after = results["before"], results["after"]
    change = 100 * (1 - after["mean_tokens"] / before["mean_tokens"])
    lines = [
        "# Компактное оформление контекста GraphRAG",
        "",
        "Ранжирование, выбранные статьи, порядок выдержек и их текст сохранены. Меняются инструкция, "
        "запись дат и расположение метаданных издателя. Для каждого вопроса сравниваются исходное "
        "оформление и три компактных формата. Выбирается самый короткий по WordPiece без эталонной разметки. "
        "В компактной инструкции явно указан формат ссылок с ID статьи.",
        "",
        "| Режим | Токены, среднее | Токены, p95 | Максимум | Recall статей | Recall точных цитат |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, item in (("Исходное оформление", before), ("Компактное оформление", after)):
        lines.append(f"| {label} | {item['mean_tokens']:.1f} | {item['p95_tokens']:.1f} | "
                     f"{item['max_tokens']} | {item['recall']:.2%} | {item['exact_fact_recall']:.2%} |")
    lines += [
        "",
        f"Средняя экономия {change:.2f}%. Промпт сократился для {after['queries_with_savings']} из "
        f"{after['n']} вопросов. Ни один промпт не стал длиннее. Метрика точных цитат изменилась "
        f"у {after['queries_with_quote_metric_change']} вопросов.",
        "",
        "Это повторный анализ контрольного сплита. Посчитаны WordPiece-токены входного промпта, "
        "включая инструкцию и вопрос. Генерация не запускалась на всей контрольной выборке. "
        "Отдельные пробы через API сохранены в папке с результатами.",
        "",
        "[Результаты JSON](../artifacts/compact_quotes/results.json) · "
        "[Сравнение по каждому вопросу CSV](../artifacts/compact_quotes/predictions.csv)",
        "",
        "Повторить прогон можно командой python -B -X utf8 compact_quotes.py. "
        "Для отдельного вопроса добавьте --example 91.",
    ]
    if (DESTINATION / "api_smoke.json").exists() and (DESTINATION / "api_direct_answer_retry.json").exists():
        lines += [
            "",
            "[Проба двух исходных и сокращённых промптов через API](../artifacts/compact_quotes/api_smoke.json) · "
            "[Ответ после уточнения инструкции о ссылках](../artifacts/compact_quotes/api_direct_answer_retry.json)",
        ]
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    (output / "compact_quotes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--example", type=int)
    run(parser.parse_args().example)
