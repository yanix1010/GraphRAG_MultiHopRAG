import argparse
import csv
import json
import re
from dataclasses import replace
from functools import lru_cache

import numpy as np
from joblib import load

from benchmark import gold_documents, metrics
from bounded import DESTINATION as BOUNDED, WindowPolicy
from compact_quotes import compact, exact_ratio
from demo import generate
from facets import DESTINATION as FACETS, expand, pick, predictions
from prepare import OUT, datasets, load_json, write_json
from quotes import CAP, DESTINATION as QUOTES, BriefContext, fact_ci, prepare_fold, sentence_index
from retrieval import Retriever, lexemes

AVAILABILITY = re.compile(
    r"\b(?:availab\w*|ship\w*|(?:go(?:es)?|went) on sale|pre[- ]?order\w*|on sale|in stock)\b", re.I
)
DATE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2}\b",
    re.I,
)
SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
AVAILABILITY_INSTRUCTION = (
    "Use only the excerpts. Answer in at most two sentences with article IDs as citations. "
    "Separate agreement on the purchase date from any details about shipping."
)


def release_excerpt(body, question, context):
    terms = set(lexemes(question))
    candidates = []
    for sentence in SENTENCES.split(" ".join(body.split())):
        if not (AVAILABILITY.search(sentence) and DATE.search(sentence)):
            continue
        length = context.count(sentence)
        if length <= 70:
            candidates.append((len(terms.intersection(lexemes(sentence))), -length, sentence))
    return max(candidates)[2] if candidates else None


def select_contexts(articles, queries, indices, retriever, context):
    policy = WindowPolicy(**load_json(BOUNDED / "frozen.json")["bounded_coverage"])
    class Sentences:
        @lru_cache(maxsize=None)
        def __getitem__(self, doc):
            return sentence_index([articles[doc]], context)[0]

    sentences = Sentences()
    weights = {word: retriever.bm25.idf[j] for word, j in retriever.bm25.encoder.vocabulary_.items()
               if " " not in word}
    rows = prepare_fold(retriever, queries, indices, np.load(OUT / "query_vectors.npy"), sentences, weights, policy)
    extended, counts = expand(rows, articles, retriever, sentences, weights)
    config = load_json(FACETS / "frozen.json")
    fallback = load_json(QUOTES / "frozen.json")
    old_model = load(QUOTES / "scorer.joblib")
    new_model = load(FACETS / "scorer.joblib")
    old_scores = predictions(old_model, extended, old_model.n_features_in_)
    new_scores = predictions(new_model, extended)
    prior_scores = predictions(old_model, rows)
    blend = config["blend"]
    for row, original, count, old, new, prior in zip(extended, rows, counts, old_scores, new_scores, prior_scores):
        if count >= config["min_parts"]:
            scores = [(1 - blend) * a + blend * b for a, b in zip(old, new)]
            chosen = pick(row, scores, config, context)
        else:
            chosen = pick(original, prior, fallback, context)
        yield original, chosen


def available_context(row, chosen, articles, retriever, context):
    wanted_sources = set(retriever.graph.named_sources(row.question))
    replacements = {}
    if len(wanted_sources) >= 2 and AVAILABILITY.search(row.question):
        covered = set()
        for i, item in enumerate(chosen):
            article = articles[item.article]
            source = article["source"]
            if source not in wanted_sources or source in covered:
                continue
            header, _, current = item.block.partition("\n")
            if AVAILABILITY.search(current) and DATE.search(current):
                covered.add(source)
                continue
            excerpt = release_excerpt(article["body"], row.question, context)
            if excerpt:
                candidate = replace(item, block=f"{header}\n{excerpt}")
                options = chosen.copy()
                options[i] = candidate
                if compact(row.question, options, articles, context)[3] <= CAP:
                    chosen = options
                    replacements[item.article] = excerpt
                    covered.add(source)
    _, prompt, excerpts, tokens = compact(row.question, chosen, articles, context)
    if replacements:
        _, _, evidence = prompt.partition("\n")
        concise = f"{AVAILABILITY_INSTRUCTION}\n{evidence}"
        concise_tokens = context.count(concise)
        if concise_tokens <= CAP:
            prompt, tokens = concise, concise_tokens
    assert tokens <= CAP
    return chosen, prompt, excerpts, tokens, replacements


def run(index, call_api):
    articles, queries = datasets()
    if not 0 <= index < len(queries):
        raise SystemExit("Query index is out of range.")
    context = BriefContext()
    retriever = Retriever(articles, load_json(OUT / "passages.json"), persist_graph=False)
    row, chosen = next(select_contexts(articles, queries, [index], retriever, context))
    chosen, prompt, _, tokens, replacements = available_context(row, chosen, articles, retriever, context)
    result = {
        "id": index, "reference": queries[index]["answer"], "wordpiece_tokens": tokens,
        "article_ids": [item.article for item in chosen], "replacements": replacements,
        "prompt": prompt,
    }
    if call_api:
        answer, usage = generate(prompt)
        groups = re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", answer)
        cited = sorted({int(item) for group in groups for item in re.findall(r"\d+", group)})
        result.update(
            answer=answer, provider_usage=usage, cited_article_ids=cited,
            citations_outside_context=sorted(set(cited) - set(result["article_ids"])),
            sources={str(doc): articles[doc]["url"] for doc in cited if doc in result["article_ids"]},
        )
        write_json(FACETS / f"api_availability_{index}_concise.json", result)
    return result


def evaluate(output=FACETS):
    articles, queries = datasets()
    ids = load_json(OUT / "split.json")["test"]
    context = BriefContext()
    retriever = Retriever(articles, load_json(OUT / "passages.json"), persist_graph=False)
    with (FACETS / "predictions.csv").open(newline="", encoding="utf-8") as file:
        baseline = {int(r["id"]): r for r in csv.DictReader(file)}
    assert len(ids) == len(baseline) == 639 and set(ids) == baseline.keys()
    eligible = [i for i in ids if AVAILABILITY.search(queries[i]["query"])
                and len(retriever.graph.named_sources(queries[i]["query"])) >= 2]
    print(f"Reconstructing {len(eligible)} eligible prompts", flush=True)
    updated = {}
    if eligible:
        for row, chosen in select_contexts(articles, queries, eligible, retriever, context):
            expected = baseline[row.index]
            _, _, old_evidence, old_tokens = compact(row.question, chosen, articles, context)
            assert old_tokens == int(expected["new_tokens"])
            old_recall = exact_ratio(old_evidence, row.references)
            assert old_recall == (float(expected["new_recall"]) if expected["new_recall"] else None)
            chosen, _, evidence, tokens, replacements = available_context(row, chosen, articles, retriever, context)
            assert [item.article for item in chosen] == list(map(int, expected["articles"].split()))
            updated[row.index] = tokens, exact_ratio(evidence, row.references), replacements
    rows, before, after = [], [], []
    rankings = {}
    for i in ids:
        base = baseline[i]
        old_recall = float(base["new_recall"]) if base["new_recall"] else None
        old_tokens = int(base["new_tokens"])
        tokens, recall, replacements = updated.get(i, (old_tokens, old_recall, {}))
        assert tokens <= CAP
        rankings[i] = list(map(int, base["articles"].split()))
        before.append({"id": i, "fact_recall": old_recall})
        after.append({"id": i, "fact_recall": recall})
        rows.append({"id":i, "articles":base["articles"], "baseline_tokens":old_tokens,
                     "tokens":tokens, "baseline_exact_fact_recall":old_recall, "exact_fact_recall":recall,
                     "eligible":i in updated, "replaced_articles":" ".join(map(str, replacements))})
    gold = gold_documents(articles, queries)
    previous = load_json(FACETS / "results.json")["facet"]
    values = metrics(rankings, gold, ids)
    assert abs(values["recall"] - previous["recall"]) < 1e-12
    before_recall = float(np.mean([r["fact_recall"] for r in before if r["fact_recall"] is not None]))
    assert abs(before_recall - previous["exact_fact_recall"]) < 1e-12
    counts = [r["tokens"] for r in rows]
    result = {"n": len(ids), "eligible": len(eligible),
              "changed": sum(bool(r["replaced_articles"]) for r in rows),
              "article_recall": values["recall"],
              "baseline_exact_fact_recall": before_recall,
              "exact_fact_recall": float(np.mean([r["fact_recall"] for r in after if r["fact_recall"] is not None])),
              "paired_exact_fact": fact_ci(before, after, gold),
              "baseline_mean_tokens": previous["mean_tokens"], "mean_tokens": float(np.mean(counts)),
              "max_tokens": max(counts), "within_cap": sum(t <= CAP for t in counts),
              "case_189": next(row for row in rows if row["id"] == 189)}
    with (output / "availability_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "availability_results.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--example", type=int)
    mode.add_argument("--evaluate", action="store_true")
    parser.add_argument("--api", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        if args.api:
            parser.error("--api requires --example")
        evaluate()
    else:
        print(json.dumps(run(args.example, args.api), ensure_ascii=False))
