import argparse
import csv
import os
import re
from collections import defaultdict
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
from joblib import dump, load
from sklearn.ensemble import HistGradientBoostingClassifier

from benchmark import TOP, Context, gold_documents, make_candidates, metrics, pareto
from demo import generate, predict_null
from prepare import OUT, datasets, load_json, load_model, write_json
from retrieval import Retriever, canonical, lexemes, scale_rows

FOLLOWUP = OUT / "followup"
BUDGETS = (300, 400, 450, 500, 550, 600, 650, 800, 950, 1400)
COMPACT_INSTRUCTIONS = "Use only these excerpts. Cite [article ids]. If unsupported, say Insufficient information."


def date_features(articles, questions):
    month_names = (
        "January February March April May June July August September October November December".split()
    )
    date_patterns = {}
    for article in articles:
        day = article["published_at"][:10]
        date = datetime.fromisoformat(day)
        month = month_names[date.month - 1]
        variants = (month, month[:3], "Sept") if date.month == 9 else (month, month[:3])
        prefix = "(?:" + "|".join(variants) + ")\\.?"
        date_patterns[day] = re.compile(
            rf"\b(?:{prefix}\s+0?{date.day}(?:st|nd|rd|th)?(?:,?\s+{date.year})?|"
            rf"0?{date.day}\s+{prefix}(?:\s+{date.year})?|{day})\b", re.I
        )
    date_matches = {day: np.array([bool(pattern.search(q)) for q in questions])
                    for day, pattern in date_patterns.items()}
    explicit_day = np.column_stack([date_matches[a["published_at"][:10]] for a in articles])
    times = {a["published_at"][11:19] for a in articles}
    time_matches = {time: np.array([time in q for q in questions]) for time in times}
    explicit_time = np.column_stack([time_matches[a["published_at"][11:19]] for a in articles])
    return explicit_day, explicit_time


def descending(matrix):
    return np.argsort(-matrix, axis=1, kind="stable")


def rank_feature(matrix):
    order = descending(matrix)
    inverse = np.empty(order.shape, dtype=np.int16)
    np.put_along_axis(inverse, order, np.broadcast_to(np.arange(order.shape[1]), order.shape), axis=1)
    return 1 / (1 + inverse)


def graph_features(retriever, signals, initial):
    graph = retriever.graph
    match = signals["entity"]
    seed_score = initial + .10 * match
    seed_order = descending(seed_score)
    outputs = [match, signals["entity_raw"], rank_feature(match)]
    for count in (4, 12):
        seeds = seed_order[:, :count]
        weights = np.zeros_like(seed_score)
        np.put_along_axis(weights, seeds, np.take_along_axis(seed_score, seeds, axis=1) ** 3, axis=1)
        scores = weights @ graph.pruned
        outputs.extend((scores, scale_rows(scores)))
        outputs.append(graph.pruned[seeds].max(axis=1))
    return outputs


def ranking_features(retriever, signals, questions):
    dense = signals["dense_doc"]
    keyword = signals["bm25_doc"]
    source = signals["source"]
    d_scale, k_scale = scale_rows(dense), scale_rows(keyword)
    blended = .48 * d_scale + .52 * k_scale
    metadata = blended + .36 * source
    date, time = date_features(retriever.articles, questions)
    title_words = [set(lexemes(article["title"])) for article in retriever.articles]
    query_words = [set(lexemes(question)) for question in questions]
    title_match = np.array([
        [len(query.intersection(title)) / max(1, len(title)) for title in title_words]
        for query in query_words
    ], dtype=np.float32)
    source_groups = defaultdict(list)
    for doc, article in enumerate(retriever.articles):
        source_groups[article["source"]].append(doc)
    source_rank = np.zeros_like(dense)
    for docs in source_groups.values():
        source_rank[:, docs] = rank_feature(blended[:, docs])
    flat = [
        dense, keyword, d_scale, k_scale, source, blended, metadata, source_rank, date, time,
        title_match, rank_feature(dense), rank_feature(keyword), rank_feature(metadata),
        source * date, source * time,
    ]
    return flat, graph_features(retriever, signals, metadata), metadata


def candidate_documents(metadata, keyword, dense, date):
    by_metadata = descending(metadata)[:, :65]
    by_keyword = descending(keyword)[:, :25]
    by_dense = descending(dense)[:, :25]
    by_date = descending(metadata + .15 * date)[:, :25]
    mask = np.zeros(metadata.shape, dtype=bool)
    for docs in (by_metadata, by_keyword, by_dense, by_date):
        np.put_along_axis(mask, docs, True, axis=1)
    return mask


def supervised_orders(flat, graph, candidate, gold, dev):
    rows, docs = np.where(candidate)
    labels = np.fromiter((doc in gold[row] for row, doc in zip(rows, docs)), bool)
    train_mask = np.isin(rows, [row for row in dev if gold[row]])
    fit_y = labels[train_mask]
    weight = np.where(fit_y, (1 - fit_y.mean()) / fit_y.mean(), 1)
    orders = {}
    for name, features in (("learned_flat", flat), ("learned_graph", flat + graph)):
        design = np.column_stack([feature[rows, docs] for feature in features])
        classifier = HistGradientBoostingClassifier(
            max_iter=110, max_leaf_nodes=15, min_samples_leaf=65, l2_regularization=1.5,
            early_stopping=False, random_state=42,
        )
        classifier.fit(design[train_mask], fit_y, sample_weight=weight)
        dump(classifier, FOLLOWUP / f"{name}.joblib", compress=3)
        scores = np.full(candidate.shape, -np.inf)
        scores[rows, docs] = classifier.decision_function(design)
        orders[name] = descending(scores)[:, :TOP]
        print(f"Fitted {name} on {len(fit_y)} document pairs from the original dev split", flush=True)
    return orders


class BriefContext(Context):
    @staticmethod
    def prompt(question, snippets):
        return f"{COMPACT_INSTRUCTIONS}\n{question}\n\nExcerpts:\n" + "\n".join(snippets)


def cached_candidates(retriever, standard, brief, signals, row, question, order):
    original = make_candidates(retriever, standard, signals, row, question, order, "graphrag", True)
    lean = []
    for doc, block, _ in original:
        article = retriever.articles[doc]
        passage = block.partition("\n")[2]
        text = f"[{doc}] {article['source']} {article['published_at'][:10]}\n{passage}"
        lean.append((doc, text, brief.count(text)))
    return {"standard": original, "brief": original, "lean": lean}


def fact_recall(excerpts, facts):
    normalized = f" {canonical(excerpts)} "
    return sum(f" {fact} " in normalized for fact in facts) / len(facts)


def sweep(retriever, signals, orders, gold, queries, test):
    standard, brief = Context(), BriefContext()
    facts = {i: [canonical(e["fact"]) for e in queries[i]["evidence_list"]] for i in test}
    result = []
    for name, order in orders.items():
        if name not in ("original_flat", "original_graph", "learned_flat", "learned_graph"):
            continue
        cache = {
            i: cached_candidates(retriever, standard, brief, signals, i, queries[i]["query"], order[i])
            for i in test
        }
        for style, budget in product(("standard", "brief", "lean"), BUDGETS):
            context = standard if style == "standard" else brief
            packed, lengths, coverage = {}, [], []
            marker = "\n\nEvidence:\n" if style == "standard" else "\n\nExcerpts:\n"
            for i in test:
                docs, prompt, tokens = context.render(queries[i]["query"], cache[i][style], budget)
                assert tokens <= budget
                packed[i] = docs
                lengths.append(tokens)
                if facts[i]:
                    coverage.append(fact_recall(prompt.partition(marker)[2], facts[i]))
            result.append({
                "method": name, "style": style, "budget": budget, "mean_tokens": float(np.mean(lengths)),
                "p95_tokens": float(np.percentile(lengths, 95)), "exact_fact_recall": float(np.mean(coverage)),
                **metrics(packed, gold, test),
            })
        print(f"Finished packing {name}", flush=True)
    pareto(result)
    return result


def paired_comparison(graph, flat, gold, test):
    blocks = defaultdict(list)
    for row in test:
        expected = gold[row]
        if expected:
            advantage = len(expected.intersection(graph[row])) - len(expected.intersection(flat[row]))
            blocks[expected].append(advantage / len(expected))
    sums = np.array([sum(values) for values in blocks.values()])
    sizes = np.array([len(values) for values in blocks.values()])
    draws = np.random.default_rng(42).integers(len(sizes), size=(2000, len(sizes)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {"delta": float(sums.sum() / sizes.sum()), "ci95": np.quantile(boot, [.025, .975]).tolist()}


def csv_output(name, records):
    with (FOLLOWUP / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run(rank_only=False):
    articles, queries = datasets()
    split = load_json(OUT / "split.json")
    previous = load_json(OUT / "settings.json")["rankers"]
    dev, test = split["dev"], split["test"]
    gold = gold_documents(articles, queries)
    retriever = Retriever(articles, load_json(OUT / "passages.json"), persist_graph=False)
    questions = [query["query"] for query in queries]
    signals = retriever.signals(questions, np.load(OUT / "query_vectors.npy"))
    flat, graph, metadata = ranking_features(retriever, signals, questions)
    candidate = candidate_documents(metadata, signals["bm25_doc"], signals["dense_doc"], flat[8])
    orders = {
        name: descending(retriever.rank(signals, graph=retriever.graph, **previous[method]))[:, :TOP]
        for name, method in (("original_flat", "metadata"), ("original_graph", "graphrag"))
    }
    FOLLOWUP.mkdir(exist_ok=True)
    orders.update(supervised_orders(flat, graph, candidate, gold, dev))
    ranking = [{"method": name, "k": k, **metrics(order[:, :k], gold, test)}
               for name, order in orders.items() for k in (3, 5, TOP)]
    print("Ranking results:", ranking, flush=True)
    write_json(FOLLOWUP / "ranking.json", {
        "ranking": ranking,
        "against_learned_flat": paired_comparison(orders["learned_graph"], orders["learned_flat"], gold, test),
        "against_original_flat": paired_comparison(orders["learned_graph"], orders["original_flat"], gold, test),
    })
    csv_output("ranking.csv", ranking)
    if rank_only:
        return
    contexts = sweep(retriever, signals, orders, gold, queries, test)
    csv_output("context.csv", contexts)
    write_json(FOLLOWUP / "context.json", contexts)
    csv_output("predictions.csv", [
        {"id": row, "gold": " ".join(map(str, sorted(gold[row]))),
         **{name: " ".join(map(str, order[row])) for name, order in orders.items()}}
        for row in test
    ])


def generation_record(prompt, packed_tokens, chosen, articles, question, reference, args, gate_probability):
    if chosen:
        if args.concise:
            citation = "Cite both supporting article IDs" if len(chosen) == 2 else "Cite the supporting article IDs"
            instructions = (
                f"Answer in at most two sentences using only the excerpts. {citation} as [id]. "
                "If the evidence is insufficient, say Insufficient information."
            )
            prompt = prompt.partition("\n")[2]
        else:
            instructions = (
                "Give a direct answer, then briefly connect the evidence from the excerpts. "
                "Cite each supported claim using article IDs like [123]. "
                "If evidence is insufficient, explicitly say what is missing."
            )
        answer, usage = generate(f"{instructions}\n\n{prompt}")
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("The provider returned no text answer.")
        citation_groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)
        cited = sorted({int(doc) for group in citation_groups for doc in re.findall(r"\d+", group)})
    else:
        answer = "Insufficient information."
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        cited = []
    counts = usage or {}
    print(f"\nANSWER: {answer}")
    print("LLM TOKENS — "
          f"prompt: {counts.get('prompt_tokens', 'unavailable')}, "
          f"completion: {counts.get('completion_tokens', 'unavailable')}, "
          f"total: {counts.get('total_tokens', 'unavailable')}")
    if cited:
        print(f"Citations: {cited}; absent from retrieved context: {sorted(set(cited) - set(chosen))}")
        for doc in cited:
            if doc in chosen:
                print(f"[{doc}] {articles[doc]['url']}")
    if reference is not None:
        print(f"REFERENCE (benchmark): {reference}")
    if args.save_generation:
        write_json(args.save_generation, {
            "example_id": args.example, "question": question, "reference": reference,
            "method": "learned_flat" if args.no_graph else "learned_graph",
            "budget_wordpiece": args.budget, "model": os.environ.get("GRAPHRAG_CHAT_MODEL"),
            "packed_prompt_wordpiece": packed_tokens,
            "max_articles": args.max_articles, "concise": args.concise,
            "gate_probability": gate_probability, "llm_called": bool(chosen), "article_ids": chosen,
            "answer": answer, "cited_article_ids": cited, "citations_outside_context": sorted(set(cited) - set(chosen)),
            "provider_usage": usage,
        })


def live(args):
    articles, queries = datasets()
    retriever = Retriever(articles, load_json(OUT / "passages.json"), persist_graph=False)
    reference = None
    if args.example is not None:
        if not 0 <= args.example < len(queries):
            raise SystemExit(f"Example id must be between 0 and {len(queries) - 1}.")
        question = queries[args.example]["query"]
        reference = queries[args.example]["answer"]
        vector = np.load(OUT / "query_vectors.npy")[args.example:args.example + 1]
    else:
        question = args.question
        vector = load_model(local_only=True).encode([question], normalize_embeddings=True,
                                                   show_progress_bar=False)
    signals = retriever.signals([question], vector)
    gate_probability = None
    if args.generate:
        gate = load_json(OUT / "settings.json")["gate"]
        gate_probability = predict_null(signals, retriever.graph, question, gate)
        print(f"NULL GATE — p={gate_probability:.3f}, threshold={gate['threshold']:.3f}")
        if gate_probability >= gate["threshold"]:
            print(f"QUESTION: {question}\nThe null gate ended the query before the LLM call.")
            generation_record("", 0, [], articles, question, reference, args, gate_probability)
            return
    flat, graph, metadata = ranking_features(retriever, signals, [question])
    docs = np.flatnonzero(candidate_documents(metadata, signals["bm25_doc"], signals["dense_doc"], flat[8])[0])
    features = flat if args.no_graph else flat + graph
    design = np.column_stack([feature[0, docs] for feature in features])
    model_name = "learned_flat" if args.no_graph else "learned_graph"
    model = load(FOLLOWUP / f"{model_name}.joblib")
    order = docs[np.argsort(-model.decision_function(design), kind="stable")[:TOP]]
    standard, brief = Context(), BriefContext()
    candidates = cached_candidates(retriever, standard, brief, signals, 0, question, order)[args.style]
    context = standard if args.style == "standard" else brief
    chosen, prompt, tokens = context.render(question, candidates, args.budget, top_k=args.max_articles)
    print(f"{model_name} | budget={args.budget} | {tokens} WordPiece tokens | article ids={chosen}")
    print(prompt)
    if args.generate:
        generation_record(prompt, tokens, chosen, articles, question, reference, args, gate_probability)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rank-only", action="store_true")
    mode.add_argument("--question")
    mode.add_argument("--example", type=int)
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--style", choices=("standard", "brief", "lean"), default="lean")
    parser.add_argument("--budget", type=int, default=450)
    parser.add_argument("--max-articles", type=int, choices=range(1, TOP + 1), default=TOP)
    parser.add_argument("--generate", action="store_true", help="Generate an answer and print API usage.")
    parser.add_argument("--concise", action="store_true", help="Ask the model for up to two sentences.")
    parser.add_argument("--save-generation", type=Path, help="Save the answer and API usage as JSON.")
    args = parser.parse_args()
    if args.save_generation and not args.generate:
        parser.error("--save-generation requires --generate")
    if args.concise and not args.generate:
        parser.error("--concise requires --generate")
    if args.generate and args.example is None and not args.question:
        parser.error("--generate requires --example or --question")
    if args.example is not None or args.question:
        live(args)
    else:
        run(rank_only=args.rank_only)
