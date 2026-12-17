import argparse
import csv
import sqlite3
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

from prepare import BOUNDARY, INSTRUCTIONS, OUT, datasets, load_json, write_json
from retrieval import Retriever, canonical, lexemes

TOP = 10
SEED = 42
BUDGETS = (300, 450, 650, 950, 1400)
METHODS = ("vector", "bm25", "hybrid", "metadata", "graph", "graphrag_unpruned", "graphrag")
DISPLAY = {
    "vector": "Vector RAG", "bm25": "BM25", "hybrid": "Vector + BM25",
    "metadata": "Vector + BM25 + source", "graph": "BM25 + graph",
    "graphrag_unpruned": "GraphRAG without neighbor pruning", "graphrag": "Hybrid GraphRAG",
}


def gold_documents(articles, queries):
    by_url = {article["url"]: i for i, article in enumerate(articles)}
    return [frozenset(by_url[item["url"]] for item in row["evidence_list"]) for row in queries]


def split_queries(queries, gold):
    labels = [row["question_type"] for row in queries]
    groups = ["docs:" + ",".join(map(str, sorted(docs))) if docs
              else "null:" + " ".join(row["query"].casefold().split())
              for docs, row in zip(gold, queries)]
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    dev, test = next(splitter.split(queries, labels, groups))
    assert not set(np.array(groups)[dev]) & set(np.array(groups)[test])
    return dev, test


def ranks(scores):
    return np.argsort(-scores, axis=1, kind="stable")[:, :TOP]


def metrics(order, gold, query_ids):
    records = []
    for row in query_ids:
        expected = gold[row]
        if not expected:
            continue
        returned = list(order[row])
        hits = [index + 1 for index, doc in enumerate(returned) if doc in expected]
        records.append([
            len(hits) / len(expected), 1 / hits[0] if hits else 0,
            bool(hits), len(hits) == len(expected),
        ])
    if not records:
        return dict.fromkeys(("recall", "mrr", "hit", "all_hit"))
    return dict(zip(("recall", "mrr", "hit", "all_hit"), map(float, np.mean(records, axis=0))))


def rank_configs(retriever, signals, gold, dev):
    configs = {}
    orders = {}
    tuning = []
    dev_signals = {key: value[dev] for key, value in signals.items()
                   if key in ("dense_doc", "bm25_doc", "entity", "source")}
    dev_gold = [gold[i] for i in dev]
    for name in METHODS:
        mode = "graphrag" if name == "graphrag_unpruned" else name
        graph_weights = (.04, .08, .12, .18, .24, .32, .45, .6) if mode in ("graph", "graphrag") else (0,)
        source_weights = (.08, .16, .24, .36, .5) if mode in ("metadata", "graph", "graphrag") else (0,)
        candidates = []
        for weight in graph_weights:
            for source in source_weights:
                config = {"mode": mode, "graph_weight": weight, "source_weight": source,
                          "prune": name != "graphrag_unpruned"}
                order = ranks(retriever.rank(dev_signals, graph=retriever.graph, **config))
                summary = metrics(order, dev_gold, range(len(dev)))
                candidates.append((summary["recall"], summary["all_hit"], summary["mrr"], config))
                tuning.append({"method": name, **config, **summary})
        _, _, _, best = max(candidates, key=lambda row: row[:3])
        configs[name] = best
        orders[name] = ranks(retriever.rank(signals, graph=retriever.graph, **best))
        print(f"Selected {name}: {best}", flush=True)
    return configs, orders, tuning


class Context:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(OUT / "tokenizer" / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def prefix(self, text, limit):
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        if len(encoded.ids) <= limit:
            return text
        return text[:encoded.offsets[limit - 1][1]] if limit > 0 else ""

    @staticmethod
    def prompt(question, snippets):
        return f"{INSTRUCTIONS}\n\nQuestion: {question}\n\nEvidence:\n" + "\n\n".join(snippets)

    def snippet(self, article, text, doc, terms, compressed):
        if compressed:
            sentences = BOUNDARY.split(text)
            best = sorted(range(len(sentences)), key=lambda i: (
                -len(terms.intersection(lexemes(sentences[i]))), i,
            ))[:2]
            text = self.prefix(" ".join(sentences[i] for i in sorted(best)), 64)
        return f"[{doc}] {article['title']} | {article['source']} | {article['published_at'][:10]}\n{text}"

    def render(self, question, candidates, budget, top_k=TOP):
        prefix = self.prompt(question, [])
        used = self.count(prefix)
        if used > budget:
            raise ValueError(f"Budget {budget} is too small for the instructions and question")
        chosen = []
        snippets = []
        for doc, text, length in candidates[:top_k]:
            if used + length <= budget:
                used += length
                chosen.append(doc)
                snippets.append(text)
        prompt = self.prompt(question, snippets)
        total = self.count(prompt)
        while total > budget:
            chosen.pop()
            snippets.pop()
            prompt = self.prompt(question, snippets)
            total = self.count(prompt)
        return chosen, prompt, total


def make_candidates(retriever, context, signals, row, question, ranking, mode, compressed):
    terms = set(lexemes(question))
    result = []
    for doc in ranking:
        chunk = retriever.pick(signals, row, doc, mode)
        text = context.snippet(retriever.articles[doc], retriever.chunks[chunk]["text"], doc, terms,
                               compressed=compressed)
        result.append((int(doc), text, context.count(text)))
    return result


def gate_features(signals, graph, texts):
    dense = np.sort(signals["dense_doc"], axis=1)[:, -5:]
    bm25 = np.sort(signals["bm25_doc"], axis=1)[:, -5:]
    entity = signals["entity_raw"]
    source = signals["source"]
    source_strength = np.max(np.where(source, signals["dense_doc"], 0), axis=1)
    per_query = np.array([
        [len(graph.named_sources(text)), len(graph.entity_terms(text)), len(lexemes(text))]
        for text in texts
    ])
    return np.column_stack((
        dense[:, -1], dense[:, -2], dense.mean(axis=1), dense[:, -1] - dense[:, -3],
        bm25[:, -1], bm25[:, -2], bm25.mean(axis=1), bm25[:, -1] - bm25[:, -3],
        entity.max(axis=1), (entity > 0).sum(axis=1), source_strength,
        source.sum(axis=1), per_query, bm25[:, -1] / np.maximum(1, per_query[:, -1]),
    ))


def gate_summary(labels, scores, threshold):
    predicted = scores >= threshold
    tp, fp = int(np.sum(predicted & labels)), int(np.sum(predicted & ~labels))
    tn, fn = int(np.sum(~predicted & ~labels)), int(np.sum(~predicted & labels))
    return {
        "true_null": tp, "false_rejection": fp, "true_answerable": tn, "missed_null": fn,
        "null_recall": tp / max(1, tp + fn), "null_precision": tp / max(1, tp + fp),
        "answerable_false_rejection_rate": fp / max(1, fp + tn),
        "null_f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def fit_gate(retriever, signals, texts, gold, dev, test):
    labels = np.array([not documents for documents in gold])
    features = gate_features(signals, retriever.graph, texts)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    model.fit(features[dev], labels[dev])
    scores = model.predict_proba(features)[:, 1]
    valid = scores[dev][~labels[dev]]
    threshold = float(np.nextafter(np.sort(valid)[-(int(len(valid) * .05) + 1)], np.inf))
    summaries = {"threshold": threshold, "dev": gate_summary(labels[dev], scores[dev], threshold),
                 "test": gate_summary(labels[test], scores[test], threshold)}
    scaler, lr = model.steps[0][1], model.steps[1][1]
    save = {"threshold": threshold, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coefficients": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
    return scores, save, summaries


def regression_intervals(orders, gold, test):
    ids = [row for row in test if gold[row]]
    rng = np.random.default_rng(SEED)
    groups = {}
    for idx, row in enumerate(ids):
        groups.setdefault(gold[row], []).append(idx)
    blocks = list(groups.values())
    intervals = {}
    for name in ("vector", "hybrid", "metadata"):
        difference = np.array([
            (len(gold[row].intersection(orders["graphrag"][row])) -
             len(gold[row].intersection(orders[name][row]))) / len(gold[row]) for row in ids
        ])
        sums = np.array([difference[block].sum() for block in blocks])
        sizes = np.array([len(block) for block in blocks])
        draws = rng.integers(len(blocks), size=(1500, len(blocks)))
        distribution = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        intervals[name] = {"difference": float(difference.mean()),
                           "ci95": np.quantile(distribution, (.025, .975)).tolist()}
    return intervals


def pareto(points):
    for point in points:
        point["pareto"] = not any(
            candidate["mean_tokens"] <= point["mean_tokens"] and candidate["recall"] >= point["recall"]
            and (candidate["mean_tokens"] < point["mean_tokens"] or candidate["recall"] > point["recall"])
            for candidate in points
        )


def context_sweep(retriever, context, signals, orders, configs, queries, gold, test, gate_scores, threshold):
    texts = [row["query"] for row in queries]
    reference_facts = {
        row: [canonical(item["fact"]) for item in queries[row]["evidence_list"]] for row in test
    }
    points = []
    store = {}
    fact_store = {}
    for name in ("vector", "hybrid", "metadata", "graphrag"):
        for compressed in ((False, True) if name in ("vector", "graphrag") else (True,)):
            candidates = {
                row: make_candidates(retriever, context, signals, row, texts[row], orders[name][row],
                                     configs[name]["mode"], compressed)
                for row in test
            }
            for budget in BUDGETS:
                packed = {}
                fact_coverage = {}
                token_count = []
                for row in test:
                    packed[row], prompt, tokens = context.render(texts[row], candidates[row], budget)
                    token_count.append(tokens)
                    if reference_facts[row]:
                        excerpt = " " + canonical(prompt.partition("\n\nEvidence:\n")[2]) + " "
                        fact_coverage[row] = sum(
                            f" {fact} " in excerpt for fact in reference_facts[row]
                        ) / len(reference_facts[row])
                points.append({"method": name, "compressed": compressed, "budget": budget,
                               "mean_tokens": float(np.mean(token_count)),
                               "p95_tokens": float(np.percentile(token_count, 95)),
                               "exact_fact_recall": float(np.mean(list(fact_coverage.values()))),
                               **metrics(packed, gold, test)})
                if name == "graphrag" and compressed and budget == 650:
                    store = packed
                    fact_store = fact_coverage
                    accepted = np.array([gate_scores[row] < threshold for row in test])
                    reduced = {int(row): packed[row] if ok else [] for row, ok in zip(test, accepted)}
                    points.append({
                        "method": "graphrag_gate", "compressed": True, "budget": budget,
                        "mean_tokens": float(np.mean(np.array(token_count) * accepted)),
                        "p95_tokens": float(np.percentile(np.array(token_count) * accepted, 95)),
                        "exact_fact_recall": float(np.mean([
                            value if gate_scores[row] < threshold else 0
                            for row, value in fact_coverage.items()
                        ])),
                        **metrics(reduced, gold, test),
                    })
    pareto(points)
    return points, store, fact_store


def export_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    articles, queries = datasets()
    gold = gold_documents(articles, queries)
    dev, test = split_queries(queries, gold)
    write_json(OUT / "split.json", {"seed": SEED, "dev": dev.tolist(), "test": test.tolist()})
    texts = [row["query"] for row in queries]
    retriever = Retriever(articles, load_json(OUT / "passages.json"))
    print("Graph persisted; building retrieval signals", flush=True)
    signals = retriever.signals(texts, np.load(OUT / "query_vectors.npy"))
    configs, orders, tuning = rank_configs(retriever, signals, gold, dev)
    gate_scores, gate_settings, gate = fit_gate(retriever, signals, texts, gold, dev, test)
    print("Rankers frozen; scoring contexts on held-out queries", flush=True)
    context = Context()
    points, packed, fact_coverage = context_sweep(
        retriever, context, signals, orders, configs, queries, gold, test, gate_scores, gate["threshold"]
    )
    rankings = []
    types = sorted({row["question_type"] for row in queries})
    for name, order in orders.items():
        for k in (3, 5, TOP):
            for kind in ("all_answerable", *(kind for kind in types if kind != "null_query")):
                ids = [row for row in test if gold[row] and
                       (kind == "all_answerable" or queries[row]["question_type"] == kind)]
                rankings.append({"method": name, "k": k, "type": kind, "n": len(ids),
                                 **metrics(order[:, :k], gold, ids)})
    with sqlite3.connect(OUT / "knowledge_graph.sqlite") as db:
        graph = {
            "nodes": dict(db.execute("SELECT type, COUNT(*) FROM node GROUP BY type")),
            "edges": dict(db.execute("SELECT type, COUNT(*) FROM edge GROUP BY type")),
            "neighbors_pruned": int(np.count_nonzero(retriever.graph.pruned)),
            "neighbors_unpruned": int(np.count_nonzero(retriever.graph.doc_links)),
        }
    db.close()
    graph["sqlite_bytes"] = (OUT / "knowledge_graph.sqlite").stat().st_size
    demos = {}
    for kind in types:
        options = [int(i) for i in test if queries[i]["question_type"] == kind]
        if kind == "null_query":
            demo = max(options, key=lambda i: gate_scores[i])
        else:
            accepted = [i for i in options if gate_scores[i] < gate["threshold"]]
            demo = max(accepted or options, key=lambda i: (
                gold[i].issubset(packed[i]), fact_coverage[i], -i,
            ))
        demos[kind] = demo
    result = {
        "split_counts": {"dev": dict(Counter(queries[i]["question_type"] for i in dev)),
                         "test": dict(Counter(queries[i]["question_type"] for i in test))},
        "dataset": load_json(OUT / "dataset.json"), "graph": graph,
        "metrics": rankings, "context": points, "gate": gate, "demos": demos,
        "intervals": regression_intervals(orders, gold, test),
    }
    write_json(OUT / "settings.json", {"rankers": configs, "gate": gate_settings, "demos": demos})
    write_json(OUT / "results.json", result)
    export_csv(OUT / "ranking.csv", rankings)
    export_csv(OUT / "context.csv", points)
    export_csv(OUT / "dev_tuning.csv", tuning)
    export_csv(OUT / "predictions.csv", [
        {"id": int(i), "type": queries[i]["question_type"], "gold": " ".join(map(str, sorted(gold[i]))),
         "null_probability": float(gate_scores[i]), "packed_graph_650": " ".join(map(str, packed[i])),
         **{name: " ".join(map(str, order[i])) for name, order in orders.items()}}
        for i in test
    ])
    print(f"Finished {len(test)} held-out queries; results in {OUT}", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    run()
