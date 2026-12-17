import argparse
import json
import os
import sqlite3
from itertools import combinations
from urllib.request import Request, urlopen

import numpy as np
from scipy.special import expit

from benchmark import Context, gate_features, make_candidates, ranks
from prepare import OUT, datasets, load_json, load_model
from retrieval import Retriever


def graph_summary():
    with sqlite3.connect(OUT / "knowledge_graph.sqlite") as db:
        nodes = list(db.execute("SELECT type, COUNT(*) FROM node GROUP BY type"))
        edges = list(db.execute("SELECT type, COUNT(*) FROM edge GROUP BY type"))
        path = db.execute("""
            SELECT first.src, first.dst, second.src
            FROM edge AS first
            JOIN edge AS second ON second.dst=first.dst AND second.src>first.src
            WHERE first.type='mentions' AND second.type='mentions'
            ORDER BY first.weight+second.weight DESC LIMIT 1
        """).fetchone()
    db.close()
    print("Nodes:", dict(nodes))
    print("Edges:", dict(edges))
    print("Example path:", " → ".join(path))
    print("Graph indexing: 0 LLM tokens, local corpus processing")
    print("Shared embedding index:", load_json(OUT / "dataset.json")["embedding_index_tokens"],
          "MiniLM WordPiece input tokens")


def generate(prompt):
    endpoint = os.environ.get("GRAPHRAG_CHAT_URL")
    model = os.environ.get("GRAPHRAG_CHAT_MODEL")
    if not endpoint or not model:
        raise SystemExit("Set GRAPHRAG_CHAT_URL and GRAPHRAG_CHAT_MODEL for --generate.")
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("GRAPHRAG_CHAT_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(endpoint, headers=headers, data=json.dumps({
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "max_tokens": 220,
    }).encode("utf-8"), method="POST")
    with urlopen(request, timeout=90) as response:
        payload = json.load(response)
    return payload["choices"][0]["message"]["content"], payload.get("usage")


def predict_null(signals, graph, question, gate):
    features = gate_features(signals, graph, [question])[0]
    return float(expit(np.dot((features - gate["mean"]) / gate["scale"],
                              gate["coefficients"]) + gate["intercept"]))


def show_paths(retriever, chosen):
    pairs = []
    for first, second in combinations(chosen, 2):
        shared = retriever.graph.matrix[first].multiply(retriever.graph.matrix[second]).tocoo()
        if shared.nnz:
            best = shared.data.argmax()
            label = retriever.graph.labels[retriever.graph.entities[shared.col[best]]]
            pairs.append((float(shared.data[best]), first, label, second))
    for _, first, label, second in sorted(pairs, reverse=True)[:3]:
        print(f"  [{first}] → {label} ← [{second}]")


def main(args):
    if args.graph:
        graph_summary()
        return
    settings = load_json(OUT / "settings.json")
    articles, rows = datasets()
    retriever = Retriever(articles, load_json(OUT / "passages.json"), persist_graph=False)
    model = load_model(local_only=True) if args.question or args.interactive else None
    context = Context()
    gate = settings["gate"]

    def run(question, vector, example=None):
        signals = retriever.signals([question], vector)
        probability = predict_null(signals, retriever.graph, question, gate)
        print(f"\nQUESTION  {question}")
        print(f"NULL GATE  p={probability:.3f}, threshold={gate['threshold']:.3f}")
        if probability >= gate["threshold"] and not args.ignore_gate:
            print("Insufficient information. Generation prompt: 0 tokens; embedding lookup ran.")
        else:
            config = settings["rankers"][args.method]
            ranking = ranks(retriever.rank(signals, graph=retriever.graph, **config))[0]
            candidates = make_candidates(retriever, context, signals, 0, question, ranking,
                                         config["mode"], not args.full_chunks)
            chosen, prompt, tokens = context.render(question, candidates, args.budget)
            print(f"RETRIEVAL  {args.method}, {len(chosen)} articles, {tokens} WordPiece prompt tokens")
            for doc, text, _ in candidates:
                if doc in chosen:
                    print(f"\n{text}\n{articles[doc]['url']}")
            print("\nSHARED ENTITIES")
            show_paths(retriever, chosen)
            if args.generate and chosen:
                answer, usage = generate(prompt)
                print(f"\nGENERATED ANSWER  {answer}")
                if usage:
                    print("Provider usage:", usage)
        if example is not None:
            print("\nREFERENCE (shown only for the public benchmark demo):", example["answer"])

    if args.demo:
        vectors = np.load(OUT / "query_vectors.npy")
        kinds = ("comparison_query", "temporal_query", "null_query") if args.demo == "all" else (args.demo,)
        for kind in kinds:
            row = settings["demos"][kind]
            print(f"\n{'=' * 60}\n{kind} | held-out ID {row}")
            run(rows[row]["query"], vectors[row:row+1], rows[row])
    else:
        def custom(question):
            run(question, model.encode([question], normalize_embeddings=True, show_progress_bar=False))

        if args.question:
            custom(args.question)
        else:
            while True:
                try:
                    question = input("\nQuestion (Enter to quit): ").strip()
                except EOFError:
                    break
                if not question:
                    break
                custom(question)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--graph", action="store_true")
    actions.add_argument("--demo", choices=["all", "comparison_query", "temporal_query",
                                            "inference_query", "null_query"])
    actions.add_argument("--question")
    actions.add_argument("--interactive", action="store_true")
    parser.add_argument("--method", default="graphrag", choices=["graphrag", "graph", "vector",
                                                                "bm25", "hybrid", "metadata"])
    parser.add_argument("--budget", default=650, type=int)
    parser.add_argument("--ignore-gate", action="store_true")
    parser.add_argument("--full-chunks", action="store_true")
    parser.add_argument("--generate", action="store_true")
    main(parser.parse_args())
