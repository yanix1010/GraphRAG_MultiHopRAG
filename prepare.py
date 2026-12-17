import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
REVISION = "71ac0d0"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DATA_FILES = ("corpus.json", "MultiHopRAG.json")
INSTRUCTIONS = (
    "Answer using the evidence below. Cite article ids in brackets. "
    "If the evidence cannot establish the answer, say Insufficient information."
)
BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def datasets():
    articles, queries = (load_json(ROOT / name) for name in DATA_FILES)
    if len(articles) != 609 or len(queries) != 2556:
        raise ValueError(f"Unexpected dataset version: {len(articles)}, {len(queries)}")
    urls = {article["url"] for article in articles}
    if len(urls) != 609:
        raise ValueError("Duplicate corpus URLs")
    if any(evidence["url"] not in urls for row in queries for evidence in row["evidence_list"]):
        raise ValueError("Evidence URL missing from the corpus")
    return articles, queries


def download():
    for name in DATA_FILES:
        target = ROOT / name
        if not target.exists():
            partial = target.with_suffix(".part")
            urlretrieve(
                f"https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/{REVISION}/{name}",
                partial,
            )
            partial.replace(target)
    datasets()


def passages(articles):
    for article_id, article in enumerate(articles):
        sentences = []
        for sentence in BOUNDARY.split(" ".join(article["body"].split())):
            words = sentence.split()
            sentences.extend(" ".join(words[start:start + 75]) for start in range(0, len(words), 75))
        end = 0
        while end < len(sentences):
            start = end
            if start and len(sentences[start - 1].split()) <= 35:
                start -= 1
            end = max(end, start + 1)
            while end < len(sentences) and sum(len(s.split()) for s in sentences[start:end]) < 100:
                end += 1
            yield {"doc": article_id, "text": " ".join(sentences[start:end])}


def passage_input(article, passage):
    return f"{article['title']} | {article['source']} | {article['published_at'][:10]}\n{passage['text']}"


def load_model(local_only):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(6, os.cpu_count() or 1))
    return SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu", local_files_only=local_only)


def prepare(local_only):
    articles, queries = datasets()
    OUT.mkdir(exist_ok=True)
    chunks = list(passages(articles))
    fingerprints = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in DATA_FILES}
    model = load_model(local_only)
    model.tokenizer.save_pretrained(OUT / "tokenizer")
    write_json(OUT / "passages.json", chunks)
    inputs = [passage_input(articles[chunk["doc"]], chunk) for chunk in chunks]
    query_inputs = [query["query"] for query in queries]
    for name, texts in (("passage_vectors", inputs), ("query_vectors", query_inputs)):
        file = OUT / f"{name}.npy"
        signature = hashlib.sha256(json.dumps([MODEL_REVISION, texts]).encode()).hexdigest()
        marker = OUT / f"{name}.sha256"
        if not (file.exists() and marker.exists() and marker.read_text() == signature):
            vectors = model.encode(
                texts, batch_size=48, normalize_embeddings=True, show_progress_bar=True,
            )
            temporary = file.with_suffix(".tmp.npy")
            np.save(temporary, vectors)
            temporary.replace(file)
            marker.write_text(signature)
        print(f"{name}: {len(texts)}", flush=True)
    encoded = model.tokenizer(inputs, truncation=True, max_length=model.max_seq_length,
                              return_length=True)["length"]
    write_json(OUT / "dataset.json", {
        "revision": REVISION, "sha256": fingerprints, "articles": len(articles),
        "questions": len(queries), "passages": len(chunks), "model": MODEL,
        "model_revision": MODEL_REVISION, "embedding_index_tokens": sum(encoded),
        "embedding_tokenizer": "MiniLM WordPiece", "graph_index_llm_tokens": 0,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    if args.download:
        download()
    prepare(args.local_only)
