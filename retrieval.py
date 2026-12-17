import re
import sqlite3
import unicodedata
from collections import Counter
from itertools import combinations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.preprocessing import normalize

from prepare import BOUNDARY, OUT, passage_input

WORD = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?", re.I)
NAME = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9’'-]*|[A-Z0-9]{2,})(?:\s+(?:(?:of|and|the)\s+)?"
    r"(?:[A-Z][A-Za-z0-9’'-]*|[A-Z0-9]{2,})){0,4}\b"
)
STOP = ENGLISH_STOP_WORDS | {
    "article", "report", "according", "published", "reports", "information", "reported",
    "news", "says", "said", "share", "sign", "read", "subscribe", "newsletter",
}


def canonical(text):
    return " ".join(WORD.findall(unicodedata.normalize("NFKC", text).casefold()))


def lexemes(text):
    return [word for word in canonical(text).split() if word not in STOP and len(word) > 1]


def mentions(text):
    for match in NAME.finditer(text):
        label = match.group()
        parts = WORD.findall(label)
        while parts and parts[0].casefold() in STOP:
            parts.pop(0)
        while parts and parts[-1].casefold() in STOP:
            parts.pop()
        if not parts or (len(parts) == 1 and len(parts[0]) < 3):
            continue
        if len(parts) == 1 and not parts[0].isupper() and match.start() == 0:
            continue
        key = canonical(" ".join(parts))
        if key and not key.isdecimal():
            yield key, " ".join(parts)


def scale_rows(scores):
    floor = np.median(scores, axis=1, keepdims=True)
    span = np.maximum(scores.max(axis=1, keepdims=True) - floor, 1e-8)
    return np.clip((scores - floor) / span, 0, 1).astype(np.float32)


class BM25:
    def __init__(self, texts):
        self.encoder = CountVectorizer(tokenizer=lexemes, token_pattern=None, ngram_range=(1, 2),
                                       lowercase=False, dtype=np.float32)
        counts = self.encoder.fit_transform(texts).tocoo()
        length = np.asarray(counts.tocsr().sum(axis=1)).ravel()
        frequency = np.bincount(counts.col, minlength=counts.shape[1])
        self.idf = np.log1p((counts.shape[0] - frequency + .5) / (frequency + .5))
        norm = 1.2 * (.25 + .75 * length[counts.row] / max(length.mean(), 1))
        weights = counts.data * 2.2 / (counts.data + norm)
        self.index = sparse.csr_matrix((weights, (counts.row, counts.col)), shape=counts.shape)

    def search(self, texts):
        terms = self.encoder.transform(texts)
        terms.data[:] = 1
        return (terms.multiply(self.idf) @ self.index.T).toarray().astype(np.float32)


class KnowledgeGraph:
    def __init__(self, articles, passages, persist=True):
        self.articles = articles
        doc_mentions = [Counter() for _ in articles]
        self.labels = {}
        self.evidence = {}
        relation_evidence = {}
        for doc, article in enumerate(articles):
            for key, label in mentions(article["title"]):
                doc_mentions[doc][key] += 3
                self.labels.setdefault(key, label)
        for i, passage in enumerate(passages):
            doc = passage["doc"]
            for sentence in BOUNDARY.split(passage["text"]):
                entities = dict(mentions(sentence))
                for key, label in entities.items():
                    self.labels.setdefault(key, label)
                    doc_mentions[doc][key] += 1
                    self.evidence.setdefault((doc, key), i)
                for a, b in combinations(sorted(entities)[:10], 2):
                    relation_evidence.setdefault((a, b), i)
        df = Counter(entity for entities in doc_mentions for entity in entities)
        self.entities = sorted(key for key, count in df.items() if 2 <= count <= 70)
        self.lookup = {key: i for i, key in enumerate(self.entities)}
        self.idf = np.array([np.log1p(len(articles) / df[key]) for key in self.entities], dtype=np.float32)
        self.sources = sorted({article["source"] for article in articles}, key=len, reverse=True)
        self.source_patterns = {
            source: re.compile(r"(?<!\w)" + re.escape(canonical(source)) + r"(?!\w)")
            for source in self.sources if len(canonical(source)) >= 3
        }
        coordinates = [
            (doc, self.lookup[key], float(np.log1p(count) * self.idf[self.lookup[key]]))
            for doc, entities in enumerate(doc_mentions) for key, count in entities.items()
            if key in self.lookup
        ]
        rows, cols, values = zip(*coordinates)
        matrix = sparse.csr_matrix((values, (rows, cols)), shape=(len(articles), len(self.entities)),
                                   dtype=np.float32)
        self.matrix = normalize(matrix)
        self.doc_links = (self.matrix @ self.matrix.T).toarray()
        np.fill_diagonal(self.doc_links, 0)
        self.pruned = self.doc_links.copy()
        discard = np.argsort(self.pruned, axis=1)[:, :-20]
        np.put_along_axis(self.pruned, discard, 0, axis=1)
        self.relations = [
            (a, b, passage) for (a, b), passage in relation_evidence.items()
            if a in self.lookup and b in self.lookup
        ]
        if persist:
            self.save(passages, doc_mentions)

    def entity_terms(self, text):
        words = canonical(text).split()
        return {
            " ".join(words[start:start + size])
            for size in range(1, 7) for start in range(len(words) - size + 1)
            if " ".join(words[start:start + size]) in self.lookup
        }

    def named_sources(self, text):
        normalized = canonical(text)
        return [source for source, pattern in self.source_patterns.items() if pattern.search(normalized)]

    def query_features(self, texts):
        coords = [(i, self.lookup[key], float(self.idf[self.lookup[key]]))
                  for i, text in enumerate(texts) for key in self.entity_terms(text)]
        if coords:
            rows, cols, values = zip(*coords)
        else:
            rows, cols, values = [], [], []
        query = sparse.csr_matrix((values, (rows, cols)),
                                  shape=(len(texts), len(self.entities)), dtype=np.float32)
        entity_match = (normalize(query) @ self.matrix.T).toarray()
        flags = np.zeros_like(entity_match)
        by_source = {source: [i for i, article in enumerate(self.articles)
                              if article["source"] == source] for source in self.sources}
        for i, text in enumerate(texts):
            for source in self.named_sources(text):
                flags[i, by_source[source]] = 1
        return entity_match, flags

    def save(self, passages, doc_mentions):
        target = OUT / "knowledge_graph.sqlite"
        temporary = target.with_suffix(".tmp")
        temporary.unlink(missing_ok=True)
        local_id = lambda doc: f"article:{doc}"
        with sqlite3.connect(temporary) as db:
            db.executescript("""
                CREATE TABLE node (id TEXT PRIMARY KEY, type TEXT, label TEXT);
                CREATE TABLE passage (id INTEGER PRIMARY KEY, article INTEGER, text TEXT);
                CREATE TABLE edge (src TEXT, dst TEXT, type TEXT, passage INTEGER, weight REAL,
                    FOREIGN KEY(src) REFERENCES node(id), FOREIGN KEY(dst) REFERENCES node(id),
                    FOREIGN KEY(passage) REFERENCES passage(id));
                CREATE TABLE article (id INTEGER PRIMARY KEY, title TEXT, url TEXT, source TEXT,
                    published_at TEXT, category TEXT);
            """)
            db.execute("PRAGMA foreign_keys=ON")
            db.executemany("INSERT INTO passage VALUES (?, ?, ?)",
                           ((i, p["doc"], p["text"]) for i, p in enumerate(passages)))
            db.executemany("INSERT INTO node VALUES (?, 'entity', ?)",
                           ((f"entity:{key}", self.labels[key]) for key in self.entities))
            db.executemany("INSERT INTO article VALUES (?, ?, ?, ?, ?, ?)", (
                (i, a["title"], a["url"], a["source"], a["published_at"], a["category"])
                for i, a in enumerate(self.articles)
            ))
            for doc, article in enumerate(self.articles):
                identifier = local_id(doc)
                db.execute("INSERT INTO node VALUES (?, 'article', ?)", (identifier, article["title"]))
                for field, kind, value in (
                    ("source", "published_by", article["source"]),
                    ("date", "published_on", article["published_at"][:10]),
                    ("category", "about_category", article["category"]),
                ):
                    node = f"{field}:{value}"
                    db.execute("INSERT OR IGNORE INTO node VALUES (?, ?, ?)", (node, field, value))
                    db.execute("INSERT INTO edge VALUES (?, ?, ?, NULL, 1)", (identifier, node, kind))
                db.executemany("INSERT INTO edge VALUES (?, ?, 'mentions', ?, ?)", (
                    (identifier, f"entity:{key}", self.evidence.get((doc, key)),
                     np.log1p(count) * self.idf[self.lookup[key]])
                    for key, count in doc_mentions[doc].items() if key in self.lookup
                ))
            db.executemany("INSERT INTO edge VALUES (?, ?, 'co_mentioned', ?, 1)",
                           ((f"entity:{a}", f"entity:{b}", p) for a, b, p in self.relations))
            db.execute("CREATE INDEX edge_from ON edge(src, type)")
            db.execute("CREATE INDEX edge_to ON edge(dst, type)")
        db.close()
        temporary.replace(target)


class Retriever:
    def __init__(self, articles, chunks, persist_graph=True):
        self.articles = articles
        self.chunks = chunks
        self.starts = np.flatnonzero(np.r_[True, np.diff([chunk["doc"] for chunk in chunks]) != 0])
        self.ends = np.r_[self.starts[1:], len(chunks)]
        self.vectors = np.load(OUT / "passage_vectors.npy")
        self.bm25 = BM25([passage_input(articles[c["doc"]], c) for c in chunks])
        self.graph = KnowledgeGraph(articles, chunks, persist=persist_graph)

    def signals(self, texts, vectors):
        dense = vectors @ self.vectors.T
        lexical = self.bm25.search(texts)
        entity, source = self.graph.query_features(texts)
        return {
            "dense_raw": dense,
            "bm25_raw": lexical,
            "dense_doc": np.maximum.reduceat(dense, self.starts, axis=1),
            "bm25_doc": np.maximum.reduceat(lexical, self.starts, axis=1),
            "entity": scale_rows(entity),
            "entity_raw": entity,
            "source": source,
        }

    @staticmethod
    def rank(signals, mode, graph_weight=.2, source_weight=.18, graph=None, prune=True):
        dense, lexical = (scale_rows(signals[key]) for key in ("dense_doc", "bm25_doc"))
        match = signals["entity"]
        source = signals["source"]
        base = .48 * dense + .52 * lexical
        if mode == "vector":
            return dense
        if mode == "bm25":
            return lexical
        if mode == "hybrid":
            return base
        if mode == "metadata":
            return base + source_weight * source
        initial = (base if mode == "graphrag" else lexical) + source_weight * source
        seed_score = initial + .10 * match
        seeds = np.argsort(-seed_score, axis=1, kind="stable")[:, :12]
        weights = np.zeros_like(seed_score)
        np.put_along_axis(weights, seeds, np.take_along_axis(seed_score, seeds, axis=1) ** 3, axis=1)
        links = graph.pruned if prune else graph.doc_links
        expansion = scale_rows(weights @ links)
        return initial + graph_weight * (.55 * match + .45 * expansion)

    def pick(self, signals, row, doc, mode):
        start, end = self.starts[doc], self.ends[doc]
        dense = signals["dense_raw"][row, start:end]
        sparse_score = signals["bm25_raw"][row, start:end]
        if mode == "vector":
            score = dense
        elif mode in ("bm25", "graph"):
            score = sparse_score
        else:
            score = .48 * dense + .52 * sparse_score / max(1, signals["bm25_doc"][row].max())
        return int(start + score.argmax())
