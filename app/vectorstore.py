from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from . import db

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "our", "please", "should",
    "tell", "that", "the", "this", "to", "was", "what", "when", "where", "who", "why",
    "will", "with", "you", "your",
}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_+#\.-]*")


@dataclass(frozen=True)
class ScoredChunk:
    id: int | None
    source_id: str
    chunk_index: int
    text: str
    score: float


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        token = raw.strip(".-_+#")
        if len(token) >= 2 or token.isdigit():
            tokens.append(token)
    return tokens


def _features(tokens: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for token in tokens:
        if token not in STOPWORDS:
            counts[f"w:{token}"] += 1.0
        if len(token) >= 4:
            # Character n-grams make short-question matching more forgiving
            # than exact word overlap alone, without a heavy embedding model.
            for size in (3, 4, 5):
                if len(token) >= size:
                    for i in range(len(token) - size + 1):
                        counts[f"c{size}:{token[i:i + size]}"] += 0.35
    return counts


def _idf(corpus: list[list[str]]) -> dict[str, float]:
    doc_freq: Counter[str] = Counter()
    for tokens in corpus:
        for feature in _features(tokens):
            doc_freq[feature] += 1.0

    total = max(1, len(corpus))
    return {
        feature: math.log((1 + total) / (1 + freq)) + 1.0
        for feature, freq in doc_freq.items()
    }


def _vector(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    counts = _features(tokens)
    vector: dict[str, float] = {}
    for feature, count in counts.items():
        weight = idf.get(feature, math.log(2) + 1.0)
        vector[feature] = (1.0 + math.log(count)) * weight

    norm = math.sqrt(sum(value * value for value in vector.values()))
    if norm == 0:
        return {}
    return {feature: value / norm for feature, value in vector.items()}


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(feature, 0.0) for feature, value in left.items())


class VectorStore:
    """Small SQLite-backed TF-IDF store.

    This intentionally avoids downloading a transformer model so the service
    deploys quickly on a free instance. Chunk texts are persisted in SQLite;
    query vectors are computed on demand for this demo-scale corpus.
    """

    def __init__(self, db_path: str, chunk_words: int = 60, overlap_words: int = 12):
        self.db_path = db_path
        self.chunk_words = max(1, chunk_words)
        self.overlap_words = max(0, min(overlap_words, self.chunk_words - 1))

    def chunk_text(self, content: str) -> list[str]:
        words = re.sub(r"\s+", " ", content or "").strip().split()
        if not words:
            return []

        chunks: list[str] = []
        step = max(1, self.chunk_words - self.overlap_words)
        start = 0
        while start < len(words) and len(chunks) < 10_000:
            chunk = " ".join(words[start:start + self.chunk_words]).strip()
            if len(chunk) >= 5:
                chunks.append(chunk)
            if start + self.chunk_words >= len(words):
                break
            start += step
        return chunks

    def ingest(self, content: str, source_id: str) -> int:
        chunks = self.chunk_text(content)
        return db.replace_document_chunks(self.db_path, source_id, chunks)

    def search(self, query: str, top_k: int = 5, threshold: float = 0.0) -> list[ScoredChunk]:
        query_text = (query or "").strip()
        if not query_text:
            return []

        rows = db.list_document_chunks(self.db_path)
        if not rows:
            return []

        corpus_tokens = [tokenize(row["text"]) for row in rows]
        idf = _idf(corpus_tokens)
        query_vector = _vector(tokenize(query_text), idf)
        if not query_vector:
            return []

        scored: list[ScoredChunk] = []
        for row, tokens in zip(rows, corpus_tokens):
            score = _cosine(query_vector, _vector(tokens, idf))
            if score > threshold:
                scored.append(
                    ScoredChunk(
                        id=row["id"],
                        source_id=row["sourceId"],
                        chunk_index=row["chunkIndex"],
                        text=row["text"],
                        score=float(score),
                    )
                )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[: max(1, top_k)]

    def relevant_context(self, query: str, top_k: int = 5) -> str:
        results = self.search(query, top_k=top_k, threshold=0.0)
        return "\n\n".join(result.text for result in results)

    def count(self) -> int:
        return db.count_document_chunks(self.db_path)

    def sources(self) -> list[dict[str, Any]]:
        return db.document_summaries(self.db_path)
