from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from .vectorstore import STOPWORDS, VectorStore, tokenize


class Intent(str, Enum):
    RAG_QUERY = "RAG_QUERY"
    DIRECT_LLM = "DIRECT_LLM"


@dataclass(frozen=True)
class IntentDecision:
    intent: Intent
    reason: str
    best_score: float = 0.0
    top_source_id: str | None = None


GENERAL_PATTERNS = [
    re.compile(r"^who\s+(is|was|are|were)\s+(the\s+)?(current|present|former|past|first|last|next)?\s*(prime minister|president|king|queen|ruler|leader|minister|mayor|governor|chief|head)"),
    re.compile(r"^what\s+(is|was)\s+(the\s+)?(capital|population|currency|language|flag|national|largest|smallest|deepest|highest|longest|oldest|newest)"),
    re.compile(r"^when\s+(did|was|were)\s+"),
    re.compile(r"^where\s+(is|was|are|were)\s+"),
    re.compile(r"^how\s+(old|tall|big|far|deep|wide)\s+(is|was|are|were)\s+"),
    re.compile(r"^which\s+(country|city|state|planet|river|mountain|ocean|continent|language|animal|bird|tree|flower)"),
    re.compile(r"^why\s+(did|is|was|are|were|do|does|can|could|would|should)\s+"),
    re.compile(r"^(tell me|give me|share|explain)\s+(a|an|the|some|any)\s+"),
    re.compile(r"^(can you|could you|will you)\s+(tell|explain|describe|help)"),
    re.compile(r"^(hi|hello|hey|how are you|how r u|what's up|good morning|good evening)\b"),
]

GENERAL_WORDS = {
    "prime minister", "president", "king", "queen", "ruler", "leader",
    "capital", "country", "nation", "population", "world", "earth",
    "history", "invented", "discovered", "founded", "born", "died",
    "weather", "climate", "season", "forecast",
    "meaning", "definition", "synonym", "antonym", "translate",
    "language", "speak", "word", "sentence", "paragraph",
    "math", "calculate", "solve", "equation", "formula", "algebra", "geometry",
    "recipe", "cook", "ingredient", "food", "dish", "cuisine",
    "movie", "actor", "actress", "singer", "song", "album", "band", "music",
    "book", "author", "novel", "poem", "poet", "writer",
    "sports", "team", "player", "game", "score", "match", "tournament",
    "news", "current", "today", "yesterday", "tomorrow", "date", "time now",
    "joke", "story", "quote", "fact", "trivia", "riddle",
    "finance minister", "chief minister", "governor", "mayor",
    "malaysia", "india", "america", "china", "japan", "france", "germany", "usa", "us", "uk", "russia", "brazil", "canada", "australia",
}


def _content_tokens(text: str) -> list[str]:
    return [
        token
        for token in tokenize(text)
        if token not in STOPWORDS and (len(token) > 2 or token.isdigit())
    ]


def _content_coverage(query: str, document_text: str) -> float:
    query_tokens = _content_tokens(query)
    if not query_tokens:
        return 0.0
    document_tokens = set(tokenize(document_text))
    matched = 0
    for token in query_tokens:
        if (
            token in document_tokens
            or f"{token}s" in document_tokens
            or (token.endswith("s") and token[:-1] in document_tokens)
        ):
            matched += 1
    return matched / len(query_tokens)


class IntentClassifier:
    """Rule-first router with a semantic-search fallback.

    Ported from the Java IntentClassificationService: obvious general
    questions go straight to the LLM, document-like questions are routed to
    retrieval only when the best TF-IDF cosine clears a conservative floor.
    """

    # The Java version used MiniLM cosine scores; this Python store uses
    # lexical TF-IDF cosine, whose scale is lower for short questions.
    rag_floor = 0.20

    def classify(self, query: str, vectorstore: VectorStore | None = None) -> IntentDecision:
        normalized = (query or "").strip().lower()
        if not normalized:
            return IntentDecision(Intent.DIRECT_LLM, "empty query")

        results = []
        coverage = 0.0
        if vectorstore is not None:
            try:
                results = vectorstore.search(normalized, top_k=5, threshold=0.0)
            except Exception:
                results = []
            if results:
                coverage = _content_coverage(normalized, results[0].text)
                # A strong document match wins over broad "why/which/what"
                # general-question patterns (e.g. "Why is FastAPI fast?"
                # after uploading the FastAPI README).
                if coverage >= 0.5 and results[0].score >= 0.05:
                    best = results[0]
                    return IntentDecision(
                        Intent.RAG_QUERY,
                        f"strong content coverage {coverage:.2f}, semantic score {best.score:.3f}",
                        best_score=best.score,
                        top_source_id=best.source_id,
                    )

        for pattern in GENERAL_PATTERNS:
            if pattern.search(normalized):
                if results:
                    best = results[0]
                    return IntentDecision(
                        Intent.DIRECT_LLM,
                        "matched general pattern",
                        best_score=best.score,
                        top_source_id=best.source_id,
                    )
                return IntentDecision(Intent.DIRECT_LLM, "matched general pattern")

        for word in sorted(GENERAL_WORDS, key=len, reverse=True):
            if re.search(r"\b" + re.escape(word) + r"\b", normalized):
                if results:
                    best = results[0]
                    return IntentDecision(
                        Intent.DIRECT_LLM,
                        f"matched general word: {word}",
                        best_score=best.score,
                        top_source_id=best.source_id,
                    )
                return IntentDecision(Intent.DIRECT_LLM, f"matched general word: {word}")

        if results:
            best = results[0]
            if best.score >= self.rag_floor:
                return IntentDecision(
                    Intent.RAG_QUERY,
                    f"semantic score {best.score:.3f}, content coverage {coverage:.2f}",
                    best_score=best.score,
                    top_source_id=best.source_id,
                )
            return IntentDecision(
                Intent.DIRECT_LLM,
                f"best semantic score {best.score:.3f} below floor",
                best_score=best.score,
                top_source_id=best.source_id,
            )

        return IntentDecision(Intent.DIRECT_LLM, "no relevant docs found")
