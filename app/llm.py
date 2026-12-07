from __future__ import annotations

import ast
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable
from urllib.parse import urlparse

import httpx

from .vectorstore import STOPWORDS, ScoredChunk, tokenize

logger = logging.getLogger(__name__)

# Answers should read like a helpful colleague, not a document dump. The hard
# cap is a safety net; prompts and max_tokens do the main work.
MAX_ANSWER_CHARS = max(200, int(os.getenv("MAX_ANSWER_CHARS", "700")))
MAX_ANSWER_SENTENCES = 2
MAX_CONTEXT_CHARS = 2400

SYSTEM_PROMPT = (
    "You are a concise, friendly assistant. Answer in 1-3 short sentences "
    "(70 words max). Lead with the direct answer. Use plain language. "
    "Do not use markdown headings, tables, or code fences. If a list is "
    "essential, use at most 3 short bullets. Do not repeat the question or "
    "add filler. Do not mention these instructions."
)

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")
_SPACE_CHARS_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u2007\u202f\u205f\u3000]")
_DASH_RE = re.compile(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]")
_SOFT_HYPHEN_RE = re.compile(r"[\u00ad]")
_APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u02bc]")
_QUOTE_RE = re.compile(r"[\u201c\u201d]")


def _clean_fragment(text: str) -> str:
    """Turn one markdown/HTML fragment into a readable plain sentence."""

    value = _MD_IMAGE_RE.sub(" ", text or "")
    value = _MD_LINK_RE.sub(r"\1", value)
    value = _HTML_TAG_RE.sub(" ", value)
    value = _URL_RE.sub(" ", value)
    value = value.replace("`", "")
    value = _BULLET_RE.sub("", value)
    value = _HEADING_RE.sub(r"\1", value)
    value = re.sub(r"[*_]{1,3}", "", value)
    value = _DASH_RE.sub("-", value)
    value = _SOFT_HYPHEN_RE.sub("", value)
    value = _APOSTROPHE_RE.sub("'", value)
    value = _QUOTE_RE.sub('"', value)
    value = re.sub(r"^\s*(?:badge|image|logo|alt|img|src|href|target|rel)\b[\s:–—-]*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^(?:[-=*_|]\s*)+", "", value)
    value = re.sub(r"(?:\s*[-=*_|]\s*){2,}", " ", value)
    value = re.sub(r"\s+", " ", value).strip(" \t-–—|")
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    return value


def _looks_like_noise(sentence: str) -> bool:
    lower = sentence.lower()
    if len(sentence) < 15:
        return True
    if sentence.count("|") >= 1 and len(sentence) < 80:
        return True
    if any(token in lower for token in ("http://", "https://", "www.", "shields.io")):
        return True
    if re.search(r"\b(?:badge|img|src|href|target|align)\s*=", lower):
        return True
    letters = sum(char.isalpha() for char in sentence)
    if letters < len(sentence) * 0.5:
        return True
    if sentence.endswith(":") and len(sentence) < 80:
        return True
    return False


def _candidate_sentences(text: str) -> list[str]:
    raw_parts = re.split(r"\n+|(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])", text or "")
    sentences: list[str] = []
    for raw in raw_parts:
        cleaned = _clean_fragment(raw)
        if cleaned and not _looks_like_noise(cleaned):
            sentences.append(cleaned)
    return sentences


def _query_phrases(query: str) -> list[str]:
    tokens = [token for token in tokenize(query) if token not in STOPWORDS and len(token) > 2]
    return [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]


def clean_answer(text: str, max_chars: int | None = None) -> str:
    """Normalize LLM/web output and cap it at a sentence boundary."""

    value = _SPACE_CHARS_RE.sub(" ", text or "")
    value = _ZERO_WIDTH_RE.sub("", value)
    value = _SOFT_HYPHEN_RE.sub("", value)
    value = _DASH_RE.sub("-", value)
    value = _APOSTROPHE_RE.sub("'", value)
    value = _QUOTE_RE.sub('"', value)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", r"**\1**", value, flags=re.MULTILINE)
    value = re.sub(r"^\s*```[a-zA-Z0-9_+-]*\s*$", "", value, flags=re.MULTILINE)
    value = re.sub(r"\n{3,}", "\n\n", value).strip()

    limit = MAX_ANSWER_CHARS if max_chars is None else max_chars
    if len(value) > limit:
        window = value[:limit]
        cut = max(window.rfind(". "), window.rfind("! "), window.rfind("? "), window.rfind("\n"))
        if cut >= int(limit * 0.55):
            value = window[: cut + 1].rstrip()
        else:
            value = window.rstrip() + "…"
    return value


@dataclass
class LlmResponse:
    text: str
    provider_used: str
    fallback_triggered: bool = False
    model: str | None = None


@dataclass
class CircuitBreaker:
    threshold: int = 3
    cooldown_seconds: float = 30.0
    failures: int = 0
    open_until: float = 0.0

    def allow(self, now: float | None = None) -> bool:
        return (time.time() if now is None else now) >= self.open_until

    def record_success(self) -> None:
        self.failures = 0
        self.open_until = 0.0

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.open_until = time.time() + self.cooldown_seconds
            self.failures = 0


def _chunk_text(chunk: Any) -> str:
    if isinstance(chunk, ScoredChunk):
        return chunk.text
    if isinstance(chunk, dict):
        return str(chunk.get("text") or "")
    return str(getattr(chunk, "text", chunk) or "")


def _chunk_score(chunk: Any) -> float:
    if isinstance(chunk, ScoredChunk):
        return float(chunk.score)
    if isinstance(chunk, dict):
        try:
            return float(chunk.get("score") or 0.0)
        except Exception:
            return 0.0
    try:
        return float(getattr(chunk, "score", 0.0) or 0.0)
    except Exception:
        return 0.0


def extractive_answer(query: str, chunks: Iterable[Any], max_sentences: int = MAX_ANSWER_SENTENCES) -> str:
    """Build a short grounded answer from retrieved chunks without an LLM key."""

    chunk_list = list(chunks)
    if not chunk_list:
        return "I don't know based on the provided documents."

    query_tokens = {token for token in tokenize(query) if token not in STOPWORDS and len(token) > 2}
    query_phrases = _query_phrases(query)
    wants_number = bool(re.search(r"\b(how many|how much|how long|when|what time)\b", query, re.I))
    asks_definition = bool(re.match(r"^(what|who)\s+(is|are|was|were)\b", query.strip(), re.I))

    # Refuse a specific sub-policy that the retrieved documents never mention
    # (e.g. "refund policy for gift cards" when only the normal policy exists).
    if re.search(r"\b(?:policy|information|details|rules|coverage)\s+(?:for|about|on)\b", query, re.I):
        document_tokens = set(tokenize(" ".join(_chunk_text(item) for item in chunk_list)))
        generic = {"rule", "rules", "information", "detail", "details", "coverage", "policy", "policies"}
        missing = [token for token in query_tokens if token not in document_tokens and token not in generic]
        if missing:
            return "I don't have that information in my knowledge base."

    candidates: list[tuple[float, int, int, str, int]] = []

    for chunk_index, chunk in enumerate(chunk_list):
        base_score = _chunk_score(chunk)
        for sentence_index, sentence in enumerate(_candidate_sentences(_chunk_text(chunk))):
            sentence_tokens = set(tokenize(sentence))
            overlap = len(query_tokens & sentence_tokens)
            score = base_score + (overlap * 0.35)
            lower = sentence.lower()
            if overlap:
                score += 0.5
            if any(phrase in lower for phrase in query_phrases):
                score += 0.4
            if wants_number and re.search(r"\d", sentence):
                score += 0.3
            if asks_definition and re.search(r"\b(?:is|are|was|were)\s+(?:a|an|the)\b", lower):
                score += 0.7
            candidates.append((score, chunk_index, sentence_index, sentence, overlap))

    if not candidates:
        fallback = _clean_fragment(_chunk_text(chunk_list[0]))
        return fallback[:400].strip() or "I don't know based on the provided documents."

    candidates.sort(key=lambda item: (item[0], -item[1], -item[2]), reverse=True)
    best = candidates[0]
    chosen = [best]

    best_is_definition = bool(
        asks_definition and re.search(r"\b(?:is|are|was|were)\s+(?:a|an|the)\b", best[3], re.I)
    )
    if max_sentences > 1 and not (best_is_definition and len(best[3]) >= 90):
        for candidate in candidates[1:]:
            # Add one neighbouring sentence from the same chunk only when it
            # adds a keyword match and keeps the answer compact.
            if candidate[1] != best[1] or abs(candidate[2] - best[2]) != 1:
                continue
            if candidate[4] == 0:
                continue
            if len(f"{best[3]} {candidate[3]}") > 400:
                continue
            chosen.append(candidate)
            break

    chosen.sort(key=lambda item: item[2])
    answer = " ".join(item[3] for item in chosen).strip()
    return clean_answer(answer, max_chars=420) or "I don't know based on the provided documents."


def _safe_arithmetic(query: str) -> str | None:
    expression_match = re.search(r"(-?\d+(?:\.\d+)?\s*(?:[+\-*/x×]\s*-?\d+(?:\.\d+)?)+)", query)
    if not expression_match:
        return None
    expression = expression_match.group(1).replace("x", "*").replace("×", "*")
    try:
        tree = ast.parse(expression, mode="eval")

        def evaluate(node: ast.AST) -> float:
            if isinstance(node, ast.Expression):
                return evaluate(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -evaluate(node.operand)
            if isinstance(node, ast.BinOp):
                left = evaluate(node.left)
                right = evaluate(node.right)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    if right == 0:
                        raise ValueError("division by zero")
                    return left / right
            raise ValueError("unsupported expression")

        result = evaluate(tree)
    except Exception:
        return None

    formatted = str(int(result)) if float(result).is_integer() else str(round(result, 6))
    return f"{expression} = {formatted}"


def local_direct_answer(query: str) -> str:
    text = (query or "").strip()
    lower = text.lower()
    if re.match(r"^(hi|hello|hey)\b", lower):
        return "Hello! Ask me about an ingested document, or configure a live LLM provider for general chat."
    arithmetic = _safe_arithmetic(text)
    if arithmetic:
        return arithmetic
    return (
        "No live LLM provider is configured and no matching document or web result was found. "
        "Add GROQ_API_KEY or GEMINI_API_KEY to enable AI answers, or ingest a document to ask "
        "grounded questions."
    )


@dataclass
class OpenAICompatibleProvider:
    name: str
    base_url: str
    api_key: str | None
    model: str
    timeout: float = 30.0
    transport: httpx.AsyncBaseTransport | None = None
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)

    async def generate(self, prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": max(64, int(os.getenv("LLM_MAX_TOKENS", "512"))),
        }
        url = self.base_url.rstrip("/") + "/chat/completions"
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            response = await client.post(url, json=payload, headers=headers)
            if response.status_code >= 400:
                raise RuntimeError(f"{self.name} HTTP {response.status_code}: {response.text[:300]}")
            return extract_openai_text(response.json())


def extract_cohere_text(payload: Any) -> str:
    if isinstance(payload, dict):
        message = payload.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
            if isinstance(content, list):
                parts: list[str] = []
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        parts.append(part["text"])
                    elif isinstance(part, str):
                        parts.append(part)
                text = "".join(parts).strip()
                if text:
                    return text
        for key in ("text", "output", "response"):
            if isinstance(payload.get(key), str) and payload[key].strip():
                return payload[key].strip()
        try:
            return extract_openai_text(payload)
        except Exception:
            pass
    raise ValueError("Cohere response did not contain text")


@dataclass
class CohereProvider:
    api_key: str
    model: str = "command-a-08-2025"
    base_url: str = "https://api.cohere.com/v2"
    timeout: float = 30.0
    transport: httpx.AsyncBaseTransport | None = None
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)

    @property
    def name(self) -> str:
        return "cohere"

    async def generate(self, prompt: str) -> str:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": max(64, int(os.getenv("LLM_MAX_TOKENS", "512"))),
        }
        url = self.base_url.rstrip("/") + "/chat"
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            response = await client.post(url, json=payload, headers=headers)
            if response.status_code >= 400:
                raise RuntimeError(f"cohere HTTP {response.status_code}: {response.text[:300]}")
            return extract_cohere_text(response.json())


def extract_openai_text(payload: Any) -> str:
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not choices:
        raise ValueError("Provider response did not contain choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        text = "".join(parts).strip()
        if text:
            return text
    raise ValueError("Provider response did not contain message text")


def parse_opencode_model_ref(value: str | None) -> dict[str, str] | None:
    raw = (value or "").strip()
    if not raw:
        return None
    if ":" in raw and "/" not in raw.split(":", 1)[0]:
        provider_id, model_id = raw.split(":", 1)
        return {"providerID": provider_id.strip(), "id": model_id.strip()}
    if "/" in raw:
        provider_id, model_id = raw.split("/", 1)
        return {"providerID": provider_id.strip(), "id": model_id.strip()}
    return None


def extract_opencode_text(payload: Any) -> str:
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, dict) and isinstance(data.get("text"), str) and data["text"].strip():
            return data["text"].strip()
        for key in ("text", "output", "response"):
            if isinstance(payload.get(key), str) and payload[key].strip():
                return payload[key].strip()
        try:
            return extract_openai_text(payload)
        except Exception:
            pass
    raise ValueError("OpenCode response did not contain text")


@dataclass
class OpenCodeProvider:
    base_url: str
    token: str | None = None
    model_ref: dict[str, str] | None = None
    timeout: float = 30.0
    transport: httpx.AsyncBaseTransport | None = None
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)

    @property
    def name(self) -> str:
        return "opencode"

    @property
    def model(self) -> str | None:
        if not self.model_ref:
            return None
        return f"{self.model_ref.get('providerID')}/{self.model_ref.get('id')}"

    async def generate(self, prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        body: dict[str, Any] = {"prompt": prompt}
        if self.model_ref:
            body["model"] = self.model_ref

        url = self.base_url.rstrip("/") + "/api/experimental/generate/text"
        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            response = await client.post(url, json=body, headers=headers)
            if response.status_code >= 400:
                raise RuntimeError(f"opencode HTTP {response.status_code}: {response.text[:300]}")
            return extract_opencode_text(response.json())


def build_providers(
    timeout: float = 30.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[Any]:
    providers: dict[str, Any] = {}

    generic_base = os.getenv("LLM_BASE_URL")
    generic_model = os.getenv("LLM_MODEL")
    if generic_base and generic_model:
        providers["generic"] = OpenAICompatibleProvider(
            name="generic",
            base_url=generic_base,
            api_key=os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY"),
            model=generic_model,
            timeout=timeout,
            transport=transport,
        )

    if os.getenv("GROQ_API_KEY"):
        providers["groq"] = OpenAICompatibleProvider(
            name="groq",
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            api_key=os.getenv("GROQ_API_KEY"),
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            timeout=timeout,
            transport=transport,
        )

    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gemini_key:
        providers["gemini"] = OpenAICompatibleProvider(
            name="gemini",
            base_url=os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"),
            api_key=gemini_key,
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            timeout=timeout,
            transport=transport,
        )

    if os.getenv("OPENROUTER_API_KEY"):
        providers["openrouter"] = OpenAICompatibleProvider(
            name="openrouter",
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=os.getenv("OPENROUTER_API_KEY"),
            model=os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free"),
            timeout=timeout,
            transport=transport,
        )

    if os.getenv("SAMBANOVA_API_KEY"):
        providers["sambanova"] = OpenAICompatibleProvider(
            name="sambanova",
            base_url=os.getenv("SAMBANOVA_BASE_URL", "https://api.sambanova.ai/v1"),
            api_key=os.getenv("SAMBANOVA_API_KEY"),
            model=os.getenv("SAMBANOVA_MODEL", "Meta-Llama-3.1-8B-Instruct"),
            timeout=timeout,
            transport=transport,
        )

    if os.getenv("COHERE_API_KEY"):
        providers["cohere"] = CohereProvider(
            api_key=os.getenv("COHERE_API_KEY") or "",
            model=os.getenv("COHERE_MODEL", "command-a-08-2025"),
            base_url=os.getenv("COHERE_BASE_URL", "https://api.cohere.com/v2"),
            timeout=timeout,
            transport=transport,
        )

    if os.getenv("MISTRAL_API_KEY"):
        providers["mistral"] = OpenAICompatibleProvider(
            name="mistral",
            base_url=os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1"),
            api_key=os.getenv("MISTRAL_API_KEY"),
            model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
            timeout=timeout,
            transport=transport,
        )

    if os.getenv("OPENAI_API_KEY"):
        providers["openai"] = OpenAICompatibleProvider(
            name="openai",
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.getenv("OPENAI_API_KEY"),
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            timeout=timeout,
            transport=transport,
        )

    opencode_base = os.getenv("OPENCODE_BASE_URL")
    if opencode_base:
        model_ref = parse_opencode_model_ref(os.getenv("OPENCODE_MODEL_REF") or os.getenv("OPENCODE_MODEL"))
        provider_id = os.getenv("OPENCODE_PROVIDER_ID")
        model_id = os.getenv("OPENCODE_MODEL_ID")
        if provider_id and model_id:
            model_ref = {"providerID": provider_id, "id": model_id}
        providers["opencode"] = OpenCodeProvider(
            base_url=opencode_base,
            token=os.getenv("OPENCODE_TOKEN") or os.getenv("OPENCODE_API_KEY"),
            model_ref=model_ref,
            timeout=timeout,
            transport=transport,
        )

    priority_raw = os.getenv(
        "LLM_PROVIDER_PRIORITY",
        "generic,groq,gemini,openrouter,sambanova,cohere,mistral,openai,opencode",
    )
    ordered: list[Any] = []
    seen: set[str] = set()
    for raw_name in priority_raw.split(","):
        name = raw_name.strip().lower()
        if name in providers and name not in seen:
            ordered.append(providers[name])
            seen.add(name)
    for name, provider in providers.items():
        if name not in seen:
            ordered.append(provider)
    return ordered


@dataclass
class WebKnowledgeProvider:
    """No-key factual fallback using DuckDuckGo Instant Answers + Wikipedia.

    Used only for general (non-RAG) questions when no live LLM provider is
    configured. RAG questions with document context never fall through to the
    web, so grounded answers stay grounded.
    """

    timeout: float = 8.0
    transport: httpx.AsyncBaseTransport | None = None

    def _headers(self) -> dict[str, str]:
        # Wikimedia requires a descriptive User-Agent with a contact/URL;
        # a generic UA is rejected with HTTP 403 (robot policy).
        return {
            "User-Agent": (
                "AI-Powered-RAG-Microservices-Platform/2.0 "
                "(https://github.com/Tamilselvan-19/AI-Powered-RAG-Microservices-Platform; educational demo)"
            )
        }

    @staticmethod
    def _pick_sentences(text: str, query: str, title: str = "", limit: int = 520) -> str:
        cleaned = WebKnowledgeProvider._clean(text, 6000)
        cleaned = re.sub(r"\([^)]{60,}\)", " ", cleaned)
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", cleaned)
            if len(sentence.strip()) >= 20
        ]
        if not sentences:
            return ""

        query_tokens = {t for t in tokenize(query) if t not in STOPWORDS and len(t) > 2}
        title_tokens = {t for t in tokenize(title) if t not in STOPWORDS and len(t) > 2}
        prefer_current = bool(
            re.match(r"^who\b", query.strip(), re.I)
            or re.search(r"\b(current|incumbent|prime minister|president|ceo|leader)\b", query, re.I)
        )
        scored: list[tuple[float, int, str]] = []
        for index, sentence in enumerate(sentences):
            sentence_tokens = set(tokenize(sentence))
            score = float(len(query_tokens & sentence_tokens))
            if title_tokens:
                score += 0.7 * len(title_tokens & sentence_tokens)
            lower = sentence.lower()
            if prefer_current and any(
                word in lower for word in ("current", "incumbent", "since", "as of", "has been")
            ):
                score += 2.0
            if prefer_current and any(word in lower for word in ("former", "was the", "had been")):
                score -= 1.0
            if index == 0:
                score += 0.6
            scored.append((score, index, sentence))

        scored.sort(reverse=True)
        best_index = scored[0][1]
        chosen = {best_index}
        # Keep the lead definition alongside a later direct fact, but never
        # pull in a window of neighbouring sentences.
        if best_index != 0 and len(sentences[0]) <= 220:
            chosen.add(0)
        elif best_index == 0 and len(sentences[0]) < 90:
            for score, index, _sentence in scored[1:]:
                if index == best_index or score < 0.8:
                    continue
                combined = " ".join(sentences[i] for i in sorted(chosen | {index}))
                if len(combined) <= 420:
                    chosen.add(index)
                    break
        elif best_index != 0:
            for score, index, _sentence in scored[1:]:
                if index == best_index or score < 0.8:
                    continue
                combined = " ".join(sentences[i] for i in sorted(chosen | {index}))
                if len(combined) <= 420:
                    chosen.add(index)
                    break

        picked = " ".join(sentences[i] for i in sorted(chosen))
        if len(picked) > limit:
            picked = picked[:limit]
            cut = max(picked.rfind(". "), picked.rfind("! "), picked.rfind("? "))
            picked = picked[: cut + 1] if cut > 100 else picked.rsplit(" ", 1)[0] + "."
        return picked.strip()

    @staticmethod
    def _clean(text: str, limit: int) -> str:
        cleaned = _SPACE_CHARS_RE.sub(" ", text or "")
        cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = re.sub(r"\[\d+\]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned[:limit].strip()

    async def _duckduckgo(self, query: str) -> str | None:
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, transport=self.transport, headers=self._headers()
            ) as client:
                response = await client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
                )
                if response.status_code >= 400:
                    return None
                payload = response.json()
        except Exception:
            return None

        if not isinstance(payload, dict):
            return None
        for key in ("AbstractText", "Answer", "Definition"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                cleaned = self._clean(value, 1200)
                if len(cleaned) >= 20:
                    source = payload.get("AbstractSource") or "DuckDuckGo"
                    return f"{cleaned} (Source: {source})"
        return None

    @staticmethod
    def _current_holder(text: str, query: str) -> str | None:
        """Extract a short "Name is the current office" fact when possible."""

        cleaned = re.sub(r"\([^)]*\)", " ", text or "")
        cleaned = re.sub(r"\s+", " ", cleaned)
        name = r"([A-Z][A-Za-z'’.-]+(?:\s+[A-Z][A-Za-z'’.-]+){1,3})"
        patterns = [
            (rf"{name},?\s+who\s+is\s+the\s+(?:current|incumbent)\s+([^.;]+)", "name_first"),
            (rf"(?:current|incumbent)\s+([^.;]{{2,80}}?)\s+(?:is|was)\s+{name}", "office_first"),
            (rf"{name}\s+(?:is|has been|serves as)\s+the\s+(?:current|incumbent)\s+([^.;]+)", "name_first"),
        ]
        for pattern, kind in patterns:
            match = re.search(pattern, cleaned)
            if not match:
                continue
            if kind == "name_first":
                holder, office = match.group(1), match.group(2)
            else:
                office, holder = match.group(1), match.group(2)
            holder = holder.strip()
            office = office.strip(" ,;:-")
            if holder.lower() in {"the", "he", "she", "they"} or len(office) < 3:
                continue
            return f"{holder} is the {office}."
        return None

    async def _wikipedia(self, query: str) -> str | None:
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, transport=self.transport, headers=self._headers()
            ) as client:
                response = await client.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "format": "json",
                        "formatversion": "2",
                        "generator": "search",
                        "gsrsearch": query,
                        "gsrlimit": "5",
                        "prop": "extracts",
                        "explaintext": "1",
                        "exintro": "1",
                        "redirects": "1",
                    },
                )
                if response.status_code >= 400:
                    return None
                payload = response.json()
        except Exception:
            return None

        try:
            pages = payload["query"]["pages"]
        except Exception:
            return None
        if not pages:
            return None

        query_tokens = {t for t in tokenize(query) if t not in STOPWORDS and len(t) > 2}
        ordered_query_tokens = [t for t in tokenize(query) if t not in STOPWORDS and len(t) > 2]
        first_query_token = ordered_query_tokens[0] if ordered_query_tokens else ""
        bad_title_words = (
            "list of", "spouse", "deputy", "office", "history", "timeline",
            "category", "candidates", "senate", "pro tempore", "by age",
        )

        def page_score(candidate: dict) -> float:
            title = str(candidate.get("title") or "")
            title_tokens = set(tokenize(title))
            overlap = len(query_tokens & title_tokens)
            extra = len(title_tokens - query_tokens)
            score = (overlap * 2.0) - (extra * 0.4)
            if first_query_token and title.lower().startswith(first_query_token):
                score += 1.0
            lower_title = title.lower()
            for word in bad_title_words:
                if word in lower_title:
                    score -= 2.5 if word == "office" else 1.5
            extract_lower = str(candidate.get("extract") or "").lower()
            if "current" in extract_lower or "incumbent" in extract_lower:
                score += 0.5
            if not str(candidate.get("extract") or "").strip():
                score -= 10.0
            return score

        page = max(pages, key=page_score)
        extract = page.get("extract") if isinstance(page, dict) else None
        if not isinstance(extract, str):
            return None
        cleaned_full = self._clean(extract, 6000)
        title = page.get("title") if isinstance(page.get("title"), str) else "Wikipedia"

        if query.lower().startswith("who"):
            holder = self._current_holder(cleaned_full, query)
            if holder:
                return f"{holder} (Source: Wikipedia — {title})"

        cleaned = self._pick_sentences(cleaned_full, query, title=title)
        if len(cleaned) < 40:
            return None
        return f"{cleaned} (Source: Wikipedia — {title})"

    async def answer(self, query: str) -> tuple[str, str] | None:
        text = (query or "").strip()
        if len(text) < 3:
            return None
        if re.match(r"^(hi|hello|hey)\b", text.lower()):
            return None
        if _safe_arithmetic(text):
            return None
        lower = text.lower()
        encyclopedic = lower.startswith(("who", "what", "when", "where", "which", "how many", "how old"))
        if encyclopedic:
            wiki_result = await self._wikipedia(text)
            if wiki_result:
                return "wikipedia", wiki_result
            duck_result = await self._duckduckgo(text)
            if duck_result:
                return "duckduckgo", duck_result
            return None
        duck_result = await self._duckduckgo(text)
        if duck_result:
            return "duckduckgo", duck_result
        wiki_result = await self._wikipedia(text)
        if wiki_result:
            return "wikipedia", wiki_result
        return None


class LlmRouter:
    """Provider router with retry, a small circuit breaker, and local fallback."""

    def __init__(
        self,
        providers: list[Any] | None = None,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        web_fallback: bool = True,
        web_provider: WebKnowledgeProvider | None = None,
    ):
        self.providers = providers if providers is not None else build_providers(timeout=timeout, transport=transport)
        self.transport = transport
        self.timeout = timeout
        if web_provider is not None:
            self.web_provider: WebKnowledgeProvider | None = web_provider
        elif web_fallback:
            self.web_provider = WebKnowledgeProvider(timeout=min(float(timeout), 10.0), transport=transport)
        else:
            self.web_provider = None

    @classmethod
    def from_env(
        cls,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        web_fallback: bool = True,
    ) -> "LlmRouter":
        return cls(
            providers=build_providers(timeout=timeout, transport=transport),
            timeout=timeout,
            transport=transport,
            web_fallback=web_fallback,
        )

    def status(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for provider in self.providers:
            base_url = getattr(provider, "base_url", "")
            parsed = urlparse(base_url) if base_url else None
            result.append(
                {
                    "name": getattr(provider, "name", provider.__class__.__name__),
                    "model": getattr(provider, "model", None),
                    "host": parsed.netloc if parsed else None,
                    "configured": True,
                }
            )
        return result

    async def generate(
        self,
        prompt: str,
        *,
        query: str = "",
        chunks: Iterable[Any] = (),
    ) -> LlmResponse:
        chunk_list = list(chunks)
        effective_query = query or prompt

        for provider in self.providers:
            breaker: CircuitBreaker = getattr(provider, "breaker")
            if not breaker.allow():
                continue

            last_error: Exception | None = None
            for _attempt in range(2):
                try:
                    text = await provider.generate(prompt)
                    if text and text.strip():
                        breaker.record_success()
                        return LlmResponse(
                            text=clean_answer(text),
                            provider_used=getattr(provider, "name", provider.__class__.__name__),
                            fallback_triggered=False,
                            model=getattr(provider, "model", None),
                        )
                    raise ValueError("Provider returned empty text")
                except Exception as exc:  # Provider errors must never break the demo API.
                    last_error = exc
            breaker.record_failure()
            if last_error is not None:
                logger.warning(
                    "LLM provider %s failed after retries: %s",
                    getattr(provider, "name", provider.__class__.__name__),
                    last_error,
                )

        if chunk_list:
            return LlmResponse(
                text=extractive_answer(effective_query, chunk_list),
                provider_used="local-extractive",
                fallback_triggered=True,
            )
        if self.web_provider is not None:
            try:
                web_result = await self.web_provider.answer(effective_query)
            except Exception:
                web_result = None
            if web_result:
                provider_name, web_text = web_result
                return LlmResponse(
                    text=clean_answer(web_text, max_chars=560),
                    provider_used=provider_name,
                    fallback_triggered=True,
                )
        return LlmResponse(
            text=local_direct_answer(effective_query),
            provider_used="local-fallback",
            fallback_triggered=True,
        )
