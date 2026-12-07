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


def extractive_answer(query: str, chunks: Iterable[Any], max_sentences: int = 3) -> str:
    """Build a grounded answer from retrieved chunks without an LLM key."""

    query_tokens = {token for token in tokenize(query) if len(token) > 2}
    candidates: list[tuple[float, int, str]] = []
    order = 0

    for chunk in chunks:
        base_score = _chunk_score(chunk)
        text = _chunk_text(chunk)
        sentences = [part.strip() for part in re.findall(r"[^.!?]+(?:[.!?]+|$)", text) if part.strip()]
        for sentence in sentences:
            sentence_tokens = set(tokenize(sentence))
            overlap = len(query_tokens & sentence_tokens)
            score = base_score + (overlap * 0.05)
            if overlap:
                candidates.append((score, order, sentence))
            order += 1

    if candidates:
        chosen = [text for _, _, text in sorted(candidates, key=lambda item: item[0], reverse=True)[:max_sentences]]
        return " ".join(chosen).strip()

    texts = [_chunk_text(chunk).strip() for chunk in chunks if _chunk_text(chunk).strip()]
    if texts:
        return texts[0][:1200]
    return "I don't know based on the provided documents."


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
        "No live LLM provider is configured yet, and no matching document or web result was found. "
        "Set GROQ_API_KEY (free tier), GEMINI_API_KEY, OPENROUTER_API_KEY, SAMBANOVA_API_KEY, "
        "COHERE_API_KEY, OPENAI_API_KEY, or OPENCODE_BASE_URL in the deployment environment to enable "
        "generative answers. You can still ingest documents and use grounded retrieval answers."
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
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Follow the user's instructions exactly.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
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
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Follow the user's instructions exactly.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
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
    def _pick_sentences(text: str, query: str, limit: int = 1200) -> str:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if s.strip()]
        if not sentences:
            return ""
        query_tokens = {t for t in tokenize(query) if t not in STOPWORDS and len(t) > 2}
        scored: list[tuple[float, int, str]] = []
        for index, sentence in enumerate(sentences):
            sentence_tokens = set(tokenize(sentence))
            score = float(len(query_tokens & sentence_tokens))
            lower = sentence.lower()
            if "current" in lower or "incumbent" in lower or "sworn in" in lower:
                score += 3.0
            scored.append((score, index, sentence))
        ranked = sorted(scored, reverse=True)
        chosen_indexes = {0}
        for _score, index, _sentence in ranked[:2]:
            chosen_indexes.add(index)
        if ranked:
            top_index = ranked[0][1]
            for offset in (-2, -1, 1, 2):
                neighbor = top_index + offset
                if 0 <= neighbor < len(sentences):
                    chosen_indexes.add(neighbor)
        picked = " ".join(sentences[i] for i in sorted(chosen_indexes))
        return picked[:1600].strip() if len(picked) >= 80 else text[:limit].strip()

    @staticmethod
    def _clean(text: str, limit: int) -> str:
        cleaned = re.sub(r"<[^>]+>", " ", text or "")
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
                        "gsrlimit": "1",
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
        page = pages[0]
        extract = page.get("extract") if isinstance(page, dict) else None
        if not isinstance(extract, str):
            return None
        cleaned_full = self._clean(extract, 6000)
        cleaned = self._pick_sentences(cleaned_full, query)
        if len(cleaned) < 80:
            return None
        title = page.get("title") if isinstance(page.get("title"), str) else "Wikipedia"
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
                            text=text.strip(),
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
                    text=web_text,
                    provider_used=provider_name,
                    fallback_triggered=True,
                )
        return LlmResponse(
            text=local_direct_answer(effective_query),
            provider_used="local-fallback",
            fallback_triggered=True,
        )
