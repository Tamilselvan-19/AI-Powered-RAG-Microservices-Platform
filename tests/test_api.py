import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from app import db
from app.config import Settings
from app.llm import (
    CohereProvider,
    LlmRouter,
    OpenAICompatibleProvider,
    OpenCodeProvider,
    build_providers,
    parse_opencode_model_ref,
)
from app.main import create_app
from app.vectorstore import ScoredChunk, VectorStore


@pytest.fixture()
def client(tmp_path):
    settings = Settings(
        database_path=str(tmp_path / "test.db"),
        jwt_secret="test-secret-at-least-32-characters",
        seed_demo_data=False,
        web_fallback=False,
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_ping(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["runtime"] == "python-fastapi"

    ping = client.get("/api/ping")
    assert ping.status_code == 200
    assert ping.text == "pong"


def test_auth_flow(client):
    registered = client.post(
        "/api/auth/register",
        json={"username": "alice", "password": "Passw0rd123"},
    )
    assert registered.status_code == 200
    token = registered.json()["token"]
    assert registered.json()["accessToken"] == token

    duplicate = client.post(
        "/api/auth/register",
        json={"username": "alice", "password": "Passw0rd123"},
    )
    assert duplicate.status_code == 409

    me = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["username"] == "alice"

    bad_login = client.post(
        "/api/auth/login",
        json={"username": "alice", "password": "wrong-password"},
    )
    assert bad_login.status_code == 401

    good_login = client.post(
        "/api/auth/login",
        json={"username": "alice", "password": "Passw0rd123"},
    )
    assert good_login.status_code == 200


def test_ingest_query_and_history(client):
    ingest = client.post(
        "/api/ingest",
        json={
            "sourceId": "refund-policy.txt",
            "content": "Our refund policy allows returns within 14 days of purchase. Refunds are issued within 5 business days after approval.",
        },
    )
    assert ingest.status_code == 200
    assert ingest.json()["chunksCreated"] >= 1

    retrieval = client.get("/api/query/test-retrieval", params={"query": "refund policy days"})
    assert retrieval.status_code == 200
    assert "14 days" in retrieval.text

    assert client.get("/api/test/classify", params={"query": "What is our refund policy?"}).json() == "RAG_QUERY"
    assert client.get("/api/test/classify", params={"query": "What is the capital of France?"}).json() == "DIRECT_LLM"

    queried = client.post(
        "/api/query",
        json={"query": "What is our refund policy?", "conversationId": "conv-test"},
    )
    assert queried.status_code == 200
    body = queried.json()
    assert body["intentUsed"] == "RAG_QUERY"
    assert body["providerUsed"] == "local-extractive"
    assert body["fallbackTriggered"] is True
    assert "14 days" in body["answer"]
    assert body["sources"]

    history = client.get("/api/query/history/conv-test")
    assert history.status_code == 200
    assert len(history.json()) == 1
    assert history.json()[0]["queryText"] == "What is our refund policy?"


def test_chat_endpoint_uses_retrieval(client):
    client.post(
        "/api/ingest",
        json={
            "sourceId": "support.txt",
            "content": "Customer support is available Monday to Friday from 9:00 AM to 6:00 PM. Priority support responds within 4 business hours.",
        },
    )

    response = client.post("/api/chat", json={"message": "When is customer support available?"})
    assert response.status_code == 200
    body = response.json()
    assert body["intentUsed"] == "RAG_QUERY"
    assert "Monday" in body["response"]


def test_vectorstore_chunking_and_search(tmp_path):
    db_path = str(tmp_path / "vector.db")
    db.init_db(db_path)
    store = VectorStore(db_path, chunk_words=8, overlap_words=2)
    chunks = store.ingest("alpha beta gamma delta epsilon zeta eta theta iota kappa", "sample.txt")
    assert chunks > 1

    results = store.search("alpha beta", top_k=2)
    assert results
    assert results[0].source_id == "sample.txt"


def test_opencode_model_ref_parsing():
    assert parse_opencode_model_ref("openai/gpt-5") == {"providerID": "openai", "id": "gpt-5"}
    assert parse_opencode_model_ref("anthropic:claude-sonnet") == {
        "providerID": "anthropic",
        "id": "claude-sonnet",
    }
    assert parse_opencode_model_ref("") is None


def test_opencode_provider_calls_generate_text_endpoint():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = request.read().decode()
        return httpx.Response(200, json={"data": {"text": "opencode answer"}})

    provider = OpenCodeProvider(
        base_url="http://opencode.test",
        model_ref={"providerID": "openai", "id": "gpt-5"},
        transport=httpx.MockTransport(handler),
    )

    result = asyncio.run(provider.generate("hello from rag"))
    assert result == "opencode answer"
    assert seen["url"].endswith("/api/experimental/generate/text")
    assert "hello from rag" in seen["body"]


def test_provider_failure_falls_back_to_extractive_answer():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "down"})

    provider = OpenAICompatibleProvider(
        name="groq",
        base_url="https://provider.test/v1",
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )
    router = LlmRouter(providers=[provider])
    chunks = [
        ScoredChunk(
            id=1,
            source_id="refund.txt",
            chunk_index=0,
            text="Refunds are issued within 14 days of purchase.",
            score=0.9,
        )
    ]

    response = asyncio.run(router.generate("What is the refund window?", query="refund window", chunks=chunks))
    assert response.provider_used == "local-extractive"
    assert response.fallback_triggered is True
    assert "14 days" in response.text


def test_build_providers_includes_gemini_sambanova_and_cohere(monkeypatch):
    for name in [
        "LLM_BASE_URL",
        "LLM_MODEL",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "MISTRAL_API_KEY",
        "OPENCODE_BASE_URL",
        "LLM_PROVIDER_PRIORITY",
    ]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("SAMBANOVA_API_KEY", "test-sambanova-key")
    monkeypatch.setenv("COHERE_API_KEY", "test-cohere-key")

    providers = build_providers()
    names = [provider.name for provider in providers]
    assert "gemini" in names
    assert "sambanova" in names
    assert "cohere" in names


def test_cohere_provider_parses_v2_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(
            200,
            json={"message": {"content": [{"type": "text", "text": "cohere answer"}]}},
        )

    provider = CohereProvider(api_key="test-key", transport=httpx.MockTransport(handler))
    result = asyncio.run(provider.generate("hello from rag"))
    assert result == "cohere answer"
    assert seen["url"].endswith("/v2/chat")


def test_web_fallback_via_duckduckgo_when_no_provider():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "api.duckduckgo.com" in str(request.url)
        return httpx.Response(
            200,
            json={
                "AbstractText": "Narendra Modi is the prime minister of India since 2014.",
                "AbstractSource": "Wikipedia",
            },
        )

    router = LlmRouter(providers=[], transport=httpx.MockTransport(handler))
    response = asyncio.run(
        router.generate("who is the prime minister of india", query="who is the prime minister of india")
    )
    assert response.provider_used == "duckduckgo"
    assert response.fallback_triggered is True
    assert "Narendra Modi" in response.text


def test_web_fallback_via_wikipedia_when_duckduckgo_empty():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.duckduckgo.com" in url:
            return httpx.Response(200, json={})
        assert "en.wikipedia.org" in url
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": [
                        {
                            "title": "Prime Minister of India",
                            "extract": (
                                "The prime minister of India is the head of government of India. "
                                "Narendra Modi has held the office since 2014 and leads the cabinet."
                            ),
                        }
                    ]
                }
            },
        )

    router = LlmRouter(providers=[], transport=httpx.MockTransport(handler))
    response = asyncio.run(
        router.generate("who is the prime minister of india", query="who is the prime minister of india")
    )
    assert response.provider_used == "wikipedia"
    assert "Narendra Modi" in response.text
    assert "Wikipedia" in response.text
