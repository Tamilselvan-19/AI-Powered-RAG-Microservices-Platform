from __future__ import annotations

import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from . import db
from .config import Settings
from .file_ingest import SUPPORTED_EXTENSIONS, FileIngestError, extract_text, normalize_source_id
from .intent import Intent, IntentClassifier
from .llm import MAX_ANSWER_CHARS, LlmRouter
from .schemas import AuthRequest, ChatRequest, IngestRequest, QueryRequest
from .security import bearer_token, create_token, decode_token, hash_password, verify_password
from .vectorstore import VectorStore

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

_SCRIPT_BLOCK_RE = re.compile(r"(?is)<(script|style)\b[^>]*>.*?</\1\s*>")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def sanitize_user_text(value: str) -> str:
    """Remove markup/control characters before routing and prompting.

    This keeps an HTML/XSS payload from changing intent routing or being sent
    to the provider as if it were part of the question.
    """

    cleaned = _SCRIPT_BLOCK_RE.sub(" ", value or "")
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


SAMPLE_DOCUMENTS: list[tuple[str, str]] = [
    (
        "refund-policy.txt",
        "Our refund policy allows returns within 14 days of purchase. Refunds are issued to the original payment method within 5 business days after the returned item is received. Digital downloads are refundable within 14 days if the download has not been activated. Items purchased during a sale can be returned for store credit after 14 days.",
    ),
    (
        "support-hours.txt",
        "Customer support is available Monday to Friday from 9:00 AM to 6:00 PM Indian Standard Time. Priority support customers receive a first response within 4 business hours. Enterprise support is available 24 hours a day, 7 days a week through the support portal.",
    ),
]


def seed_demo_data(vectorstore: VectorStore, force: bool = False) -> int:
    if not force and vectorstore.count() > 0:
        return 0
    total = 0
    for source_id, content in SAMPLE_DOCUMENTS:
        total += vectorstore.ingest(content, source_id)
    return total


def _error(message: str, status_code: int) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def create_app(settings: Settings | None = None, *, llm_transport: Any | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    db.init_db(settings.database_path)
    vectorstore = VectorStore(settings.database_path)
    classifier = IntentClassifier()
    llm_router = LlmRouter.from_env(
        timeout=settings.llm_timeout_seconds,
        transport=llm_transport,
        web_fallback=settings.web_fallback,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        db.init_db(settings.database_path)
        if settings.seed_demo_data:
            seed_demo_data(vectorstore)
        yield

    app = FastAPI(
        title="AI-Powered RAG Microservices Platform",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.vectorstore = vectorstore
    app.state.classifier = classifier
    app.state.llm_router = llm_router

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def optional_user(authorization: str | None = Header(default=None)) -> str | None:
        token = bearer_token(authorization)
        if token:
            try:
                payload = decode_token(token, settings.get_jwt_secret())
            except Exception:
                raise HTTPException(status_code=401, detail="Invalid or expired token")
            username = payload.get("sub") or payload.get("username")
            if username:
                return str(username)
            raise HTTPException(status_code=401, detail="Invalid or expired token")
        if settings.require_auth:
            raise HTTPException(status_code=401, detail="Authentication required")
        return None

    def required_user(authorization: str | None = Header(default=None)) -> str:
        user = optional_user(authorization)
        if not user:
            raise HTTPException(status_code=401, detail="Authentication required")
        return user

    def auth_payload(username: str) -> dict[str, Any]:
        token = create_token(username, settings.get_jwt_secret(), settings.jwt_expire_seconds)
        return {"token": token, "accessToken": token, "username": username}

    def grounded_prompt(context: str, query: str) -> str:
        context = (context or "").strip()[:2400]
        return (
            "Answer the question using ONLY the context below.\n"
            "Rules: be direct; use 1-3 short sentences (70 words max); no headings, "
            "tables, or code fences; include an exact number only when it helps answer; "
            "if the context does not contain the answer, reply exactly: "
            "\"I don't have that information in my knowledge base.\"\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION: {query}"
        )

    def chat_grounded_prompt(context: str, query: str) -> str:
        return grounded_prompt(context, query)

    @app.get("/", include_in_schema=False, response_model=None)
    def index() -> Any:
        if STATIC_INDEX.exists():
            return FileResponse(STATIC_INDEX)
        return PlainTextResponse("AI-Powered RAG Microservices Platform is running. See /api/health.")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        providers = llm_router.status()
        return {
            "status": "ok",
            "service": "ai-powered-rag-microservices-platform",
            "runtime": "python-fastapi",
            "mode": "live-provider" if providers else "local-extractive",
            "providers": providers,
            "documents": vectorstore.count(),
            "vectorStore": "sqlite-tfidf",
            "fileIngestion": "/api/ingest/file",
            "supportedUploadExtensions": sorted(SUPPORTED_EXTENSIONS),
            "maxUploadMb": settings.max_upload_mb,
            "webFallback": settings.web_fallback,
            "answerStyle": "concise",
            "maxAnswerChars": MAX_ANSWER_CHARS,
        }

    @app.get("/actuator/health")
    def actuator_health() -> dict[str, Any]:
        return health()

    @app.get("/api/ping", response_class=PlainTextResponse)
    def ping() -> str:
        return "pong"

    @app.get("/api/providers")
    def providers() -> dict[str, Any]:
        configured = llm_router.status()
        return {"providers": configured, "mode": "live-provider" if configured else "local-extractive"}

    @app.post("/api/auth/register")
    def register(payload: AuthRequest) -> Any:
        username = (payload.username or "").strip()
        password = payload.password or ""
        if len(username) < 3:
            return _error("Username must be at least 3 characters", 400)
        if len(password) < 6:
            return _error("Password must be at least 6 characters", 400)
        if not db.create_user(settings.database_path, username, hash_password(password)):
            return _error("Username already taken", 409)
        return auth_payload(username)

    @app.post("/api/auth/login")
    def login(payload: AuthRequest) -> Any:
        username = (payload.username or "").strip()
        user = db.get_user(settings.database_path, username)
        if not user or not verify_password(payload.password or "", user["password_hash"]):
            return _error("Invalid username or password", 401)
        return auth_payload(username)

    @app.get("/api/me")
    def me(username: str = Depends(required_user)) -> dict[str, Any]:
        return {"username": username}

    @app.post("/api/ingest")
    def ingest(payload: IngestRequest, _user: str | None = Depends(optional_user)) -> Any:
        content = payload.get_content()
        source_id = payload.get_source_id()
        if not content:
            return _error("Content cannot be empty", 400)
        chunks = vectorstore.ingest(content, source_id)
        try:
            db.record_event(
                settings.database_path,
                "document.ingested",
                {"sourceId": source_id, "chunksCreated": chunks},
            )
        except Exception:
            pass
        return {"sourceId": source_id, "chunksCreated": chunks, "status": "ingested"}

    @app.post("/api/ingest/file")
    async def ingest_file(
        file: UploadFile = File(...),
        sourceId: str | None = Form(default=None),
        _user: str | None = Depends(optional_user),
    ) -> Any:
        data = await file.read()
        if len(data) > settings.max_upload_bytes:
            return _error(f"File exceeds max size of {settings.max_upload_mb:g} MB", 413)

        filename = file.filename or "uploaded-document"
        try:
            text = extract_text(filename, data)
        except FileIngestError as exc:
            return _error(str(exc), 400)
        if not text.strip():
            return _error("No readable text found in file", 400)

        source_id = normalize_source_id(filename, sourceId)
        chunks = vectorstore.ingest(text, source_id)
        try:
            db.record_event(
                settings.database_path,
                "document.ingested",
                {
                    "sourceId": source_id,
                    "chunksCreated": chunks,
                    "filename": filename,
                    "sizeBytes": len(data),
                    "contentType": file.content_type,
                    "via": "file-upload",
                },
            )
        except Exception:
            pass
        return {
            "sourceId": source_id,
            "chunksCreated": chunks,
            "status": "ingested",
            "filename": filename,
            "sizeBytes": len(data),
            "contentType": file.content_type,
        }

    @app.post("/api/demo/seed")
    def seed(_user: str | None = Depends(optional_user)) -> dict[str, Any]:
        chunks = seed_demo_data(vectorstore, force=True)
        return {"status": "seeded", "chunksCreated": chunks, "sources": vectorstore.sources()}

    @app.get("/api/documents")
    def documents() -> dict[str, Any]:
        return {"documents": vectorstore.sources(), "chunks": vectorstore.count()}

    @app.get("/api/events")
    def events(limit: int = 100) -> dict[str, Any]:
        return {"events": db.list_events(settings.database_path, limit=max(1, min(limit, 500)))}

    @app.get("/api/test/classify")
    def test_classify(query: str) -> str:
        return classifier.classify(sanitize_user_text(query), vectorstore).intent.value

    @app.get("/api/query/test-retrieval", response_class=PlainTextResponse)
    def test_retrieval(query: str) -> str:
        context = vectorstore.relevant_context(sanitize_user_text(query), top_k=5)
        return context if context.strip() else "NO CONTEXT FOUND"

    @app.post("/api/query")
    async def handle_query(payload: QueryRequest, _user: str | None = Depends(optional_user)) -> Any:
        query = sanitize_user_text(payload.get_query())
        if not query:
            return _error("Query must not be blank", 400)

        conversation_id = payload.get_conversation_id() or f"conv-{uuid.uuid4().hex[:12]}"
        decision = classifier.classify(query, vectorstore)
        intent = decision.intent
        chunks = vectorstore.search(query, top_k=5, threshold=0.0) if intent == Intent.RAG_QUERY else []

        if intent == Intent.RAG_QUERY and chunks:
            context = "\n\n".join(chunk.text for chunk in chunks)
            prompt = grounded_prompt(context, query)
        else:
            chunks = []
            intent = Intent.DIRECT_LLM
            prompt = query

        llm_response = await llm_router.generate(prompt, query=query, chunks=chunks)

        try:
            db.save_chat_message(
                settings.database_path,
                conversation_id,
                query,
                llm_response.text,
                intent.value,
                llm_response.provider_used,
            )
        except Exception:
            pass

        try:
            db.record_event(
                settings.database_path,
                "query.processed",
                {
                    "conversationId": conversation_id,
                    "query": query,
                    "intentUsed": intent.value,
                    "providerUsed": llm_response.provider_used,
                    "fallbackTriggered": llm_response.fallback_triggered,
                },
            )
        except Exception:
            pass

        return {
            "answer": llm_response.text,
            "intentUsed": intent.value,
            "providerUsed": llm_response.provider_used,
            "fallbackTriggered": llm_response.fallback_triggered,
            "conversationId": conversation_id,
            "sources": [
                {
                    "sourceId": chunk.source_id,
                    "score": round(chunk.score, 4),
                    "excerpt": chunk.text[:240],
                }
                for chunk in chunks[:3]
            ],
        }

    @app.post("/api/chat")
    async def chat(payload: ChatRequest, _user: str | None = Depends(optional_user)) -> Any:
        message = sanitize_user_text(payload.get_message())
        if not message:
            return _error("Message cannot be empty", 400)

        conversation_id = payload.get_conversation_id() or f"conv-{uuid.uuid4().hex[:12]}"
        decision = classifier.classify(message, vectorstore)
        rag_used = decision.intent == Intent.RAG_QUERY
        chunks = vectorstore.search(message, top_k=5, threshold=0.0) if rag_used else []
        if rag_used:
            context = "\n\n".join(chunk.text for chunk in chunks)
            prompt = chat_grounded_prompt(context, message)
            intent_name = Intent.RAG_QUERY.value
        else:
            prompt = message
            intent_name = Intent.DIRECT_LLM.value

        llm_response = await llm_router.generate(prompt, query=message, chunks=chunks)
        try:
            db.save_chat_message(
                settings.database_path,
                conversation_id,
                message,
                llm_response.text,
                intent_name,
                llm_response.provider_used,
            )
        except Exception:
            pass

        return {
            "response": llm_response.text,
            "answer": llm_response.text,
            "intent": intent_name,
            "intentUsed": intent_name,
            "provider": llm_response.provider_used,
            "providerUsed": llm_response.provider_used,
            "fallbackTriggered": llm_response.fallback_triggered,
            "conversationId": conversation_id,
            "sources": [
                {
                    "sourceId": chunk.source_id,
                    "score": round(chunk.score, 4),
                    "excerpt": chunk.text[:240],
                }
                for chunk in chunks[:3]
            ],
        }

    @app.get("/api/query/history/{conversation_id}")
    def history(conversation_id: str) -> list[dict[str, Any]]:
        return db.list_chat_history(settings.database_path, conversation_id)

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed"
        return JSONResponse(status_code=exc.status_code, content={"error": detail})

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(__import__("os").environ.get("PORT", "8000")))
