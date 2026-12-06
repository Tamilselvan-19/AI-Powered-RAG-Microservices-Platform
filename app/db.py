from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _resolve_path(db_path: str) -> Path | None:
    if db_path == ":memory:":
        return None
    path = Path(db_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


@contextmanager
def connect(db_path: str) -> Iterator[sqlite3.Connection]:
    resolved = _resolve_path(db_path)
    if resolved is not None:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str) -> None:
    with connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                query_text TEXT NOT NULL,
                response_text TEXT NOT NULL,
                intent_used TEXT,
                provider_used TEXT,
                timestamp TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chat_conversation
                ON chat_messages(conversation_id, timestamp);

            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_source ON document_chunks(source_id);

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_user(db_path: str, username: str, password_hash: str) -> bool:
    try:
        with connect(db_path) as conn:
            conn.execute(
                "INSERT INTO users(username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, password_hash, _now_iso()),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def get_user(db_path: str, username: str) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, created_at FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    return dict(row) if row else None


def save_chat_message(
    db_path: str,
    conversation_id: str,
    query_text: str,
    response_text: str,
    intent_used: str,
    provider_used: str,
) -> dict[str, Any]:
    timestamp = _now_iso()
    with connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO chat_messages(conversation_id, query_text, response_text, intent_used, provider_used, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (conversation_id, query_text, response_text, intent_used, provider_used, timestamp),
        )
        message_id = cursor.lastrowid
    return {
        "id": message_id,
        "conversationId": conversation_id,
        "queryText": query_text,
        "responseText": response_text,
        "intentUsed": intent_used,
        "providerUsed": provider_used,
        "timestamp": timestamp,
    }


def list_chat_history(db_path: str, conversation_id: str, limit: int = 200) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, conversation_id, query_text, response_text, intent_used, provider_used, timestamp
            FROM chat_messages
            WHERE conversation_id = ?
            ORDER BY timestamp ASC, id ASC
            LIMIT ?
            """,
            (conversation_id, limit),
        ).fetchall()

    history: list[dict[str, Any]] = []
    for row in rows:
        history.append(
            {
                "id": row["id"],
                "conversationId": row["conversation_id"],
                "queryText": row["query_text"],
                "responseText": row["response_text"],
                "intentUsed": row["intent_used"],
                "providerUsed": row["provider_used"],
                "timestamp": row["timestamp"],
                # Friendly aliases for newer clients.
                "query": row["query_text"],
                "answer": row["response_text"],
            }
        )
    return history


def replace_document_chunks(db_path: str, source_id: str, chunks: list[str]) -> int:
    now = _now_iso()
    with connect(db_path) as conn:
        conn.execute("DELETE FROM document_chunks WHERE source_id = ?", (source_id,))
        conn.executemany(
            "INSERT INTO document_chunks(source_id, chunk_index, text, created_at) VALUES (?, ?, ?, ?)",
            [(source_id, index, text, now) for index, text in enumerate(chunks)],
        )
    return len(chunks)


def list_document_chunks(db_path: str) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, source_id, chunk_index, text FROM document_chunks ORDER BY id ASC"
        ).fetchall()
    return [
        {
            "id": row["id"],
            "sourceId": row["source_id"],
            "chunkIndex": row["chunk_index"],
            "text": row["text"],
        }
        for row in rows
    ]


def count_document_chunks(db_path: str) -> int:
    with connect(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS n FROM document_chunks").fetchone()
    return int(row["n"]) if row else 0


def document_summaries(db_path: str) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT source_id, COUNT(*) AS chunks
            FROM document_chunks
            GROUP BY source_id
            ORDER BY source_id ASC
            """
        ).fetchall()
    return [{"sourceId": row["source_id"], "chunks": int(row["chunks"])} for row in rows]


def record_event(db_path: str, topic: str, payload: dict[str, Any]) -> dict[str, Any]:
    created_at = _now_iso()
    payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    with connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO events(topic, payload, created_at) VALUES (?, ?, ?)",
            (topic, payload_json, created_at),
        )
        event_id = cursor.lastrowid
    return {"id": event_id, "topic": topic, "payload": payload, "createdAt": created_at}


def list_events(db_path: str, limit: int = 100) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, topic, payload, created_at FROM events ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    events: list[dict[str, Any]] = []
    for row in rows:
        try:
            payload = json.loads(row["payload"])
        except Exception:
            payload = {"raw": row["payload"]}
        events.append(
            {"id": row["id"], "topic": row["topic"], "payload": payload, "createdAt": row["created_at"]}
        )
    return events
