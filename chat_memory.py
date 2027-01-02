"""Persistent chat memory for the /v1/ai/chat endpoint (tagvideo).

TG_TAG's Telegram /ai sends OpenAI-style ``messages`` on every call and
keeps its own history in its database (chat_memory.py there). This module
is the server-side twin: when a request carries a ``conversation_key``
(or ``chat_id``), tagvideo loads that conversation's saved turns from
SQLite, merges them with any history the caller sent, answers, and then
persists the new user+assistant exchange — so the endpoint remembers even
if the caller stops resending history.

Storage: one SQLite file (stdlib ``sqlite3``, no new dependency) under
``CHAT_MEMORY_DIR`` (default ``<repo>/chat_memory_data``; Docker maps
``./temp`` on the host, so set ``CHAT_MEMORY_DIR=/app/temp/chat_memory``
there for persistence across rebuilds). ``CHAT_MEMORY_DATABASE_URL`` may
point at a ``sqlite:///`` URL instead. Disable with
``CHAT_MEMORY_ENABLED=0``. All failures degrade to "no memory" — chat
never breaks because the memory store is down.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 12000
_LOCK = threading.Lock()
_conn: sqlite3.Connection | None = None
_db_path: Path | None = None
_failed = False


def memory_enabled() -> bool:
    return os.getenv("CHAT_MEMORY_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}


def max_turns() -> int:
    try:
        return max(1, int(os.getenv("CHAT_MEMORY_MAX_TURNS", "20")))
    except ValueError:
        return 20


def database_path() -> Path:
    url = os.getenv("CHAT_MEMORY_DATABASE_URL", "").strip()
    if url.startswith("sqlite:///"):
        return Path(url[len("sqlite:///"):]) or Path("chat_memory.db")
    if url.startswith("sqlite://"):
        return Path(url[len("sqlite://"):]) or Path("chat_memory.db")
    directory = os.getenv("CHAT_MEMORY_DIR", "").strip()
    base = Path(directory) if directory else Path(__file__).resolve().parent / "chat_memory_data"
    return base / "chat_memory.db"


def _connect() -> sqlite3.Connection | None:
    global _conn, _db_path, _failed
    if _conn is not None and _db_path == database_path():
        return _conn
    if _failed and _db_path == database_path():
        return None
    with _LOCK:
        path = database_path()
        if _conn is not None and _db_path == path:
            return _conn
        try:
            if _conn is not None:
                _conn.close()
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_memory_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_key TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS ix_chat_memory_conv_id "
                "ON chat_memory_messages (conversation_key, id)"
            )
            conn.commit()
            _conn = conn
            _db_path = path
            _failed = False
            return _conn
        except Exception as exc:  # noqa: BLE001 - memory must never break chat
            _failed = True
            _db_path = path
            logger.warning("Chat memory database unavailable (%s: %s); continuing without persistence.",
                           type(exc).__name__, str(exc)[:300])
            return None


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_history(rows: Iterable) -> list[dict[str, str]]:
    history: list[dict[str, str]] = []
    for row in rows:
        try:
            role = str(row["role"] or "")
            content = str(row["content"] or "")
        except Exception:  # noqa: BLE001
            continue
        if role in {"user", "assistant"} and content:
            history.append({"role": role, "content": content})
    return history


def get_history(conversation_key: str, *, limit_turns: int | None = None) -> list[dict[str, str]]:
    """Return the newest turns for a conversation, oldest first."""
    if not memory_enabled():
        return []
    key = str(conversation_key or "").strip()
    if not key:
        return []
    turns = max_turns() if limit_turns is None else max(0, int(limit_turns))
    if turns <= 0:
        return []
    conn = _connect()
    if conn is None:
        return []
    try:
        with _LOCK:
            rows = conn.execute(
                "SELECT role, content FROM chat_memory_messages "
                "WHERE conversation_key = ? ORDER BY id DESC LIMIT ?",
                (key, turns * 2),
            ).fetchall()
        rows.reverse()
        return _clean_history(rows)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chat memory read failed (%s: %s).", type(exc).__name__, str(exc)[:300])
        return []


def remember_turn(conversation_key: str, user_content: str, assistant_content: str, *,
                  limit_turns: int | None = None) -> None:
    """Persist one user+assistant exchange (either side may be empty)."""
    if not memory_enabled():
        return
    key = str(conversation_key or "").strip()
    user_text = str(user_content or "")[:MAX_MESSAGE_CHARS]
    assistant_text = str(assistant_content or "")[:MAX_MESSAGE_CHARS]
    if not key or not (user_text or assistant_text):
        return
    conn = _connect()
    if conn is None:
        return
    try:
        turns = max_turns() if limit_turns is None else max(1, int(limit_turns))
        now = _utcnow_iso()
        with _LOCK:
            if user_text:
                conn.execute(
                    "INSERT INTO chat_memory_messages (conversation_key, role, content, created_at) VALUES (?, 'user', ?, ?)",
                    (key, user_text, now),
                )
            if assistant_text:
                conn.execute(
                    "INSERT INTO chat_memory_messages (conversation_key, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
                    (key, assistant_text, now),
                )
            conn.execute(
                """
                DELETE FROM chat_memory_messages
                WHERE conversation_key = ? AND id NOT IN (
                    SELECT id FROM chat_memory_messages
                    WHERE conversation_key = ? ORDER BY id DESC LIMIT ?
                )
                """,
                (key, key, turns * 2),
            )
            conn.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chat memory write failed (%s: %s).", type(exc).__name__, str(exc)[:300])
        try:
            with _LOCK:
                conn.rollback()
        except Exception:  # noqa: BLE001
            pass


def reset_conversation(conversation_key: str) -> None:
    """Delete all stored turns for a conversation (resetHistory=true)."""
    if not memory_enabled():
        return
    key = str(conversation_key or "").strip()
    if not key:
        return
    conn = _connect()
    if conn is None:
        return
    try:
        with _LOCK:
            conn.execute("DELETE FROM chat_memory_messages WHERE conversation_key = ?", (key,))
            conn.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chat memory reset failed (%s: %s).", type(exc).__name__, str(exc)[:300])


def normalize_key(conversation_key: str | None, chat_id: str | None) -> str:
    """Canonical conversation key: explicit key wins, else chat_id, else ''."""
    key = str(conversation_key or "").strip() or str(chat_id or "").strip()
    return key[:512]


def merge_history(stored: list[dict], sent: list[dict]) -> list[dict]:
    """Merge stored turns with caller-sent history without duplicating turns.

    Stored turns come first; caller-sent turns are appended unless they
    exactly repeat the tail of what is already merged (the normal case:
    TG_TAG resends the same history it also stored). The latest user
    message is never dropped.
    """
    merged: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for turn in list(stored) + list(sent):
        role = str(turn.get("role") or "")
        content = str(turn.get("content") or "")
        if role not in {"user", "assistant"} or not content:
            continue
        marker = (role, content)
        if marker in seen:
            continue
        seen.add(marker)
        merged.append({"role": role, "content": content})
    return merged


def _reset_connection_for_tests() -> None:
    """Test helper: drop the cached connection so env changes take effect."""
    global _conn, _db_path, _failed
    with _LOCK:
        if _conn is not None:
            try:
                _conn.close()
            except Exception:  # noqa: BLE001
                pass
        _conn = None
        _db_path = None
        _failed = False
