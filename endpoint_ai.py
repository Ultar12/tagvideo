"""Shared Instructor engine for every tagvideo AI endpoint.

This module is the ONLY place that talks to the model client. It owns:
  * the patched Instructor/OpenAI client (backend: openai or ollama),
  * model selection (ENDPOINT_MODEL / NOVEL_MODEL fallback),
  * retry + completion-token cap policy,
  * ``create_structured()`` — the one call every feature uses.

Feature modules sit on top of it and never touch the client directly:
  * ``novel_ai``  — novel-only schemas (NovelDraft, ChapterOutline, ...)
  * ``ai_chat``   — general Telegram /ai + UI chat (ChatReply)

Keeping the client here means the novel brain and the general /ai brain
share one connection/config, but their prompts, schemas, and logic stay
completely separate.
"""
from __future__ import annotations

import os
import threading

_client = None
_client_lock = threading.Lock()


def default_model() -> str:
    """ENDPOINT_MODEL wins; NOVEL_MODEL kept as a legacy fallback."""
    return (
        os.getenv("ENDPOINT_MODEL", "").strip()
        or os.getenv("NOVEL_MODEL", "").strip()
        or "gpt-6-luna"
    )


MODEL = default_model()
MAX_RETRIES = int(os.getenv("ENDPOINT_MAX_RETRIES", os.getenv("NOVEL_MAX_RETRIES", "2")))


def backend() -> str:
    return os.getenv("ENDPOINT_BACKEND", os.getenv("NOVEL_BACKEND", "openai")).strip().lower()


def instructor_client():
    global _client
    if _client is not None:
        return _client
    with _client_lock:
        if _client is not None:
            return _client
        import instructor
        from openai import OpenAI

        if backend() == "ollama":
            base_url = os.getenv("OLLAMA_OPENAI_URL", "http://127.0.0.1:11434/v1")
            raw = OpenAI(base_url=base_url, api_key=os.getenv("OLLAMA_API_KEY", "ollama"))
            mode = instructor.Mode.JSON
        else:
            raw = OpenAI()  # reads OPENAI_API_KEY / OPENAI_API_BASE
            mode = (
                instructor.Mode.MD_JSON
                if os.getenv("ENDPOINT_INSTRUCTOR_MODE", os.getenv("NOVEL_INSTRUCTOR_MODE")) == "md_json"
                else instructor.Mode.JSON
            )
        _client = instructor.from_openai(raw, mode=mode)
        return _client


def _completion_cap() -> int:
    cap = os.getenv("ENDPOINT_MAX_COMPLETION_TOKENS",
                    os.getenv("NOVEL_MAX_COMPLETION_TOKENS", "")).strip()
    if not cap and backend() != "ollama":
        # Chapter drafts are large structured outputs; the proxy default cap
        # truncates them. Ollama ignores/rejects the field, so skip it there.
        cap = "8000"
    return int(cap) if cap.isdigit() and int(cap) > 0 else 0


def create_structured(response_model, messages: list[dict], model: str | None = None):
    """One structured call: schema in, validated Python object out.

    Instructor re-prompts automatically on validation failure, so callers
    never parse loose strings.
    """
    kwargs: dict = {
        "model": model or MODEL,
        "response_model": response_model,
        "messages": messages,
    }
    cap = _completion_cap()
    if cap:
        kwargs["max_completion_tokens"] = cap
    return instructor_client().chat.completions.create(**kwargs, max_retries=MAX_RETRIES)


def chat_text(messages: list[dict], model: str | None = None) -> str:
    """Plain-text chat via the same patched client (no response_model)."""
    resp = instructor_client().chat.completions.create(
        model=model or MODEL, messages=messages
    )
    return resp.choices[0].message.content or ""
