"""General /ai chat (Telegram /ai + browser UI) — NOT novel logic.

Sits on the shared engine in ``endpoint_ai`` alongside (but completely
separate from) ``novel_ai``:

    endpoint_ai  -> shared Instructor client, model, retries, token cap
    novel_ai     -> chapter schemas + novel prompts only
    ai_chat      -> THIS file: general chat schema + prompt only

Instructor guarantees the ChatReply shape, so Telegram never has to guess
whether the model returned a usable answer, and the UI can render
follow-ups without string parsing.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from endpoint_ai import create_structured, owner_question_answer

__all__ = ["ChatReply", "chat_structured"]


class ChatReply(BaseModel):
    """Structured reply for general /ai chat."""

    answer: str = Field(description="The assistant's answer to the user")
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="At most 3 useful follow-up questions the user might ask next",
    )
    used_context: bool = Field(
        default=False,
        description="True if retrieved RAG passages were provided and used",
    )

    @field_validator("answer")
    @classmethod
    def _answer_not_empty(cls, value: str) -> str:
        if not (value or "").strip():
            raise ValueError("answer must not be empty")
        return value

    @field_validator("follow_up_questions")
    @classmethod
    def _cap_follow_ups(cls, value: list[str]) -> list[str]:
        cleaned = [str(q).strip() for q in (value or []) if str(q).strip()]
        return cleaned[:3]


def chat_structured(messages: list[dict], model: str | None = None,
                    used_context: bool = False) -> ChatReply:
    """General chat as a structured ChatReply.

    ``messages`` is the caller's chat-style history; the caller is
    responsible for token-budgeting it (TG_TAG uses novel_context budgets;
    the endpoint also caps total characters as a safety net).
    """
    # Direct owner questions get the exact configured answer with no model
    # call, so chat history or injected text can never talk it out of it.
    last_user = next(
        (str(m.get("content") or "") for m in reversed(messages or [])
         if isinstance(m, dict) and m.get("role") == "user"),
        "",
    )
    _owner_answer = owner_question_answer(last_user)
    if _owner_answer:
        return ChatReply(answer=_owner_answer, follow_up_questions=[], used_context=False)
    reply = create_structured(ChatReply, messages, model=model)
    reply.used_context = bool(used_context)
    reply.follow_up_questions = (reply.follow_up_questions or [])[:3]
    return reply
