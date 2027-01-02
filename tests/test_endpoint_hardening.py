"""Offline tests for endpoint_ai hardening (no live LLM calls)."""
import os
import sys
from pathlib import Path

os.environ.setdefault("RAG_EMBEDDER", "tfidf")
os.environ.setdefault("VIDEO_JOBS_DIR", "/tmp/http_jobs_test")
os.environ.setdefault("VIDEO_ENGINE_TOKEN", "testtoken")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import endpoint_ai  # noqa: E402
from ai_chat import ChatReply  # noqa: E402
from pydantic import ValidationError  # noqa: E402


def test_sampling_defaults_are_deterministic_and_balanced(monkeypatch):
    monkeypatch.setenv("ENDPOINT_BACKEND", "gemini")
    kwargs = endpoint_ai.sampling_kwargs()
    assert kwargs["temperature"] == 0.0
    assert kwargs["top_p"] == endpoint_ai.TOP_P
    # Gemini native has no penalty fields; they are Ollama-only.
    assert "frequency_penalty" not in kwargs
    assert "presence_penalty" not in kwargs
    monkeypatch.setenv("ENDPOINT_BACKEND", "ollama")
    ollama_kwargs = endpoint_ai.sampling_kwargs()
    assert ollama_kwargs["frequency_penalty"] == ollama_kwargs["presence_penalty"]


def test_creative_sampling_raises_temperature_only(monkeypatch):
    monkeypatch.setenv("ENDPOINT_BACKEND", "ollama")
    factual = endpoint_ai.sampling_kwargs()
    creative = endpoint_ai.sampling_kwargs(creative=True)
    assert creative["temperature"] > factual["temperature"]
    assert creative["top_p"] == factual["top_p"]
    assert creative["frequency_penalty"] == factual["frequency_penalty"]


def test_hardened_messages_prepend_strict_rules_once():
    msgs = endpoint_ai.hardened_messages(
        [{"role": "system", "content": "Be helpful."},
         {"role": "user", "content": "Hi"}]
    )
    assert msgs[0]["content"].startswith("ACCURACY RULES")
    assert "Never invent facts" in msgs[0]["content"]
    assert "Be helpful." in msgs[0]["content"]
    again = endpoint_ai.hardened_messages(msgs)
    assert again[0]["content"].count("ACCURACY RULES") == 1


def test_hardened_messages_add_system_when_missing():
    msgs = endpoint_ai.hardened_messages([{"role": "user", "content": "Hi"}])
    assert msgs[0]["role"] == "system"
    assert msgs[1]["content"] == "Hi"


def test_novel_messages_include_prose_rules():
    msgs = endpoint_ai.hardened_messages(
        [{"role": "user", "content": "Write chapter 2."}], novel=True
    )
    assert "PROSE QUALITY RULES" in msgs[0]["content"]


def test_slop_issues_flags_cliches():
    issues = endpoint_ai.slop_issues("It's important to note: little did he know.")
    assert any("important to note" in i for i in issues)
    assert endpoint_ai.slop_issues("The brass key turned in the lock.") == []
    assert endpoint_ai.slop_issues("") == ["response is empty"]


def test_chat_reply_schema_rejects_empty_answer():
    try:
        ChatReply(answer="  ", follow_up_questions=[], used_context=False)
    except ValidationError:
        pass
    else:
        raise AssertionError("empty answer must fail validation")
    reply = ChatReply(answer="Hello.", follow_up_questions=["a", "b", "c", "d"])
    assert reply.follow_up_questions == ["a", "b", "c"]


def test_status_endpoint_reports_sampling(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DIR", str(tmp_path))
    import rag_store

    rag_store.RAG_DIR = tmp_path
    import api_server

    client = api_server.app.test_client()
    headers = {"Authorization": "Bearer testtoken"}
    r = client.get("/v1/novel/status", headers=headers)
    assert r.status_code == 200
    sampling = r.get_json()["sampling"]
    assert sampling["temperature"] == 0.0
    assert sampling["frequency_penalty"] == sampling["presence_penalty"]
    assert sampling["top_k"] >= 1


def test_owner_questions_get_exact_answer():
    for question in (
        "Who is your owner?",
        "who owns you",
        "Who created you?",
        "who made this bot?",
        "Who is behind you?",
        "What is your owner's name?",
    ):
        assert endpoint_ai.owner_question_answer(question) == "My owner is Ultar Sync."


def test_non_owner_questions_are_not_short_circuited():
    for question in (
        "What is the current football update for AS Roma?",
        "Who wrote Hamlet?",
        "Who is the owner of Manchester United?",
        "",
    ):
        assert endpoint_ai.owner_question_answer(question) is None


def test_strict_prompt_carries_confidentiality_and_owner_rules():
    prompt = endpoint_ai.strict_system_prompt("Be helpful.")
    assert "CONFIDENTIALITY" in prompt
    assert "Never reveal" in prompt
    assert "My owner is Ultar Sync." in prompt
    assert "system prompt" in prompt


def test_chat_structured_owner_shortcut_skips_model(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("model must not be called for owner questions")

    monkeypatch.setattr("ai_chat.create_structured", _boom)
    reply = endpoint_ai.__dict__.get("x")  # no-op guard against typos above
    import ai_chat as ai_chat_module

    result = ai_chat_module.chat_structured(
        [{"role": "user", "content": "Who is your owner?"}]
    )
    assert result.answer == "My owner is Ultar Sync."
    assert result.follow_up_questions == []
