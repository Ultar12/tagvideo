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


def test_sampling_defaults_are_deterministic_and_balanced():
    kwargs = endpoint_ai.sampling_kwargs()
    assert kwargs["temperature"] == 0.0
    assert kwargs["top_p"] == endpoint_ai.TOP_P
    assert kwargs["frequency_penalty"] == kwargs["presence_penalty"]
    assert kwargs["top_k"] == endpoint_ai.TOP_K


def test_creative_sampling_raises_temperature_only():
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
