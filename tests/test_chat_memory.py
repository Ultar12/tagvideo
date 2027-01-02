"""Offline tests for tagvideo chat memory (no live LLM calls)."""
import os
import sys
from pathlib import Path

os.environ.setdefault("RAG_EMBEDDER", "tfidf")
os.environ.setdefault("VIDEO_JOBS_DIR", "/tmp/http_jobs_test")
os.environ.setdefault("VIDEO_ENGINE_TOKEN", "testtoken")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chat_memory  # noqa: E402
import api_server  # noqa: E402
import ai_chat as ai_chat_module  # noqa: E402
from ai_chat import ChatReply  # noqa: E402


def _use_tmp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAT_MEMORY_DIR", str(tmp_path))
    monkeypatch.delenv("CHAT_MEMORY_DATABASE_URL", raising=False)
    monkeypatch.delenv("CHAT_MEMORY_ENABLED", raising=False)
    chat_memory._reset_connection_for_tests()


def test_remember_recall_and_reset(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    chat_memory.remember_turn("telegram:42", "My name is Ultar.", "Nice to meet you.")
    history = chat_memory.get_history("telegram:42")
    assert history == [
        {"role": "user", "content": "My name is Ultar."},
        {"role": "assistant", "content": "Nice to meet you."},
    ]
    chat_memory._reset_connection_for_tests()  # simulate restart
    assert chat_memory.get_history("telegram:42") == history
    chat_memory.reset_conversation("telegram:42")
    assert chat_memory.get_history("telegram:42") == []


def test_prune_and_disabled(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    for i in range(5):
        chat_memory.remember_turn("k", f"q{i}", f"a{i}", limit_turns=2)
    history = chat_memory.get_history("k")
    assert len(history) == 4
    assert history[0]["content"] == "q3"
    monkeypatch.setenv("CHAT_MEMORY_ENABLED", "0")
    assert chat_memory.get_history("k") == []
    chat_memory.remember_turn("k", "q", "a")
    monkeypatch.delenv("CHAT_MEMORY_ENABLED")
    assert chat_memory.get_history("k") == history


def test_merge_history_dedupes_resent_turns():
    stored = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
    ]
    sent = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ]
    assert chat_memory.merge_history(stored, sent) == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
    ]
    assert chat_memory.normalize_key(" telegram:9 ", "other") == "telegram:9"
    assert chat_memory.normalize_key(None, "ui:1") == "ui:1"
    assert chat_memory.normalize_key(None, None) == ""


def test_ai_chat_endpoint_saves_and_recalls(tmp_path, monkeypatch):
    _use_tmp_db(tmp_path, monkeypatch)
    seen: dict = {}

    def fake_chat(messages, model=None, used_context=False):
        seen["messages"] = [dict(m) for m in messages]
        last_user = [m for m in messages if m["role"] == "user"][-1]["content"]
        return ChatReply(answer=f"answer to: {last_user}", follow_up_questions=[])

    monkeypatch.setattr(ai_chat_module, "chat_structured", fake_chat)
    client = api_server.app.test_client()
    headers = {"Authorization": "Bearer testtoken"}

    r1 = client.post("/v1/ai/chat", json={
        "conversation_key": "telegram:42",
        "messages": [{"role": "user", "content": "My name is Ultar."}],
    }, headers=headers)
    assert r1.status_code == 200, r1.get_data(as_text=True)
    assert r1.get_json()["memory_key"] == "telegram:42"

    # Second call sends only the new question; stored history must be merged in.
    r2 = client.post("/v1/ai/chat", json={
        "conversation_key": "telegram:42",
        "messages": [{"role": "user", "content": "What is my name?"}],
    }, headers=headers)
    assert r2.status_code == 200, r2.get_data(as_text=True)
    contents = [m["content"] for m in seen["messages"]]
    assert "My name is Ultar." in contents
    assert "answer to: My name is Ultar." in contents
    assert contents[-1] == "What is my name?"

    # Memory endpoint reflects the stored conversation.
    r3 = client.get("/v1/ai/memory?conversation_key=telegram:42", headers=headers)
    assert r3.status_code == 200
    assert len(r3.get_json()["history"]) == 4

    # resetHistory clears before answering.
    r4 = client.post("/v1/ai/chat", json={
        "conversation_key": "telegram:42",
        "resetHistory": True,
        "messages": [{"role": "user", "content": "Fresh start."}],
    }, headers=headers)
    assert r4.status_code == 200
    contents = [m["content"] for m in seen["messages"]]
    assert "My name is Ultar." not in contents
