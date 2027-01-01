"""Offline tests for rag_store + novel endpoints (no LLM calls).

The live Instructor path is covered by the /v1/novel/extract smoke test
against the configured backend; here we pin chunking, TF-IDF retrieval,
and the HTTP auth/shape contract.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("RAG_EMBEDDER", "tfidf")
os.environ.setdefault("VIDEO_JOBS_DIR", "/tmp/http_jobs_test")
os.environ.setdefault("VIDEO_ENGINE_TOKEN", "testtoken")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_store import RagCollection, chunk_text, est_tokens  # noqa: E402


TEXT = (
    "Amara sold spices at the Lagos market. She traded pepper and ginger. "
    "Amara hid the brass key inside her wrapper. The key opened the lighthouse door. "
    "Inside she found a ledger written in blue ink."
)


def test_chunking_and_token_estimate():
    chunks = chunk_text(TEXT, chunk_chars=120, overlap_chars=30)
    assert len(chunks) >= 2
    assert all(c["text"] for c in chunks)
    assert est_tokens(TEXT) == max(1, len(TEXT) // 4)


def test_rag_index_and_search(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DIR", str(tmp_path))
    import rag_store

    rag_store.RAG_DIR = tmp_path
    coll = RagCollection("test-novel")
    info = coll.index_documents([{"id": "ch1", "title": "Chapter 1", "text": TEXT}])
    assert info["chunks"] >= 1
    hits = coll.search("brass key lighthouse", top_k=2)
    assert hits and "key" in hits[0]["text"].lower()


def test_http_endpoints_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_EMBEDDER", "tfidf")
    import rag_store

    rag_store.RAG_DIR = tmp_path
    import api_server

    client = api_server.app.test_client()
    headers = {"Authorization": "Bearer testtoken"}
    assert client.get("/health").status_code == 200
    assert client.get("/v1/novel/status", headers=headers).status_code == 200
    assert client.get("/v1/novel/status").status_code == 401

    r = client.post("/v1/rag/index", headers=headers, json={
        "collection": "demo",
        "documents": [{"id": "ch1", "title": "Chapter 1", "text": TEXT}],
    })
    assert r.status_code == 200

    r = client.post("/v1/rag/search", headers=headers, json={
        "collection": "demo", "query": "brass key", "top_k": 1,
    })
    assert r.status_code == 200
    assert r.get_json()["hits"]

    assert client.get("/ui").status_code == 200
