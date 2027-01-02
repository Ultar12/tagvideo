"""Offline tests for live web search grounding (web_search.py + /v1/ai/chat)."""
import os
import sys
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("RAG_EMBEDDER", "tfidf")
os.environ.setdefault("VIDEO_JOBS_DIR", "/tmp/http_jobs_test")
os.environ.setdefault("VIDEO_ENGINE_TOKEN", "testtoken")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import api_server  # noqa: E402
import ai_chat as ai_chat_module  # noqa: E402
import web_search  # noqa: E402
from ai_chat import ChatReply  # noqa: E402

HEADERS = {"Authorization": "Bearer testtoken"}


def test_needs_search_heuristic():
    assert web_search.needs_search("What is the latest news today?")
    assert web_search.needs_search("Who won the match?")
    assert not web_search.needs_search("hi")
    assert not web_search.needs_search("Summarize this text")
    # Normal advice questions must browse too (no freshness/wh words).
    assert web_search.needs_search("Best way to promote wall art for Europeans")
    assert web_search.needs_search("How to fix a phone screen that goes black")
    # Short clarifications continue the topic and must search.
    assert web_search.needs_search("Yes I mean YTA")
    assert not web_search.needs_search("hi")
    assert not web_search.needs_search("yes")


def test_extract_search_query_uses_instruction_not_quote():
    # Replying to an AI answer: search the NEW question, not the quote.
    blob = (
        '[Quoted Message]:\n"Yes, users have reported issues ... [1, 5]."'
        "\n\n[My Instruction]:\nBest way to promote wallart forostly Europeans"
    )
    assert web_search.extract_search_query(blob) == (
        "Best way to promote wallart forostly Europeans"
    )
    assert web_search.needs_search(blob)
    # Plain prompts pass through unchanged.
    assert web_search.extract_search_query("What is the latest news?") == (
        "What is the latest news?"
    )


def test_should_search_modes():
    assert web_search.should_search("anything", explicit=True)
    assert not web_search.should_search("latest news today", explicit=False)
    assert not web_search.should_search("latest news today", explicit=True, response_schema={})


def test_search_web_parses_tavily(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    web_search._reset_cache_for_tests()
    fake = Mock()
    fake.raise_for_status = Mock()
    fake.json = Mock(return_value={"results": [
        {"title": "Example", "url": "https://example.com/a", "content": "Body."},
    ]})
    with patch("web_search.requests.post", return_value=fake):
        results = web_search.search_web("latest example news")
    assert results == [{"title": "Example", "url": "https://example.com/a", "snippet": "Body."}]


def test_search_failure_returns_empty(monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "duckduckgo")
    web_search._reset_cache_for_tests()
    with patch("web_search.requests.post", side_effect=RuntimeError("down")):
        assert web_search.search_web("anything at all") == []


def test_ai_chat_injects_web_context(monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "duckduckgo")
    captured = {}

    def fake_chat_structured(messages, model=None, used_context=False):
        captured["messages"] = [dict(m) for m in messages]
        captured["used_context"] = used_context
        return ChatReply(answer="Grounded answer [1]", used_context=used_context)

    results = [{"title": "News", "url": "https://example.com/a", "snippet": "Body text."}]
    monkeypatch.setattr(ai_chat_module, "chat_structured", fake_chat_structured)
    monkeypatch.setattr(web_search, "search_web", lambda q, count=None, tavily_api_key=None: results)
    client = api_server.app.test_client()
    resp = client.post("/v1/ai/chat", json={
        "messages": [{"role": "user", "content": "What is the latest news?"}],
        "search": True,
    }, headers=HEADERS)
    assert resp.status_code == 200, resp.get_data(as_text=True)
    body = resp.get_json()
    assert body["web_results"] == results
    contents = [m["content"] for m in captured["messages"]]
    assert any("WEB SEARCH RESULTS" in c and "https://example.com/a" in c for c in contents)
    # Last user message stays last (lost-in-the-middle guard).
    assert captured["messages"][-1]["content"] == "What is the latest news?"
    assert captured["used_context"] is True
    # Normal chat: [1] markers stripped from the returned answer.
    assert body["answer"] == "Grounded answer"
    assert "[1]" not in body["answer"]
    assert "Sources:" not in body["answer"]


def test_ai_chat_search_false_skips_search(monkeypatch):
    def fake_chat_structured(messages, model=None, used_context=False):
        return ChatReply(answer="Plain answer", used_context=used_context)

    monkeypatch.setattr(ai_chat_module, "chat_structured", fake_chat_structured)

    def boom(query, count=None, tavily_api_key=None):  # pragma: no cover - must never run
        raise AssertionError("search_web must not be called")

    monkeypatch.setattr(web_search, "search_web", boom)
    client = api_server.app.test_client()
    resp = client.post("/v1/ai/chat", json={
        "messages": [{"role": "user", "content": "What is the latest news?"}],
        "search": False,
    }, headers=HEADERS)
    assert resp.status_code == 200, resp.get_data(as_text=True)
    assert resp.get_json()["web_results"] == []


def test_ai_chat_uses_forwarded_tavily_key(monkeypatch):
    """TG_TAG forwards its Tavily key; EC2 uses it for that call only."""
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    web_search._reset_cache_for_tests()
    captured = {}

    def fake_chat_structured(messages, model=None, used_context=False):
        return ChatReply(answer="Grounded [1]", used_context=used_context)

    monkeypatch.setattr(ai_chat_module, "chat_structured", fake_chat_structured)

    fake_resp = Mock()
    fake_resp.raise_for_status = Mock()
    fake_resp.json = Mock(return_value={"results": [
        {"title": "News", "url": "https://example.com/a", "content": "Body."},
    ]})
    with patch("web_search.requests.post", return_value=fake_resp) as post:
        client = api_server.app.test_client()
        resp = client.post("/v1/ai/chat", json={
            "messages": [{"role": "user", "content": "What is the latest news?"}],
            "search": True,
            "tavily_api_key": "tvly-forwarded-ec2",
        }, headers=HEADERS)
        captured["call"] = post.call_args
    assert resp.status_code == 200, resp.get_data(as_text=True)
    assert captured["call"].kwargs["json"]["api_key"] == "tvly-forwarded-ec2"
    assert resp.get_json()["web_results"][0]["url"] == "https://example.com/a"
    # Forwarded key is never persisted to EC2 env/config.
    assert web_search.os.getenv("TAVILY_API_KEY", "") == ""


def test_live_score_query_is_fresh_and_live():
    q = "Wats d currently live score between Bournemouth and Aston villa"
    assert web_search._is_freshness_query(q)
    assert web_search._is_live_query(q)
    assert web_search.needs_search(q)


def test_search_appends_today_date_and_drops_stale(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    web_search._reset_cache_for_tests()
    fake = Mock()
    fake.raise_for_status = Mock()
    fake.json = Mock(return_value={"results": [
        {"title": "Live Updates | AFC Bournemouth vs Aston Villa | 07.02.2026",
         "url": "https://example.com/old", "content": "Old 1-1 draw."},
        {"title": "Bournemouth vs. Aston Villa (Jan 2, 2027) Live Score",
         "url": "https://example.com/live", "content": "Today live.",
         "published_date": "Sat, 02 Jan 2027 17:00:00 GMT"},
    ]})
    with patch("web_search.requests.post", return_value=fake) as post:
        results = web_search.search_web(
            "Wats d currently live score between Bournemouth and Aston villa"
        )
    sent = post.call_args_list[0].kwargs["json"]
    assert web_search.today_label() in sent["query"]
    assert sent["search_depth"] == "advanced"
    urls = [r["url"] for r in results]
    assert "https://example.com/old" not in urls
    assert urls[0] == "https://example.com/live"
    assert results[0]["published_date"] == "Sat, 02 Jan 2027 17:00:00 GMT"


def test_live_search_enriches_snippets_from_extracted_pages(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    web_search._reset_cache_for_tests()
    fake = Mock()
    fake.raise_for_status = Mock()
    fake.json = Mock(return_value={"results": [
        {"title": "Bournemouth vs Aston Villa LIVE! Premier League score updates",
         "url": "https://example.com/live-blog",
         "content": "Bournemouth vs Aston Villa scheduled for 5:30 PM today.",
         "published_date": "Sat, 02 Jan 2027 16:00:00 GMT"},
    ]})
    pages = {"https://example.com/live-blog": "Half Time: Bournemouth 1-0 Aston Villa - Live on Sky"}
    with patch("web_search.requests.post", return_value=fake), patch.object(
        web_search, "_extract_tavily_pages", return_value=pages
    ):
        results = web_search.search_web(
            "Wats d currently live score between Bournemouth and Aston villa"
        )
    assert "Live score:" in results[0]["snippet"]
    assert "Bournemouth 1-0 Aston Villa" in results[0]["snippet"]
    assert "score line" in web_search.SEARCH_CONTEXT_RULES


def test_current_football_update_is_sports_live():
    # Regression: no score/match/live word -> used to skip live treatment.
    q = "What's the current football update for AS Roma and Frosinone"
    assert web_search._is_sports_live_query(q)
    assert web_search._is_live_query(q)
    assert "Current time:" in web_search.format_search_context(
        [{"title": "T", "url": "https://example.com", "snippet": "S."}], query=q
    )


def test_ai_chat_answers_live_fixture_without_model(monkeypatch):
    """A known live fixture is answered from ESPN, model never called."""
    fixture = {
        "homeTeam": {"name": "AFC Bournemouth", "shortName": "Bournemouth"},
        "awayTeam": {"name": "Aston Villa", "shortName": "Aston Villa"},
        "score": {"fullTime": {"home": 1, "away": 0}, "halfTime": {"home": None, "away": None}},
        "status": "LIVE", "minute": "58'", "competition": {"name": "English Premier League"},
        "utcDate": "2027-01-02T17:30:00Z", "venue": "Vitality Stadium", "goalEvents": [],
    }
    monkeypatch.setattr(web_search, "sports_fixture_context", lambda prompt, history=None: fixture)

    def boom(messages, model=None, used_context=False):  # pragma: no cover
        raise AssertionError("model must not be called for a known fixture")

    monkeypatch.setattr(ai_chat_module, "chat_structured", boom)
    client = api_server.app.test_client()
    resp = client.post("/v1/ai/chat", json={
        "messages": [{"role": "user", "content": "Wats d currently live score between Bournemouth and Aston villa"}],
        "search": True,
    }, headers=HEADERS)
    assert resp.status_code == 200, resp.get_data(as_text=True)
    body = resp.get_json()
    assert "Bournemouth 1–0 Aston Villa" in body["answer"]
    assert "has not started" not in body["answer"]
    assert body["web_results"][0]["url"] == "espn-scoreboard"
