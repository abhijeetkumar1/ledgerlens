"""The UI: SSE parsing, the API client's error mapping, the dashboard's numbers, and both Streamlit pages rendered with
AppTest against a fake API (no server, no network)."""
import json
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ledgerlens import config
from ledgerlens.platform import dashboard
from ledgerlens.platform.trace import write
from ledgerlens.ui import client as client_mod
from ledgerlens.ui.client import APIError, Client, parse_sse

UI = Path(client_mod.__file__).parent


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


def sse_body(events: list[tuple[str, dict]]) -> str:
    return ": ping\r\n\r\n" + "".join(f"event: {k}\r\ndata: {json.dumps(d)}\r\n\r\n" for k, d in events)


SOURCE = {"n": 1, "id": "MSFT_2026_c1", "ticker": "MSFT", "fiscal_year": 2026, "item": "Item 7", "section": "Revenue",
          "url": "https://www.sec.gov/Archives/x.htm", "score": 4.2, "text": "[MSFT 10-K]\nTotal revenue | $281,724"}
DONE = {"trace_id": "0123456789abcdef", "answer": "Revenue was $281,724 million [1].", "sources": [SOURCE],
        "checks": {"passed": True}, "refused_by": None, "code": None, "http": 200, "cache": "miss", "degraded": [],
        "route": "agent", "route_reason": "forced", "agent": {"steps": 2, "tool_calls": 1}, "cost_usd": 0.0004,
        "latency_ms": 2100.0}
EVENTS = [("meta", {"trace_id": DONE["trace_id"]}), ("route", {"target": "agent", "reason": "forced"}),
          ("step", {"node": "agent", "step": 1, "tool_calls": [{"name": "search_tables", "args": {"ticker": "MSFT"}}]}),
          ("sources", {"sources": [SOURCE]}), ("token", {"text": "Revenue was "}),
          ("token", {"text": "$281,724 million [1]."}), ("checks", {"passed": True, "withheld": False}),
          ("done", DONE)]


def test_parse_sse_skips_pings_and_decodes_json():
    evs = list(parse_sse(sse_body(EVENTS).splitlines(keepends=True)))
    assert [e["event"] for e in evs] == [k for k, _ in EVENTS] and evs[-1]["data"]["trace_id"] == DONE["trace_id"]


def test_client_streams_and_maps_errors():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.headers["X-API-Key"] == "slow":
            return httpx.Response(429, json={"detail": "rate limit: 3 requests/minute"}, headers={"Retry-After": "17"})
        return httpx.Response(200, text=sse_body(EVENTS), headers={"content-type": "text/event-stream"})

    ok = Client("good", "http://api", httpx.MockTransport(handler))
    assert [e["event"] for e in ok.stream("q")][-1] == "done"
    with pytest.raises(APIError) as e:
        list(Client("slow", "http://api", httpx.MockTransport(handler)).stream("q"))
    assert e.value.status == 429 and e.value.retry_after == "17" and "3 requests" in e.value.message


def trace(tid: str, day: str, ms: float, outcome="answered", cache="miss", route="pipeline", cost=0.001, best=1.0,
          spans=None, **attrs) -> dict:
    spans = spans or [{"name": "plan", "duration_ms": 100, "attrs": {"cost_usd": cost}},
                      {"name": "relevance_floor", "duration_ms": 0.1, "attrs": {"best_score": best}}]
    return {"trace_id": tid, "name": "ask", "started_at": f"{day}T10:00:00.000+00:00", "duration_ms": ms,
            "attrs": {"outcome": outcome, "cache": cache, "route": route, "cost_usd": cost, "checks_passed": True,
                      **attrs}, "spans": spans}


def test_dashboard_numbers():
    ts = [trace(f"t{i:015d}", "2026-11-01", 1000 + i, best=1.0 + (i % 5) / 10) for i in range(30)]
    ts += [trace(f"r{i:015d}", "2026-12-01", 2000, best=-2.0 + (i % 5) / 10, ttft_ms=400) for i in range(30)]
    agent_spans = [{"name": "agent", "duration_ms": 900, "attrs": {"cost_usd": 0.003}},  # = the steps' total
                   {"name": "agent_step", "duration_ms": 400, "attrs": {"cost_usd": 0.001}},
                   {"name": "agent_step", "duration_ms": 400, "attrs": {"cost_usd": 0.002}}]
    ts += [trace("a" * 16, "2026-12-01", 5000, route="agent", cost=0.003, spans=agent_spans),
           trace("c" * 16, "2026-12-01", 5, cache="hit", cost=0.0),
           trace("x" * 16, "2026-12-01", 50, outcome="refused:access", route=None, cost=0.0)]
    fb = [{"trace_id": "a" * 16, "rating": "down", "comment": "wrong"}, {"trace_id": "zzz", "rating": "up"}]
    m = dashboard.compute(ts, fb, [{"trace_id": "a" * 16, "faithfulness": 0.5, "route": "agent", "unsupported": []}],
                          recent_days=7)
    assert m["n"] == 63 and m["outcomes"] == {"answered": 62, "refused:access": 1}
    assert m["ttft_p50"] == pytest.approx(0.4) and m["cache_hit_rate"] == pytest.approx(1 / 63)
    assert m["stage_cost"]["agent_step"] == pytest.approx(0.003) and "agent" not in m["stage_cost"]  # no double count
    assert m["drift"]["psi"] > 0.25 and len(m["drift"]["recent"]) == 30  # moved: a large shift (cache hits excluded)
    assert m["feedback"] == {"down": 1} and m["thumbs_down"][0]["trace_id"] == "a" * 16  # unknown traces ignored
    assert m["online"]["faithfulness"] == 0.5 and m["routes"]["agent"] == 1
    assert dashboard.psi([1.0] * 5, [2.0] * 5) is None  # too few to say


@pytest.fixture
def fake_api(monkeypatch):
    sent = []
    monkeypatch.setattr(Client, "stream", lambda self, q, mode="auto", history=None: iter(
        [{"event": k, "data": d} for k, d in EVENTS]))
    monkeypatch.setattr(Client, "ready", lambda self: {"tickers": ["MSFT"], "chunks": 1234})
    monkeypatch.setattr(Client, "feedback", lambda self, tid, rating, comment="": sent.append((tid, rating)))
    return sent


def test_ask_page_streams_and_renders_an_answer(fake_api):
    at = AppTest.from_file(str(UI / "ask_page.py"), default_timeout=30).run()
    assert not at.exception
    at.chat_input[0].set_value("What was Microsoft's revenue?").run()
    text = "\n".join(m.value for m in at.markdown)
    assert r"Revenue was \$281,724 million [[1]](#src-0-1)." in text  # `$` escaped, the citation links to its card
    assert "Numbers and citations grounded" in text and "Filing on SEC EDGAR" in text
    assert "`search_tables`(ticker='MSFT')" in text  # the agent's step, in the live status box
    assert any("trace 0123456789abcdef" in c.value for c in at.caption)


def test_ask_page_sends_answered_turns_and_shows_the_rewrite(monkeypatch):
    calls = []

    def stream(self, q, mode="auto", history=None):
        calls.append((q, history))
        if q.startswith("And"):
            standalone = "What was Apple's revenue?"
            return iter([{"event": "rewrite", "data": {"question": standalone, "by": "llm"}},
                         {"event": "done", "data": {**DONE, "standalone_question": standalone}}])
        if q == "broken":
            return iter([{"event": "error", "data": {"message": "Internal error", "code": "internal_error"}}])
        if q.startswith("Unknown"):
            return iter([{"event": "done", "data": {**DONE, "answer": "I don't know.", "refused_by": "llm"}}])
        return iter([{"event": k, "data": d} for k, d in EVENTS])

    monkeypatch.setattr(Client, "stream", stream)
    monkeypatch.setattr(Client, "ready", lambda self: None)
    at = AppTest.from_file(str(UI / "ask_page.py"), default_timeout=30).run()
    for q in ("What was Microsoft's revenue?", "broken", "And Apple's?", "And in 2023?", "Unknown metric?", "And?"):
        at.chat_input[0].set_value(q).run()
    assert not at.exception
    first = {"question": "What was Microsoft's revenue?", "answer": DONE["answer"]}
    assert calls[0][1] == [] and calls[1][1] == [first] and calls[2][1] == [first]  # the failed turn isn't sent
    # a follow-up goes into the history as it was answered: its standalone question
    assert calls[3][1][-1] == {"question": "What was Apple's revenue?", "answer": DONE["answer"]}
    # a refusal is still context: the user's question says what the conversation is about
    assert calls[5][1][-1] == {"question": "Unknown metric?", "answer": "I don't know."}
    assert any("Answering: *What was Apple's revenue?*" in c.value for c in at.caption)


def test_ask_page_shows_api_errors(monkeypatch):
    def refuse(self, q, mode="auto", history=None):
        raise APIError(429, "rate limit: 3 requests/minute", "17")
        yield

    monkeypatch.setattr(Client, "stream", refuse)
    monkeypatch.setattr(Client, "ready", lambda self: None)
    at = AppTest.from_file(str(UI / "ask_page.py"), default_timeout=30).run()
    at.chat_input[0].set_value("anything").run()
    assert "Retry in 17 s" in at.error[0].value and at.warning  # and the sidebar says the API isn't ready


def test_ops_page_renders_from_traces():
    for i in range(25):
        write(trace(f"{i:016x}", "2026-12-0" + str(1 + i % 3), 1500 + 10 * i, ttft_ms=300))
    at = AppTest.from_file(str(UI / "ops_page.py"), default_timeout=30).run()
    assert not at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["Latency p50 / p95"].endswith("s") and labels["Errors"] == "0.0%"
    assert labels["Cache hits"] == "0%"


def test_ops_page_without_traces():
    at = AppTest.from_file(str(UI / "ops_page.py"), default_timeout=30).run()
    assert not at.exception and "No traces yet" in at.info[0].value


def test_sign_in_gate_and_pages_by_role(fake_api, monkeypatch):
    from ledgerlens.ui import session

    monkeypatch.setattr(config, "UI_AUTH", "google")
    at = AppTest.from_file(str(UI / "app.py"), default_timeout=30).run()  # signed out: only the sign-in page
    assert not at.exception and at.button[0].label == "Sign in with Google" and not at.chat_input

    seen = {}
    monkeypatch.setattr(session, "signed_in", lambda: "ada@example.com")
    monkeypatch.setattr(Client, "__init__", lambda self, key, *a, email=None, **kw: seen.update(key=key, email=email))
    monkeypatch.setattr(config, "UI_API_KEY", "ui-key")
    at = AppTest.from_file(str(UI / "ask_page.py"), default_timeout=30).run()
    assert not at.exception and seen == {"key": "ui-key", "email": "ada@example.com"}  # acts for the account
    assert any("Signed in as ada@example.com" in c.value for c in at.caption) and not at.selectbox  # no demo keys

    assert not session.is_admin()  # Operations shows every user's questions: admins only
    monkeypatch.setattr(config, "ADMIN_EMAILS", {"ada@example.com"})
    assert session.is_admin()
