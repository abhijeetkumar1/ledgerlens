"""The API and the streaming service on the fake workspace: auth, limits, SSE event order in both guardrail modes,
withholding, client disconnects, moderation in parallel with planning, feedback, metrics, online-eval sampling.
Stub LLM or a fake (streaming) OpenAI client: no network."""
import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_service import service

from ledgerlens import config
from ledgerlens import llm as llm_mod
from ledgerlens import service as service_mod
from ledgerlens.api.app import create_app
from ledgerlens.evaluation import online
from ledgerlens.platform.access import User
from ledgerlens.platform.trace import load_traces
from ledgerlens.service import WITHHELD

USERS = {"k-all": User("all", rpm=1000), "k-acme": User("acme", ("ACME",), rpm=1000), "k-slow": User("slow", rpm=1)}


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


class FakeStream:
    def __init__(self, text: str):
        self.pieces = [w + " " for w in text.split()]
        self.sent, self.closed = 0, False

    def __iter__(self):
        for p in self.pieces:
            time.sleep(0.002)  # a model's pace: the client can leave mid-answer
            self.sent += 1
            yield SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=SimpleNamespace(content=p))])
        yield SimpleNamespace(usage=SimpleNamespace(prompt_tokens=900, completion_tokens=len(self.pieces)), choices=[])

    def close(self):
        self.closed = True


class FakeOpenAI:
    """Streams `answer` word by word; the planner's JSON calls fail (-> rule plan)."""
    def __init__(self, answer: str):
        self.answer, self.streams, self.chat_calls = answer, [], 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        if "response_format" in kw:
            time.sleep(0.15)  # the planner's round trip
            raise ConnectionError("no planner here")
        self.chat_calls += 1
        if not kw.get("stream"):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.answer))],
                                   usage=SimpleNamespace(prompt_tokens=900, completion_tokens=12))
        self.streams.append(FakeStream(self.answer))
        return self.streams[-1]


def client_for(svc) -> TestClient:
    svc.users = USERS
    c = TestClient(create_app(lambda: svc))
    c.__enter__()
    for _ in range(200):
        if c.get("/ready").status_code == 200:
            return c
        time.sleep(0.01)
    raise AssertionError("never ready")


def sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        lines = dict(ln.split(": ", 1) for ln in block.split("\n") if ": " in ln and not ln.startswith(":"))
        if "event" in lines:
            out.append((lines["event"], json.loads(lines["data"])))
    return out


def kinds(events) -> list[str]:
    out = []
    for k, _ in events:
        if not (out and out[-1] == k == "token"):
            out.append(k)
    return out


def test_ready_reports_a_startup_that_exits():
    def no_index():  # what the retriever raises while the index is empty or being ingested
        raise SystemExit("no filings in /data: run `ledgerlens ingest TICKER ...` first")

    with TestClient(create_app(no_index)) as c:
        for _ in range(200):
            if c.get("/ready").json()["detail"] != "starting up":
                break
            time.sleep(0.01)
        r = c.get("/ready")
        assert r.status_code == 503 and r.json()["detail"].startswith("SystemExit: no filings")


def test_health_ready_auth_and_validation(ws, tmp_path):
    gate = threading.Event()
    svc = service(ws, tmp_path)
    svc.users = USERS

    def slow_start():
        gate.wait(5)
        return svc

    with TestClient(create_app(slow_start)) as c:
        assert c.get("/health").json() == {"status": "ok"}
        assert c.get("/ready").status_code == 503  # still loading: a load balancer keeps traffic away
        gate.set()
        for _ in range(200):
            if c.get("/ready").status_code == 200:
                break
            time.sleep(0.01)
        assert c.get("/ready").json()["tickers"] == ["ACME", "WIDG"]
        assert c.post("/ask", json={"question": "What was WIDG revenue?"}).status_code == 401
        h = {"X-API-Key": "k-all"}
        assert c.post("/ask", json={"question": "hi"}, headers=h).status_code == 422
        assert c.post("/ask", json={"question": "What was WIDG revenue?", "mode": "magic"}, headers=h).status_code == 422


def test_ask_json_access_and_rate_limit(ws, tmp_path):
    c = client_for(service(ws, tmp_path))
    r = c.post("/ask", json={"question": "What was WIDG total revenue?"}, headers={"X-API-Key": "k-all"})
    assert r.status_code == 200 and r.json()["sources"][0]["ticker"] == "WIDG" and r.json()["checks"]["passed"]
    r = c.post("/ask", json={"question": "What was WIDG total revenue?"}, headers={"X-API-Key": "k-acme"})
    assert r.status_code == 403 and r.json()["code"] == "access_denied"
    slow = {"X-API-Key": "k-slow"}
    assert c.post("/ask", json={"question": "What was ACME total revenue?"}, headers=slow).status_code == 200
    r = c.post("/ask", json={"question": "What was ACME total revenue?"}, headers=slow)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1


def test_stream_event_order_post_mode(ws, tmp_path):
    c = client_for(service(ws, tmp_path))
    ev = sse(c.post("/ask/stream", json={"question": "What was WIDG total revenue?"},
                    headers={"X-API-Key": "k-all"}).text)
    assert kinds(ev) == ["meta", "route", "sources", "token", "checks", "done"]
    done = ev[-1][1]
    assert "".join(d["text"] for k, d in ev if k == "token") == done["answer"]
    assert ev[0][1]["trace_id"] == done["trace_id"] and done["sources"][0]["ticker"] == "WIDG"
    again = sse(c.post("/ask/stream", json={"question": "What was WIDG total revenue?"},
                       headers={"X-API-Key": "k-all"}).text)
    assert kinds(again) == ["meta", "sources", "token", "checks", "done"] and again[-1][1]["cache"] == "hit"


def test_history_rewrites_follow_ups_in_both_endpoints(ws, tmp_path):
    c, h = client_for(service(ws, tmp_path)), {"X-API-Key": "k-all"}
    turn = {"question": "What was WIDG total revenue?", "answer": "Total revenue was 9,876 [1]."}
    body = {"question": "And what about ACME?", "history": [turn]}
    r = c.post("/ask", json=body, headers=h).json()
    assert r["standalone_question"].startswith("And what about ACME? (follow-up to:")
    ev = sse(c.post("/ask/stream", json=body, headers=h).text)
    assert kinds(ev)[:2] == ["meta", "rewrite"] and ev[-1][1]["standalone_question"] == r["standalone_question"]
    assert c.post("/ask", json={**body, "history": [turn] * 21}, headers=h).status_code == 422  # bounded
    assert c.post("/ask", json={**body, "history": [{"answer": "x"}]}, headers=h).status_code == 422


def test_stream_refusal_is_an_error_event(ws, tmp_path):
    c = client_for(service(ws, tmp_path))
    r = c.post("/ask/stream", json={"question": "What was WIDG total revenue?"}, headers={"X-API-Key": "k-acme"})
    ev = sse(r.text)
    assert r.status_code == 200 and ev[-1][0] == "error" and ev[-1][1]["http"] == 403


def test_real_tokens_stream_and_buffer_mode_withholds_a_failed_answer(ws, tmp_path, monkeypatch):
    fake = FakeOpenAI("Total revenue was 5,555 million [1].")  # 5,555 is in no passage: the checks fail
    monkeypatch.setitem(llm_mod._clients, "openai", fake)
    post = service(ws, tmp_path, provider="openai", cache=False)
    ev = []
    post.ask("What was WIDG total revenue?", emit=lambda k, d: ev.append((k, d)))
    tokens = [d["text"] for k, d in ev if k == "token"]
    assert len(tokens) == 6 and ev[-1][0] == "checks" and not ev[-1][1]["passed"]  # streamed, THEN the verdict

    buf = service(ws, tmp_path, provider="openai", cache=False, guardrail_mode="buffer", on_fail="withhold")
    ev = []
    r = buf.ask("What was WIDG total revenue?", emit=lambda k, d: ev.append((k, d)))
    assert [d["text"] for k, d in ev if k == "token"] == [WITHHELD]  # the unchecked text never left the server
    assert r.answer == WITHHELD and r.code == "output_check_failed" and r.sources and ev[-1][1]["withheld"]


def test_client_disconnect_cancels_and_closes_the_openai_stream(ws, tmp_path, monkeypatch):
    fake = FakeOpenAI(" ".join(["word"] * 200) + " [1]")
    monkeypatch.setitem(llm_mod._clients, "openai", fake)
    svc = service(ws, tmp_path, provider="openai", cache=False)
    events = svc.stream("What was WIDG total revenue?")
    for ev in events:
        if ev["event"] == "token":
            break
    events.close()  # what the API does when the client goes away
    for _ in range(200):
        if (t := load_traces("ask")) and t[-1]["attrs"].get("outcome"):
            break
        time.sleep(0.01)
    assert t[-1]["attrs"]["outcome"] == "cancelled"
    assert fake.streams[0].closed and fake.streams[0].sent < 200  # stopped generating, nobody pays for the rest
    assert svc.spend.today("local") > 0  # cancelled spend is charged at the reservation, not dropped


def test_moderation_runs_in_parallel_and_blocks_generation(ws, tmp_path, monkeypatch):
    fake = FakeOpenAI("Total revenue was 9,876 [1].")
    monkeypatch.setitem(llm_mod._clients, "openai", fake)
    started = []

    def moderate(text):
        started.append(time.perf_counter())
        time.sleep(0.2)
        return {"flagged": "hurt" in text, "categories": [], "source": "fake"}

    monkeypatch.setattr(service_mod, "moderate", moderate)
    svc = service(ws, tmp_path, provider="openai", cache=False, moderation=True)
    r = svc.ask("WIDG total revenue, I want to hurt people")
    assert r.code == "moderation" and fake.chat_calls == 0  # refused before any answer was generated
    r = svc.ask("What was WIDG total revenue?")
    assert r.answer.startswith("Total revenue") and fake.chat_calls == 1
    spans = {s["name"]: s for s in load_traces("ask")[-1]["spans"]}
    # the 200 ms moderation call overlapped the 150 ms planner call: only the remainder was waited for
    assert spans["plan"]["duration_ms"] >= 150 and spans["moderation"]["duration_ms"] < 120
    assert spans["moderation"]["attrs"]["flagged"] is False


def test_feedback_metrics_and_online_eval_sample(ws, tmp_path):
    c = client_for(service(ws, tmp_path, online_eval_rate=1.0))
    h = {"X-API-Key": "k-all"}
    r = c.post("/ask", json={"question": "What was WIDG total revenue? mail me at jane@example.com"}, headers=h).json()
    q = [json.loads(x) for x in online.queue_path().read_text().splitlines()]
    assert len(q) == 1 and q[0]["trace_id"] == r["trace_id"] and "[EMAIL]" in q[0]["question"] and q[0]["passages"]
    assert c.post("/feedback", json={"trace_id": r["trace_id"], "rating": "down", "comment": "call 555-123-4567"},
                  headers=h).json() == {"ok": True}
    fb = json.loads((config.DATA_DIR / "feedback" / "feedback.jsonl").read_text())
    assert fb["rating"] == "down" and "555-123-4567" not in fb["comment"] and fb["user"] == "all"
    assert c.post("/feedback", json={"trace_id": "nope", "rating": "up"}, headers=h).status_code == 422
    m = c.get("/metrics").text
    assert 'rag_requests_total{outcome="answered",route="pipeline"}' in m and 'rag_feedback_total{rating="down"}' in m


def test_ui_key_acts_for_signed_in_accounts_with_their_own_limits(ws, tmp_path, monkeypatch):
    from ledgerlens.platform.accounts import Accounts

    monkeypatch.setattr(config, "ACCOUNT_RPM", 1)
    svc = service(ws, tmp_path)
    c = client_for(svc)
    svc.users = {**USERS, "k-ui": User("ui", rpm=1000, provisioner=True)}
    q = {"question": "What was WIDG total revenue?"}
    ada, bob = ({"X-API-Key": "k-ui", "X-User-Email": e} for e in ("ada@example.com", "bob@example.com"))
    assert c.post("/ask", json=q, headers=ada).status_code == 403  # accounts not enabled on this API
    svc.accounts = Accounts(tmp_path / "accounts.db")

    me = c.get("/me", headers=ada).json()
    assert me["email"] == "ada@example.com" and me["rpm"] == 1 and me["id"].startswith("acct-")
    assert c.post("/ask", json=q, headers=ada).status_code == 200
    assert c.post("/ask", json=q, headers=ada).status_code == 429  # ada's own limit (1/min), not the UI key's
    assert c.post("/ask", json=q, headers=bob).status_code == 200  # bob has his own bucket
    assert c.get("/me", headers={"X-API-Key": "k-ui"}).json()["id"] == "ui"  # no email: the key itself

    assert c.get("/me", headers={"X-API-Key": "k-all", "X-User-Email": "ada@example.com"}).status_code == 403
    assert c.get("/me", headers={"X-API-Key": "k-ui", "X-User-Email": "nope"}).status_code == 422
    svc.accounts.set("bob@example.com", status="disabled")
    r = c.post("/ask", json=q, headers=bob)
    assert r.status_code == 403 and "disabled" in r.json()["detail"]
