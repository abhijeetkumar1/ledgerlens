"""The service end to end on the fake workspace: cache, access, PII, input refusals, fallbacks, spend limit, traces.
Stub LLM or a fake OpenAI client: no network."""
import json
from datetime import date
from types import SimpleNamespace

import pytest
from conftest import retriever

from ledgerlens import config
from ledgerlens import llm as llm_mod
from ledgerlens.answer.pipeline import Pipeline
from ledgerlens.llm import LLM
from ledgerlens.platform.access import User
from ledgerlens.platform.trace import load_traces
from ledgerlens.query.companies import Catalog
from ledgerlens.query.planner import Planner
from ledgerlens.service import Service, Settings


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


def service(ws, tmp_path, provider="stub", **settings) -> Service:
    llm = LLM("gpt-4o-mini", provider, cache_dir=tmp_path / "llm")
    planner = Planner(Catalog.from_workspace(ws), llm, today=date(2026, 10, 1))
    pipe = Pipeline(retriever(ws, tmp_path), planner, llm, k=4, resilient=True, max_output_tokens=300)
    return Service(pipe, Settings(otel=False, **({"moderation": False} | settings)))


class FakeOpenAI:
    """chat.completions: a cited answer for plain chat; invalid JSON for the planner (-> its fallback)."""
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if self.fail or "response_format" in kw:
            raise ConnectionError("API down")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Total revenue was 9,876 [1]."))],
                               usage=SimpleNamespace(prompt_tokens=900, completion_tokens=12))


def test_answer_then_exact_cache_hit(ws, tmp_path):
    svc = service(ws, tmp_path)
    r1 = svc.ask("What was WIDG total revenue?")
    assert r1.http == 200 and r1.cache == "miss" and r1.checks["passed"] and r1.sources[0]["ticker"] == "WIDG"
    r2 = svc.ask("what was widg total revenue")
    assert r2.cache == "hit" and r2.answer == r1.answer and r2.trace_id != r1.trace_id
    recs = load_traces("ask")
    assert [t["attrs"]["cache"] for t in recs] == ["miss", "hit"] and recs[1]["attrs"]["cached_from"] == r1.trace_id


def test_access_is_refused_for_named_companies_and_prefiltered_otherwise(ws, tmp_path):
    svc, acme = service(ws, tmp_path), User("acme-only", ("ACME",))
    r = svc.ask("What was WIDG total revenue?", acme)
    assert (r.code, r.http, r.refused_by, r.sources) == ("access_denied", 403, "access", [])
    r = svc.ask("What was total revenue?", acme)  # no company named: retrieval is limited to ACME
    assert r.sources and {s["ticker"] for s in r.sources} == {"ACME"}


def test_cache_does_not_cross_scopes(ws, tmp_path):
    svc = service(ws, tmp_path)
    svc.ask("What was total revenue?")
    assert svc.ask("What was total revenue?", User("acme-only", ("ACME",))).cache == "miss"


def test_pii_is_redacted_before_tracing_caching_and_the_llm(ws, tmp_path):
    svc = service(ws, tmp_path)
    r = svc.ask("What was WIDG total revenue? My SSN is 123-45-6789")
    assert r.pii_redacted == ["SSN"]
    raw = "".join(p.read_text() for p in (config.DATA_DIR / "traces").glob("*.jsonl"))
    assert "123-45-6789" not in raw and "[SSN]" in raw
    assert all("123-45-6789" not in s["question"] for s in r.plan["sub_questions"])


def test_input_refusals_are_traced(ws, tmp_path):
    r = service(ws, tmp_path).ask("x" * 2000)
    assert (r.code, r.http) == ("too_long", 422)
    assert load_traces("ask")[-1]["attrs"]["outcome"] == "refused:too_long"


def test_llm_outage_degrades_to_rule_plan_and_extractive_answer(ws, tmp_path, monkeypatch):
    monkeypatch.setitem(llm_mod._clients, "openai", FakeOpenAI(fail=True))
    svc = service(ws, tmp_path, provider="openai")
    r = svc.ask("What was WIDG total revenue?")
    assert r.http == 200 and r.degraded == ["plan", "generate"] and r.plan["planner"] == "rules"
    assert r.answer.startswith("(Generated answer unavailable") and r.sources
    assert svc.ask("What was WIDG total revenue?").cache == "miss"  # degraded answers are never cached


def test_spend_limit_reserves_before_the_call_and_settles_after(ws, tmp_path, monkeypatch):
    client = FakeOpenAI()
    monkeypatch.setitem(llm_mod._clients, "openai", client)
    svc = service(ws, tmp_path, provider="openai", cache=False)
    rich = User("rich", daily_usd=1.0)
    r = svc.ask("What was WIDG total revenue?", rich)
    assert r.answer == "Total revenue was 9,876 [1]." and client.calls[-1]["max_tokens"] == 300
    assert svc.spend.today("rich") == pytest.approx((900 * 0.15 + 12 * 0.60) / 1e6)  # the actual, not the estimate
    def answer_calls():
        return sum("response_format" not in c for c in client.calls)  # the planner's calls carry a schema
    n = answer_calls()
    poor = User("poor", daily_usd=0.0)
    r = svc.ask("What was WIDG total revenue?", poor)
    assert (r.code, r.http) == ("spend_limit", 429) and answer_calls() == n  # refused before the chat call
    assert svc.spend.today("poor") == 0.0


def test_internal_errors_become_a_clean_500(ws, tmp_path, monkeypatch):
    svc = service(ws, tmp_path)
    monkeypatch.setattr(svc.pipeline, "ask", lambda *a, **k: 1 / 0)
    r = svc.ask("What was WIDG total revenue?")
    assert (r.code, r.http, r.answer) == ("internal_error", 500, "Internal error")
    assert "ZeroDivisionError" in json.dumps(load_traces("ask")[-1]["attrs"])


def test_health(ws, tmp_path):
    h = service(ws, tmp_path).health()
    assert h["tickers"] == ["ACME", "WIDG"] and h["breakers"]["generate"]["state"] == "closed"


def test_total_daily_cap_refuses_everyone_once_reached(ws, tmp_path, monkeypatch):
    monkeypatch.setitem(llm_mod._clients, "openai", FakeOpenAI())
    svc = service(ws, tmp_path, provider="openai", cache=False)
    svc.spend.total_usd = 1e-9  # below one answer's estimate: many accounts can't add up past it
    r = svc.ask("What was WIDG total revenue?", User("a", daily_usd=1.0))
    assert (r.code, r.http) == ("spend_limit_total", 429) and "service" in r.answer
    assert svc.spend.today("a") == 0.0


WIDG_TURN = [{"question": "What was WIDG total revenue?", "answer": "Total revenue was 9,876 [1]."}]


class RewritingOpenAI(FakeOpenAI):
    """The follow-up rewrite returns `standalone`; the planner's structured call fails (-> rules); chat answers."""
    def __init__(self, standalone: str):
        super().__init__()
        self.standalone = standalone

    def _create(self, **kw):
        if kw.get("response_format", {}).get("json_schema", {}).get("name") == "standalone_question":
            self.calls.append(kw)
            content = json.dumps({"reason": "follow-up", "standalone": self.standalone})
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                                   usage=SimpleNamespace(prompt_tokens=300, completion_tokens=20))
        return super()._create(**kw)


def test_follow_up_is_answered_as_its_standalone_question(ws, tmp_path, monkeypatch):
    monkeypatch.setitem(llm_mod._clients, "openai", RewritingOpenAI("What was ACME total revenue?"))
    svc, events = service(ws, tmp_path, provider="openai"), []
    r = svc.ask("And ACME's?", history=WIDG_TURN, emit=lambda k, d: events.append((k, d)))
    assert r.standalone_question == "What was ACME total revenue?" and r.sources[0]["ticker"] == "ACME"
    assert events[1] == ("rewrite", {"question": "What was ACME total revenue?", "by": "llm"})
    t = load_traces("ask")[-1]
    assert t["attrs"]["question"] == r.standalone_question and t["attrs"]["original_question"] == "And ACME's?"
    span = next(s for s in t["spans"] if s["name"] == "rewrite")
    assert span["attrs"]["by"] == "llm" and r.cost_usd >= span["attrs"]["cost_usd"] > 0  # its cost is counted


def test_follow_up_without_history_or_need_is_not_rewritten(ws, tmp_path):
    svc = service(ws, tmp_path)
    assert svc.ask("And ACME's?").standalone_question is None  # no conversation: answered as asked
    r = svc.ask("What was ACME total revenue?", history=WIDG_TURN)  # names a company, refers to nothing
    assert r.standalone_question is None
    assert next(s for s in load_traces("ask")[-1]["spans"] if s["name"] == "rewrite")["attrs"]["by"] == "skipped"


def test_follow_up_cache_key_is_the_standalone_question(ws, tmp_path):
    svc = service(ws, tmp_path)  # stub: the rule rewrite
    r1 = svc.ask("And what about ACME?", history=WIDG_TURN)
    assert r1.standalone_question == "And what about ACME? (follow-up to: What was WIDG total revenue?)"
    r2 = svc.ask("And what about ACME?", history=WIDG_TURN)
    assert r2.cache == "hit" and r2.standalone_question == r1.standalone_question
    assert svc.ask("And what about ACME?").cache == "miss"  # without the conversation it is another question


def test_rewrite_outage_falls_back_to_rules(ws, tmp_path, monkeypatch):
    monkeypatch.setitem(llm_mod._clients, "openai", FakeOpenAI())  # every structured call fails
    r = service(ws, tmp_path, provider="openai").ask("What about ACME?", history=WIDG_TURN)
    assert r.http == 200 and "rewrite" in r.degraded and "(follow-up to:" in r.standalone_question


def test_history_is_pii_redacted_before_the_rewriter(ws, tmp_path, monkeypatch):
    client = RewritingOpenAI("What was ACME total revenue?")
    monkeypatch.setitem(llm_mod._clients, "openai", client)
    service(ws, tmp_path, provider="openai").ask(
        "And ACME's?", history=[{"question": "WIDG revenue? mail me at jane@example.com", "answer": "9,876 [1]"}])
    assert "jane@example.com" not in json.dumps(client.calls[0]["messages"])
