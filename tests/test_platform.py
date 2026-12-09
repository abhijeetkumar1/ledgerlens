"""Circuit breakers, limits, cache, access helpers, traces and the OTel export. No network."""
import json
import time

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ledgerlens import config
from ledgerlens.platform import resilience, telemetry
from ledgerlens.platform.access import User, denied, load_users, violations
from ledgerlens.platform.cache import ExactCache, normalize
from ledgerlens.platform.limits import SpendLimiter, TokenBucket
from ledgerlens.platform.resilience import CircuitBreaker
from ledgerlens.platform.trace import Trace
from ledgerlens.retrieval.retriever import Retriever


def test_breaker_opens_falls_back_and_recovers():
    b, calls = CircuitBreaker("x", threshold=2, cooldown_s=0.05), []

    def fail(v):
        calls.append(v)
        raise RuntimeError("down")
    resilience.start_request()
    assert b.call(fail, lambda v: f"fb{v}", 1) == ("fb1", True)
    assert b.call(fail, lambda v: f"fb{v}", 2) == ("fb2", True) and b.state == "open"
    assert b.call(fail, lambda v: f"fb{v}", 3) == ("fb3", True) and calls == [1, 2]  # open: not even tried
    assert resilience.current() == ["x"]
    time.sleep(0.06)
    assert b.state == "half_open"
    b.call(fail, lambda v: None, 4)
    assert b.state == "open" and calls == [1, 2, 4]  # a failed trial re-opens at once
    time.sleep(0.06)
    assert b.call(lambda v: v * 2, lambda v: None, 5) == (10, False) and b.state == "closed"


def test_token_bucket_burst_then_retry_after():
    b = TokenBucket(rate=1.0, capacity=3)
    assert [b.take() == 0 for _ in range(4)] == [True, True, True, False]
    assert 0 < b.take() <= 1.0


def test_spend_limiter_reserves_the_estimate_and_settles_the_actual():
    s = SpendLimiter()
    assert s.reserve("u", 0.01, 0.006) and not s.reserve("u", 0.01, 0.006)  # the second would exceed the limit
    s.settle("u", 0.006, 0.001)
    assert s.today("u") == pytest.approx(0.001) and s.reserve("u", 0.01, 0.006)


def test_cache_normalizes_and_isolates_scope_and_version():
    assert normalize("What was Apple’s revenue in FY2025?") == normalize("what was apple's revenue in fiscal year 2025")
    c = ExactCache("v1")
    c.put("Apple revenue in FY2025?", ("*",), {"a": 1})
    assert c.get("apple revenue in fiscal 2025", ("*",)) == {"a": 1}
    assert c.get("apple revenue in fiscal 2025", ("AAPL",)) is None      # another scope
    assert ExactCache("v2").get("apple revenue in fiscal 2025", ("*",)) is None
    assert c.get("apple revenue in fiscal 2024", ("*",)) is None          # numbers are not normalized away


def test_cache_ttl_and_lru():
    c = ExactCache("v", max_items=2, ttl_s=0.05)
    for q in ("a", "b", "c"):
        c.put(q, ("*",), q)
    assert c.get("a", ("*",)) is None and c.get("c", ("*",)) == "c"
    time.sleep(0.06)
    assert c.get("c", ("*",)) is None


def test_users_and_filters(tmp_path):
    p = tmp_path / "users.json"
    p.write_text(json.dumps([{"api_key": "k1", "id": "aapl", "tickers": ["aapl"]}, {"api_key": "k2", "id": "all"}]))
    users = load_users(p)
    aapl, everyone = users["k1"], users["k2"]
    assert aapl.tickers == ("AAPL",) and everyone.tickers is None and everyone.scope() == ("*",)
    assert denied(["AAPL", "MSFT", None], aapl) == ["MSFT"] and denied(["MSFT"], everyone) == []
    assert violations([{"id": "x", "meta": {"ticker": "MSFT"}}], aapl) == ["x"]
    sub = {"ticker": None, "filing_years": [2025]}
    assert Retriever.plan_filter(sub) == {"fiscal_year": [2025]}
    assert Retriever.plan_filter(sub, {"AAPL", "TSLA"}) == {"ticker": ["AAPL", "TSLA"], "fiscal_year": [2025]}
    assert Retriever.plan_filter({"ticker": "MSFT", "filing_years": []}, {"AAPL"}) == {"ticker": []}


def test_production_refuses_demo_settings(tmp_path, monkeypatch):
    for k, v in {"ENV": "production", "USERS_FILE": "", "QDRANT_URL": "http://qdrant:6333", "QDRANT_API_KEY": "",
                 "GUARDRAIL_ON_FAIL": "warn", "UI_API_KEY": ""}.items():
        monkeypatch.setattr(config, k, v)
    api = config.production_problems("api")
    assert len(api) == 3 and "USERS_FILE is not set" in api[0]
    assert config.production_problems("ui") == ["UI_API_KEY is not set (the UI would offer the public demo keys)"]

    monkeypatch.setattr(config, "USERS_FILE", str(config.ROOT / "users.example.json"))
    assert "public demo keys" in config.production_problems("api")[0]
    p = tmp_path / "users.json"
    p.write_text(json.dumps([{"api_key": "demo-key-x", "id": "a"}, {"api_key": "short", "id": "b"}]))
    monkeypatch.setattr(config, "USERS_FILE", str(p))
    assert {"USERS_FILE contains demo keys (demo-key-*)", "USERS_FILE has an api_key shorter than 24 characters"} \
        <= set(config.production_problems("api"))

    p.write_text(json.dumps([{"api_key": "k" * 32, "id": "a"}]))
    for k, v in {"QDRANT_API_KEY": "q", "GUARDRAIL_ON_FAIL": "withhold", "UI_API_KEY": "u" * 32}.items():
        monkeypatch.setattr(config, k, v)
    assert config.production_problems("api") == [] and config.production_problems("ui") == []
    monkeypatch.setattr(config, "UI_API_KEY", "demo-key-all")
    assert config.production_problems("ui") == ["UI_API_KEY is a demo key"]
    monkeypatch.setattr(config, "ENV", "dev")  # outside production nothing is enforced
    monkeypatch.setattr(config, "USERS_FILE", "")
    assert config.production_problems("api") == []


def test_trace_records_spans_and_errors():
    tr = Trace("t", q="x")
    with tr.span("a") as sp:
        sp["n"] = 1
    with pytest.raises(ValueError), tr.span("b"):
        raise ValueError("boom")
    rec = tr.record()
    assert [s["name"] for s in rec["spans"]] == ["a", "b"] and rec["spans"][0]["attrs"] == {"n": 1}
    assert rec["spans"][1]["attrs"]["error"] == "ValueError: boom" and tr.seconds("a") >= 0


def test_otel_export_rebuilds_the_tree_and_redacts(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "_tracer", provider.get_tracer("test"))
    rec = {"trace_id": "t1", "name": "ask", "started_at": "2026-12-03T10:00:00.000+00:00", "duration_ms": 50.0,
           "attrs": {"question": "mail me at jane@x.com", "user": "u"},
           "spans": [{"name": "child", "start_ms": 2.0, "duration_ms": 1.0, "attrs": {"input_tokens": 5}},
                     {"name": "generate", "start_ms": 1.0, "duration_ms": 10.0, "attrs": {"model": "m"}}]}
    telemetry.export_trace(rec)
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"rag.request", "generate", "child"}
    assert spans["child"].parent.span_id == spans["generate"].context.span_id      # nested by time
    assert spans["generate"].parent.span_id == spans["rag.request"].context.span_id
    assert spans["rag.request"].attributes["question"] == "mail me at [EMAIL]"
    assert spans["child"].attributes["gen_ai.usage.input_tokens"] == 5
    assert spans["generate"].attributes["openinference.span.kind"] == "LLM"
    # the keys Phoenix's columns read
    assert spans["rag.request"].attributes["input.value"] == "mail me at [EMAIL]"
    assert spans["generate"].attributes["llm.model_name"] == "m"
    assert spans["child"].attributes["llm.token_count.prompt"] == 5
    assert spans["rag.request"].status.status_code.name == "OK"


def test_user_defaults():
    u = User("x")
    assert u.allows("ANY") and u.scope() == ("*",)


def test_rerank_score_cache_modes(tmp_path, monkeypatch):
    from ledgerlens.retrieval import rerank
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    calls = []

    class Model:
        def predict(self, pairs, batch_size):
            calls.append(len(pairs))
            return [float(len(t)) for _, t in pairs]

    monkeypatch.setattr(rerank, "_model", lambda name: Model())
    monkeypatch.setenv("RERANK_CACHE", "off")
    assert rerank.rerank_scores("q", ["a", "bbb"]) == [1.0, 3.0] and not (tmp_path / "rerank").exists()
    monkeypatch.setenv("RERANK_CACHE", "on")
    rerank.rerank_scores("q", ["a", "bbb"])
    assert rerank.rerank_scores("q", ["a", "bbb"]) == [1.0, 3.0] and calls == [2, 2]  # 2nd "on" call: from disk
    monkeypatch.setenv("RERANK_CACHE", "strict")
    assert rerank.rerank_scores("q", ["a", "bbb"]) == [1.0, 3.0]
    with pytest.raises(rerank.RerankCacheMiss):
        rerank.rerank_scores("q", ["other"])
