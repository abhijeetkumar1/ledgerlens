"""The production request path: the answer pipeline behind every guardrail and platform layer.
The CLI's `ask` uses it now; the API (migration step 5) will call the same `Service.ask`.

    question ─► input checks ─► exact cache ─► pipeline (resilient: plan, access, scoped retrieval, scan, floor,
    (per user:  length, PII     (scope +       spend check, generate, output checks)
     rate limit redaction,      version key)        │
     in the API) moderation                         ▼
                                       cache store (clean answers only) ─► trace: JSONL + OTel + Prometheus metrics

The question is PII-redacted before it is traced, cached or (PII_TO_LLM=redact) sent to the LLM. A request ends in a
Response either way: answered, refused (with a code and the HTTP status the API will use) or failed (internal_error).
"""
import time
from dataclasses import asdict, dataclass, field

from ledgerlens import config
from ledgerlens.answer.pipeline import Answer, Pipeline
from ledgerlens.guardrails import Refusal
from ledgerlens.guardrails.input import check_input
from ledgerlens.guardrails.pii import redact
from ledgerlens.platform import resilience, telemetry
from ledgerlens.platform import trace as traces
from ledgerlens.platform.access import LOCAL, User
from ledgerlens.platform.cache import ExactCache
from ledgerlens.platform.limits import RateLimiter, SpendLimiter
from ledgerlens.platform.resilience import BREAKERS
from ledgerlens.query.planner import PROMPT_VERSION

# Answer.refused_by -> (refusal code, HTTP status). Router and generator refusals are ordinary answers (200).
REFUSAL_HTTP = {"access": ("access_denied", 403), "access_violation": ("access_violation", 403)}


@dataclass
class Settings:
    moderation: bool = config.MODERATION
    pii_to_llm: str = config.PII_TO_LLM
    cache: bool = True
    write_traces: bool = True  # JSONL under data/traces
    otel: bool = True          # export spans (Phoenix if reachable, plus data/otel/spans.jsonl)


@dataclass
class Response:
    trace_id: str
    answer: str
    sources: list[dict] = field(default_factory=list)  # numbered as cited
    checks: dict | None = None
    refused_by: str | None = None  # router:<route> | access | relevance_floor | llm | input/limit codes
    code: str | None = None  # set for refusals and errors that aren't answers: too_long, moderation, ...
    http: int = 200
    cache: str = "miss"  # hit | miss | off
    degraded: list[str] = field(default_factory=list)
    pii_redacted: list[str] = field(default_factory=list)
    plan: dict | None = None
    route: str | None = None  # pipeline | agent: what answered
    route_reason: str = ""
    agent: dict | None = None  # agent runs: stop_reason, steps, tool calls, cost...
    cost_usd: float = 0.0
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def source(n: int, h: dict) -> dict:
    m = h["meta"]
    return {"n": n, "id": h["id"], "ticker": m["ticker"], "fiscal_year": m["fiscal_year"], "item": m["item"],
            "section": m.get("section", ""), "url": m.get("url", ""), "score": round(float(h.get("score", 0.0)), 3)}


class Service:
    def __init__(self, pipeline: Pipeline, settings: Settings | None = None, users: dict[str, User] | None = None):
        self.pipeline, self.s, self.users = pipeline, settings or Settings(), users or {}
        self.cache = ExactCache(self.version)
        self.rate, self.spend = RateLimiter(), SpendLimiter()
        if self.s.otel:
            telemetry.setup_otel()

    @property
    def version(self) -> str:
        """Part of every cache key: change any of these and old answers stop being served."""
        p = self.pipeline
        llm = "stub" if p.llm.stub else f"{p.planner.llm.model}+{p.llm.model}"
        n_filings = sum(len(c.years) for c in p.planner.catalog.companies)
        return (f"{p.retriever.index}|{p.retriever.embedder.model}|{p.retriever.rerank_model}|{llm}|"
                f"plan-{PROMPT_VERSION}|k{p.k}|filings{n_filings}")

    def user(self, api_key: str | None) -> User | None:
        return self.users.get(api_key or "")

    def admit(self, user: User) -> float:
        """0.0, or the seconds to wait (rate limited). The API calls it before any work, to answer 429."""
        return self.rate.check(user.id, user.rpm)

    def ask(self, question: str, user: User = LOCAL, mode: str = "auto", on_event=None) -> Response:
        """mode: auto (the router decides) | pipeline | agent. on_event(dict): agent progress, for streaming."""
        t0 = time.perf_counter()
        resilience.start_request()
        tr = traces.Trace("ask", user=user.id, scope=",".join(user.scope()), version=self.version, mode=mode)
        cache_scope = (*user.scope(), f"mode={mode}")  # a forced route is a different answer
        reserved: list[float] = []  # the spend check's estimate, settled against the actual generation cost
        generation_cost = 0.0
        resp = Response(trace_id=tr.id, answer="")
        try:
            with tr.span("input_checks") as sp:
                moderation = self.s.moderation and not self.pipeline.llm.stub
                inp = check_input(question, moderation)
                sp.update(chars=len(question), pii=inp.pii, moderation=inp.moderation)
            tr.set(question=inp.redacted)
            resp.pii_redacted = inp.pii
            if self.s.cache:
                with tr.span("cache_lookup") as sp:
                    hit = self.cache.get(inp.redacted, cache_scope)
                    sp["result"] = "hit" if hit else "miss"
                if hit:
                    resp = Response(**{**hit, "trace_id": tr.id, "cache": "hit", "cost_usd": 0.0,
                                       "pii_redacted": inp.pii})
                    tr.set(outcome="answered", cached_from=hit["trace_id"])
                    return resp
            else:
                resp.cache = "off"

            def spend_check(est: float) -> None:
                """Reserve an upper bound before the LLM work (one generation, or the agent's whole budget)."""
                with tr.span("spend_check") as sp:
                    sp["estimated_cost_usd"] = round(est, 6)
                    if not self.spend.reserve(user.id, user.daily_usd, est):
                        sp["blocked"] = True
                        raise Refusal("spend_limit",
                                      f"Daily usage limit reached (${user.daily_usd:.2f}). Try again tomorrow.", 429)
                    reserved.append(est)

            a = self.pipeline.ask(inp.for_llm(self.s.pii_to_llm), tr, user, spend_check, mode, on_event)
            generation_cost = ((a.generation.cost_usd or 0.0) if a.generation else 0.0) + a.agent_cost_usd
            resp = self._response(tr, a, resp)
            if self.s.cache and self._cacheable(a):
                self.cache.put(inp.redacted, cache_scope, {k: v for k, v in resp.to_dict().items()
                                                            if k not in ("latency_ms", "cache", "pii_redacted")})
            tr.set(outcome=f"refused:{a.refused_by}" if a.refused else "answered", answer=redact(a.text)[0],
                   refused_by=a.refused_by, checks_passed=(a.checks or {}).get("passed"),
                   guardrails={**self._guardrail_labels(a), **({"pii_input": "redacted"} if inp.pii else {})})
            return resp
        except Refusal as r:
            tr.set(outcome=f"refused:{r.code}", refused_by=r.code, guardrails={r.code: "refused"})
            resp.answer, resp.refused_by, resp.code, resp.http = r.message, r.code, r.code, r.http
            return resp
        except Exception as e:  # noqa: BLE001 -- the caller gets a clean error, the trace gets the details
            tr.set(outcome="error", error=f"{type(e).__name__}: {str(e)[:300]}")
            resp.answer, resp.code, resp.http = "Internal error", "internal_error", 500
            return resp
        finally:
            if reserved:
                self.spend.settle(user.id, reserved[0], generation_cost)
            resp.degraded = resilience.current()
            resp.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            tr.set(degraded=resp.degraded, cache=resp.cache, cost_usd=round(resp.cost_usd, 6),
                   route=resp.route)
            record = tr.record()
            if self.s.write_traces:
                traces.write(record)
            telemetry.export_trace(record)
            telemetry.record_metrics(record)

    def _response(self, tr: traces.Trace, a: Answer, resp: Response) -> Response:
        code, http = REFUSAL_HTTP.get(a.refused_by or "", (None, 200))
        resp.answer, resp.refused_by, resp.code, resp.http = a.text, a.refused_by, code, http
        resp.sources = [source(n, h) for n, h in enumerate(a.hits, 1)]
        resp.checks = {**a.checks, "quarantined": [h["id"] for h in a.quarantined]} if a.checks else None
        resp.plan = {"route": a.plan.route, "planner": a.plan.planner, "overrides": a.plan.overrides,
                     "sub_questions": a.plan.sub_questions}
        resp.cost_usd = a.cost_usd
        resp.route, resp.route_reason, resp.agent = a.route, a.route_reason, a.agent
        return resp

    @staticmethod
    def _cacheable(a: Answer) -> bool:
        """Only clean answers: caching a bad or degraded one turns a one-off failure into a persistent one."""
        return not a.refused and not a.degraded and bool(a.checks and a.checks["passed"])

    @staticmethod
    def _guardrail_labels(a: Answer) -> dict[str, str]:
        out = {}
        if a.checks:
            out["output"] = "passed" if a.checks["passed"] else "failed"
        if a.quarantined:
            out["injection"] = "quarantined"
        if a.refused_by in ("access", "relevance_floor"):
            out[a.refused_by] = "refused"
        return out

    def health(self) -> dict:
        p = self.pipeline
        return {"index": p.retriever.index, "chunks": len(p.retriever.rows), "llm_provider": p.llm.provider,
                "tickers": p.planner.catalog.tickers, "breakers": {k: b.status() for k, b in BREAKERS.items()},
                "cache_items": len(self.cache), "users": len(self.users), "version": self.version}
