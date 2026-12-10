"""The production request path: the answer pipeline behind every guardrail and platform layer. The CLI's `ask` and
the API's /ask and /ask/stream all go through `Service.ask`.

    question ─► input checks ─► follow-up rewrite ─► exact cache ─► pipeline (resilient: plan, access, scoped retrieval, scan, floor,
    (per user:  length, PII     (+ last turns:      (scope +       [moderation verdict + spend check], generate, output checks)
     rate limit redaction)      standalone          version key)        │           ▲
     in the API)                question)                └──── moderation ──────────┘ (with planning, retrieval)
                                                                        ▼
                    cache store (clean answers only) ─► online-eval sample ─► trace: JSONL + OTel + Prometheus

Conversation memory: the client sends the last turns (`history`) and a follow-up ("and Microsoft's?") is rewritten into
a standalone question (query.followup); everything after that step sees only the standalone question, as if typed.
The question is PII-redacted before it is traced, cached or (PII_TO_LLM=redact) sent to the LLM; so is the history. A request ends in a
Response either way: answered, refused (with a code and the HTTP status the API will use) or failed (internal_error).

Streaming (`Service.stream`, the API's /ask/stream) runs `ask` in a worker thread and yields its events:
    meta ─► rewrite? ─► route ─► step* (agent) ─► sources ─► token* ─► checks ─► done | error
GUARDRAIL_MODE=post streams tokens as they are generated and sends the checks' verdict after (the client flags a
failed answer); buffer holds the answer until it is checked (safe, but the first token comes only at the end). A
client that leaves mid-answer sets the cancel flag: the next token raises llm.Cancelled, which closes the OpenAI
stream (no tokens paid for that nobody reads); the trace still ends, as outcome "cancelled".
"""
import contextvars
import queue
import random
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

from ledgerlens import config
from ledgerlens.answer.pipeline import Answer, Pipeline
from ledgerlens.guardrails import Refusal
from ledgerlens.guardrails.input import check_input
from ledgerlens.guardrails.moderation import moderate
from ledgerlens.guardrails.pii import redact
from ledgerlens.llm import Cancelled
from ledgerlens.platform import resilience, retention, telemetry
from ledgerlens.platform import trace as traces
from ledgerlens.platform.access import LOCAL, User
from ledgerlens.platform.cache import ExactCache
from ledgerlens.platform.limits import RateLimiter, SpendLimiter
from ledgerlens.platform.resilience import BREAKERS
from ledgerlens.query.followup import Rewrite, Rewriter
from ledgerlens.query.planner import PROMPT_VERSION

# Answer.refused_by -> (refusal code, HTTP status). Router and generator refusals are ordinary answers (200).
REFUSAL_HTTP = {"access": ("access_denied", 403), "access_violation": ("access_violation", 403)}
WITHHELD = ("This answer was withheld: it didn't pass the grounding checks (a number or citation couldn't be matched "
            "to the sources). The sources it used are listed below.")
_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ledgerlens")


@dataclass
class Settings:
    moderation: bool = config.MODERATION
    pii_to_llm: str = config.PII_TO_LLM
    cache: bool = True
    write_traces: bool = config.WRITE_TRACES  # JSONL under data/traces
    otel: bool = config.OTEL_EXPORT           # export spans (Phoenix if reachable, plus data/otel/spans.jsonl)
    guardrail_mode: str = config.GUARDRAIL_MODE  # post | buffer (streaming only)
    on_fail: str = config.GUARDRAIL_ON_FAIL      # warn | withhold
    online_eval_rate: float = config.ONLINE_EVAL_RATE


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
    standalone_question: str | None = None  # a follow-up, as rewritten and answered (None: answered as asked)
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
            "section": m.get("section", ""), "url": m.get("url", ""), "score": round(float(h.get("score", 0.0)), 3),
            "text": h["text"]}


class Service:
    def __init__(self, pipeline: Pipeline, settings: Settings | None = None, users: dict[str, User] | None = None):
        self.pipeline, self.s, self.users = pipeline, settings or Settings(), users or {}
        self.cache = ExactCache(self.version)
        self.rewriter = Rewriter(pipeline.planner.catalog, pipeline.planner.llm)
        self.rate, self.spend = RateLimiter(), SpendLimiter(config.DAILY_USD_TOTAL)
        self.accounts = None  # platform.accounts.Accounts when the UI signs people in (the API sets it)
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

    def account(self, caller: User, email: str) -> User:
        """The signed-in account `caller` (a provisioner: the UI) acts for. Raises PermissionError, ValueError,
        accounts.AccountDisabled."""
        if not caller.provisioner:
            raise PermissionError("this key can't act for other users")
        if self.accounts is None:
            raise PermissionError("accounts are not enabled on this API")
        return self.accounts.user(email)

    def usage(self, user: User) -> dict:
        return {"id": user.id, "email": user.email, "tickers": list(user.tickers) if user.tickers else None,
                "rpm": user.rpm, "daily_usd": user.daily_usd, "spent_today_usd": round(self.spend.today(user.id), 6)}

    def admit(self, user: User) -> float:
        """0.0, or the seconds to wait (rate limited). The API calls it before any work, to answer 429."""
        return self.rate.check(user.id, user.rpm)

    def warmup(self) -> None:
        """Load models and open connections before the first request, not inside it (the reranker loads with the
        pipeline; this adds the query embedder and the OpenAI client)."""
        self.pipeline.retriever.embedder.embed_query("warm up")
        if not self.pipeline.llm.stub and config.OPENAI_API_KEY:
            from ledgerlens.llm import openai_client
            openai_client()

    def rewrite(self, question: str, history: list[dict] | None, tr: traces.Trace) -> Rewrite:
        """The follow-up as a standalone question (query.followup); behind a circuit breaker, rules as the fallback."""
        rw = self.rewriter
        h, skip = rw.needed(question, history)
        with tr.span("rewrite", turns=len(h)) as sp:
            if skip:
                out = Rewrite(question, question, "skipped", skip)
            elif rw.llm.stub:
                out = rw.rules(question, h)
            else:
                out, fell_back = BREAKERS["rewrite"].call(rw.llm_rewrite, rw.rules, question, h)
                sp["fallback"] = fell_back
            u = out.usage
            sp.update(by=out.by, changed=out.changed, reason=redact(out.reason)[0],
                      model=u.model if u else None, cached=u.cached if u else None,
                      input_tokens=u.input_tokens if u else 0, output_tokens=u.output_tokens if u else 0,
                      cost_usd=(u.cost_usd or 0.0) if u else 0.0)
        return out

    def ask(self, question: str, user: User = LOCAL, mode: str = "auto", emit=None,
            cancel: threading.Event | None = None, history: list[dict] | None = None) -> Response:
        """mode: auto (the router decides) | pipeline | agent. emit(kind, data): streaming events (module docstring).
        cancel: set by the caller when its client is gone; the request stops at its next event.
        history: the conversation so far, [{"question", "answer"}] oldest first (the client keeps it)."""
        t0 = time.perf_counter()
        resilience.start_request()
        tr = traces.Trace("ask", user=user.id, scope=",".join(user.scope()), version=self.version, mode=mode)
        cache_scope = (*user.scope(), f"mode={mode}")  # a forced route is a different answer
        reserved: list[float] = []  # the spend check's estimate, settled against the actual generation cost
        generation_cost = 0.0
        resp = Response(trace_id=tr.id, answer="")
        buffer = self.s.guardrail_mode == "buffer"
        held: list[str] = []
        modfut: Future | None = None
        rewrite_cost = 0.0

        def out(kind: str, data: dict) -> None:
            """To the client: the first token's time is what a user feels as latency (TTFT)."""
            if kind == "token" and "ttft_ms" not in tr.attrs:
                tr.set(ttft_ms=tr.record()["duration_ms"])
            emit(kind, data)

        def send(kind: str, data: dict) -> None:
            if cancel is not None and cancel.is_set():
                raise Cancelled
            if emit is None:
                return
            if kind == "sources":
                data = {"sources": [source(n, h) for n, h in enumerate(data["hits"], 1)]}
            if buffer and kind in ("token", "reset"):  # held back until the checks have run
                held.clear() if kind == "reset" else held.append(data["text"])
                return
            out(kind, data)

        def moderation_verdict() -> None:
            """Wait for the moderation call started with the request; refuse if it flagged the question."""
            nonlocal modfut
            if modfut is None:
                return
            fut, modfut = modfut, None
            with tr.span("moderation") as sp:
                m = fut.result()
                sp.update(flagged=m["flagged"], source=m.get("source"), categories=m.get("categories"))
            if m["flagged"]:
                raise Refusal("moderation", "This request can't be processed.")

        try:
            send("meta", {"trace_id": tr.id, "mode": mode})
            with tr.span("input_checks") as sp:
                inp = check_input(question, moderation=False)
                sp.update(chars=len(question), pii=inp.pii)
            resp.pii_redacted = inp.pii
            history = [{"question": redact(str(t.get("question", "")))[0], "answer": redact(str(t.get("answer", "")))[0]}
                       for t in history or []]
            rw = self.rewrite(inp.for_llm(self.s.pii_to_llm), history, tr)
            rewrite_cost = (rw.usage.cost_usd or 0.0) if rw.usage else 0.0
            asked, key = inp.for_llm(self.s.pii_to_llm), inp.redacted  # what the pipeline answers, the cache key
            if rw.changed:
                asked, key = rw.question, redact(rw.question)[0]
                resp.standalone_question = key
                tr.set(original_question=inp.redacted)
                send("rewrite", {"question": key, "by": rw.by})
            tr.set(question=key)
            if self.s.cache:
                with tr.span("cache_lookup") as sp:
                    hit = self.cache.get(key, cache_scope)
                    sp["result"] = "hit" if hit else "miss"
                if hit:
                    resp = Response(**{**hit, "trace_id": tr.id, "cache": "hit", "cost_usd": 0.0,
                                       "pii_redacted": inp.pii, "standalone_question": resp.standalone_question})
                    tr.set(outcome="answered", cached_from=hit["trace_id"])
                    if emit:
                        out("sources", {"sources": resp.sources})
                        out("token", {"text": resp.answer})
                        out("checks", resp.checks or {})
                    return resp
            else:
                resp.cache = "off"
            if self.s.moderation and not self.pipeline.llm.stub:
                # the moderation call (~0.3-2 s) runs while the question is planned and retrieved; its verdict is
                # awaited before any answer is generated (copy_context: its fallback notes "degraded" on THIS request)
                modfut = _pool.submit(contextvars.copy_context().run, moderate, key)

            def spend_check(est: float) -> None:
                """Reserve an upper bound before the LLM work (one generation, or the agent's whole budget)."""
                moderation_verdict()
                with tr.span("spend_check") as sp:
                    sp["estimated_cost_usd"] = round(est, 6)
                    if not self.spend.reserve(user.id, user.daily_usd, est):
                        sp["blocked"] = True
                        if self.spend.over_total(est):
                            raise Refusal("spend_limit_total", "The service has reached its usage limit for today. "
                                          "Try again tomorrow.", 429)
                        raise Refusal("spend_limit",
                                      f"Daily usage limit reached (${user.daily_usd:.2f}). Try again tomorrow.", 429)
                    reserved.append(est)

            listening = send if emit is not None or cancel is not None else None  # else: not streamed at all
            a = self.pipeline.ask(asked, tr, user, spend_check, mode, listening)
            moderation_verdict()  # stub, or refused before generation: still never answer a flagged question
            generation_cost = ((a.generation.cost_usd or 0.0) if a.generation else 0.0) + a.agent_cost_usd
            resp = self._response(tr, a, resp)  # keeps resp.standalone_question
            withheld = self.s.on_fail == "withhold" and a.checks is not None and not a.checks["passed"]
            if withheld:
                resp.answer, resp.code = WITHHELD, "output_check_failed"
            if buffer:
                send_now = resp.answer if withheld else "".join(held)
                if emit and send_now:
                    out("token", {"text": send_now})
            if emit and resp.checks is not None:
                out("checks", {**resp.checks, "withheld": withheld})
            if self.s.cache and self._cacheable(a):
                self.cache.put(key, cache_scope, {k: v for k, v in resp.to_dict().items() if k not in
                                                  ("latency_ms", "cache", "pii_redacted", "standalone_question")})
            tr.set(outcome=f"refused:{a.refused_by}" if a.refused else "answered", answer=redact(a.text)[0],
                   refused_by=a.refused_by, checks_passed=(a.checks or {}).get("passed"),
                   guardrails={**self._guardrail_labels(a), **({"pii_input": "redacted"} if inp.pii else {}),
                               **({"output_withheld": "withheld"} if withheld else {})})
            self._sample_online_eval(resp, a)
            return resp
        except Cancelled:
            tr.set(outcome="cancelled")
            resp.answer, resp.code, resp.http = "Cancelled", "cancelled", 499
            generation_cost = reserved[0] if reserved else 0.0  # unknown how much was generated: assume all of it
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
            if modfut is not None:
                modfut.cancel()
            if reserved:
                self.spend.settle(user.id, reserved[0], generation_cost)
            resp.cost_usd += rewrite_cost
            resp.degraded = resilience.current()
            resp.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            tr.set(degraded=resp.degraded, cache=resp.cache, cost_usd=round(resp.cost_usd, 6),
                   route=resp.route)
            record = tr.record()
            if self.s.write_traces:
                traces.write(record)
            telemetry.export_trace(record)
            telemetry.record_metrics(record)

    def stream(self, question: str, user: User = LOCAL, mode: str = "auto",
               history: list[dict] | None = None) -> Iterator[dict]:
        """`ask` in a worker thread, as a stream of {"event", "data"}. Closing the iterator (the client disconnected)
        cancels the request at its next event; the worker then finishes the trace on its own."""
        events: queue.Queue = queue.Queue()
        cancel = threading.Event()
        end = object()

        def work() -> None:
            try:
                r = self.ask(question, user, mode, lambda k, d: events.put({"event": k, "data": d}), cancel, history)
                if r.code == "cancelled":
                    return
                if r.http >= 400 or r.code == "internal_error":
                    events.put({"event": "error", "data": {"trace_id": r.trace_id, "code": r.code,
                                                           "message": r.answer, "http": r.http}})
                else:
                    events.put({"event": "done", "data": r.to_dict()})
            finally:
                events.put(end)

        _pool.submit(contextvars.copy_context().run, work)
        try:
            while (ev := events.get()) is not end:
                yield ev
        finally:
            cancel.set()

    def feedback(self, trace_id: str, user: User, rating: str, comment: str = "") -> None:
        """A thumbs up/down on an answer: the cheapest label source (thumbs-down traces -> golden-set candidates)."""
        row = {"trace_id": trace_id, "user": user.id, "rating": rating, "comment": redact(comment)[0],
               "at": datetime.now(UTC).isoformat(timespec="seconds")}
        _append(config.DATA_DIR / "feedback" / "feedback.jsonl", row)
        telemetry.FEEDBACK.labels(rating).inc()

    def _sample_online_eval(self, resp: Response, a: Answer) -> None:
        """Queue a sample of real answers for the reference-free faithfulness judge (`ledgerlens eval online`), off
        the request path. PII-redacted; cache hits and refusals aren't sampled."""
        if a.refused or not a.hits or random.random() >= self.s.online_eval_rate:
            return
        from ledgerlens.evaluation.judges import cited_passages
        _append(config.DATA_DIR / "online_eval" / "queue.jsonl", {
            "trace_id": resp.trace_id, "at": datetime.now(UTC).isoformat(timespec="seconds"), "route": a.route,
            "degraded": resilience.current(), "question": redact(a.question)[0], "answer": redact(a.text)[0],
            "passages": cited_passages(a.text, a.hits)})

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
                "cache_items": len(self.cache), "users": len(self.users), "version": self.version,
                "agent": p.agent is not None, "guardrail_mode": self.s.guardrail_mode}


def _append(path, row: dict) -> None:
    retention.append(path, row)  # shares retention's lock: a prune never loses a row written meanwhile
