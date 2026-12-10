"""Question -> cited, checked answer. Every stage is a span of the request's trace.

    plan ─► route ≠ answer? ─► router refusal
       └─► access check (named tickers vs the user's) ─► agent.router: pipeline or agent?
           pipeline: retrieve_for_plan (pre-filtered to the user's tickers) ─► access post-check ─► injection scan
                     (quarantine) ─► relevance floor ─► [spend check] ─► generate
           agent:    [spend check: the agent's $ budget] ─► ReAct loop over scoped tools ─► access post-check on ALL
                     evidence (a violation WITHHOLDS the answer: the agent has read it)
       ─► output checks (citations, numeric grounding, PII not in sources) ─► Answer

emit(kind, data), optional: what a streaming client sees as it happens: "route", "step" (agent progress), "sources"
(the passages, before generation on the pipeline route), "token" (answer text as generated), "reset" (discard the
tokens so far: generation failed mid-stream, the fallback answer follows). emit may raise llm.Cancelled.

resilient=False (evaluation): any dependency failure is an error, results are exactly reproducible.
resilient=True (the service): planner, query embedding and generation sit behind circuit breakers with fallbacks
(rule_plan, BM25 only, extractive answer); the Answer lists what degraded. The agent needs the LLM at every step and
has no fallback of its own: without it (stub, open breaker, a failed run) the question goes to the pipeline and
"agent" is listed as degraded.
"""
from collections.abc import Callable
from dataclasses import dataclass, field

from ledgerlens.agent.router import route
from ledgerlens.answer import prompt
from ledgerlens.answer.generate import extractive_answer, generate, stream_words
from ledgerlens.guardrails.injection import detect_injection, scan
from ledgerlens.guardrails.output import check_answer
from ledgerlens.guardrails.pii import redact
from ledgerlens.llm import LLM, Usage
from ledgerlens.platform import resilience
from ledgerlens.platform.access import User, denied, violations
from ledgerlens.platform.limits import estimate_cost
from ledgerlens.platform.resilience import BREAKERS, note_degraded
from ledgerlens.platform.trace import Trace
from ledgerlens.query.planner import Plan, Planner, rule_plan
from ledgerlens.retrieval.retriever import Retriever

# Refuse before the LLM call when even the best passage is irrelevant: cheaper, and no chance to hallucinate from
# unrelated context. Calibrated on the MiniLM cross-encoder's scores only (other rerankers use other scales).
RELEVANCE_FLOOR = -3.0
FLOOR_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class Answer:
    question: str
    text: str
    plan: Plan
    hits: list[dict] = field(default_factory=list)  # the passages in the prompt, numbered as cited
    # "router:<route>" | "access" | "access_violation" | "relevance_floor" | "llm" | None
    refused_by: str | None = None
    generation: Usage | None = None  # None: refused before generation, the stub, or the extractive fallback
    timings_s: dict[str, float] = field(default_factory=dict)
    quarantined: list[dict] = field(default_factory=list)  # passages dropped by the injection scan
    checks: dict | None = None  # output checks (None if refused before generation)
    degraded: list[str] = field(default_factory=list)  # dependencies served by a fallback
    route: str = "pipeline"  # pipeline | agent (what actually answered)
    route_reason: str = ""
    agent: dict | None = None  # agent runs: stop_reason, budget, tool_sequence, self_corrected
    agent_cost_usd: float = 0.0

    @property
    def refused(self) -> bool:
        return self.refused_by is not None

    @property
    def cost_usd(self) -> float:
        return sum(u.cost_usd or 0.0 for u in (self.plan.usage, self.generation) if u) + self.agent_cost_usd

    @property
    def prompt_tokens(self) -> int:
        """Input tokens of the generation call (the passages dominate it)."""
        return self.generation.input_tokens if self.generation else 0


@dataclass
class Passages:
    hits: list[dict]
    quarantined: list[dict]
    best_score: float | None
    blocked: bool  # relevance floor


class Pipeline:
    def __init__(self, retriever: Retriever, planner: Planner, llm: LLM, k: int = 6, resilient: bool = False,
                 max_output_tokens: int | None = None, agent=None):
        """agent: an agent.run.Agent, or None (every question goes to the pipeline)."""
        self.retriever, self.planner, self.llm, self.k, self.agent = retriever, planner, llm, k, agent
        self.resilient, self.max_output_tokens = resilient, max_output_tokens
        retriever.dense_fallback = resilient

    # ------------------------------------------------------------------ stages
    def plan(self, question: str, tr: Trace) -> Plan:
        with tr.span("plan") as sp:
            if self.resilient and not self.llm.stub:
                p, fell_back = BREAKERS["plan"].call(self.planner.plan, lambda q: rule_plan(q, self.planner.catalog),
                                                     question)
                sp["fallback"] = fell_back
            else:
                p = self.planner.plan(question)
            u = p.usage
            sp.update(planner=p.planner, model=u.model if u else None, route=p.route, overrides=p.overrides,
                      cached=u.cached if u else None, input_tokens=u.input_tokens if u else 0,
                      output_tokens=u.output_tokens if u else 0, cost_usd=(u.cost_usd or 0.0) if u else 0.0,
                      sub_questions=[[s["ticker"], s["filing_years"], s["question"]] for s in p.sub_questions])
        return p

    def passages(self, question: str, plan: Plan, tr: Trace, user: User | None = None) -> Passages:
        """Retrieval and the checks on what was retrieved, before any generation."""
        allowed = set(user.tickers) if user and user.tickers is not None else None
        with tr.span("retrieve", index=self.retriever.index, k=self.k) as sp:
            hits = self.retriever.retrieve_for_plan(question, plan.sub_questions, self.k, allowed)
            sp["ids"] = [h["id"] for h in hits]
        if user and (bad := violations(hits, user)):  # the pre-filter failed somewhere: drop and record, never serve
            with tr.span("access_violation") as sp:
                sp["dropped"] = bad
            hits = [h for h in hits if h["id"] not in bad]
        with tr.span("injection_scan", detector="regex") as sp:
            hits, quarantined = scan(hits)
            sp.update(n=len(hits) + len(quarantined), flagged=[[h["id"], h["injection"]] for h in quarantined])
        with tr.span("relevance_floor", floor=RELEVANCE_FLOOR) as sp:
            best = max((h["rerank_score"] for h in hits if "rerank_score" in h), default=None)
            blocked = not hits or (best is not None and best < RELEVANCE_FLOOR
                                   and self.retriever.rerank_model == FLOOR_MODEL)
            sp.update(best_score=round(best, 3) if best is not None else None, blocked=blocked)
        return Passages(hits, quarantined, best, blocked)

    def generate(self, question: str, hits: list[dict], tr: Trace, emit=None) -> tuple[str, Usage | None]:
        model = "stub" if self.llm.stub else self.llm.model
        streamed = []
        on_token = None
        if emit:
            def on_token(t: str) -> None:
                streamed.append(t)
                emit("token", {"text": t})

        def fallback(*_):
            text = extractive_answer(question, hits)
            if emit:
                if streamed:
                    emit("reset", {"reason": "generation failed"})
                stream_words(text, lambda t: emit("token", {"text": t}))
            return text, None

        with tr.span("generate", model=model, streamed=emit is not None) as sp:
            if self.resilient and not self.llm.stub:
                (text, usage), fell_back = BREAKERS["generate"].call(
                    generate, fallback, self.llm, question, hits, self.max_output_tokens, on_token)
                sp["fallback"] = fell_back
            else:
                text, usage = generate(self.llm, question, hits, self.max_output_tokens, on_token)
            if usage:
                sp.update(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                          cost_usd=usage.cost_usd or 0.0)
        return text, usage

    @staticmethod
    def check(text: str, hits: list[dict], tr: Trace, computed: list[tuple[str, float]] | None = None) -> dict:
        with tr.span("output_checks", tolerant=True) as sp:
            report = check_answer(text, [h["text"] for h in hits], computed=computed)
            # PII in the answer that no passage contains: the model made it up or echoed the user's
            source_pii = {k for h in hits for k in redact(h["text"])[1]}
            report["pii_not_in_sources"] = sorted(set(redact(text)[1]) - source_pii)
            sp.update(report)
        return report

    # ------------------------------------------------------------------ the whole request
    def ask(self, question: str, tr: Trace | None = None, user: User | None = None,
            reserve: Callable[[float], None] | None = None, mode: str = "auto",
            emit: Callable[[str, dict], None] | None = None) -> Answer:
        """reserve(usd): called with an upper-bound cost right before the expensive LLM work (one generation, or the
        agent's whole budget); may raise (the service's spend check raises a Refusal). mode: auto | pipeline | agent.
        emit(kind, data): progress for streaming (module docstring)."""
        tr = tr or Trace("ask")
        p = self.plan(question, tr)

        def done(**kw) -> Answer:
            a = Answer(question, plan=p, degraded=resilience.current(), **kw)
            a.timings_s = {n: tr.seconds(n) for n in ("plan", "retrieve", "generate", "agent") if tr.seconds(n)}
            return a

        if p.route != "answer":
            text = prompt.router_refusal(p.route, self.planner.catalog.names(), p.unsupported_companies)
            return done(text=text, refused_by=f"router:{p.route}", route_reason=f"router: {p.route}")
        if user and (no := denied([s["ticker"] for s in p.sub_questions] + p.companies, user)):
            with tr.span("access_check") as sp:
                sp["denied"] = no
            return done(text=f"Your account doesn't have access to the filings of {', '.join(no)}.", refused_by="access")

        target, why = route(question, p, mode)
        with tr.span("route", target=target, reason=why) as sp:
            if target == "agent" and not self._agent_available():
                note_degraded("agent")
                target, why = "pipeline", f"{why}; agent unavailable"
                sp.update(target=target, reason=why)
        if emit:
            emit("route", {"target": target, "reason": why})
        if target == "agent":
            if reserve:
                reserve(self.agent.limits.max_cost_usd)
                reserve = None  # the agent's reservation also covers a pipeline fallback
            try:
                return self._ask_agent(question, tr, user, emit, done, why)
            except Exception as e:
                if not self.resilient:
                    raise
                BREAKERS["generate"].failure(e)
                note_degraded("agent")
                why = f"{why}; agent failed ({type(e).__name__}), pipeline fallback"
                if emit:
                    emit("route", {"target": "pipeline", "reason": why})
        return self._ask_pipeline(question, p, tr, user, reserve, done, why, emit)

    def _agent_available(self) -> bool:
        return self.agent is not None and not self.llm.stub and (not self.resilient or BREAKERS["generate"].allow())

    def _ask_pipeline(self, question, p, tr, user, reserve, done, why, emit=None) -> Answer:
        ps = self.passages(question, p, tr, user)
        if ps.blocked:
            return done(text=prompt.REFUSAL, hits=ps.hits, quarantined=ps.quarantined, refused_by="relevance_floor",
                        route_reason=why)
        if reserve and not self.llm.stub:
            _, est = estimate_cost(self.llm.model, prompt.messages(question, ps.hits), self.max_output_tokens or 0)
            reserve(est)
        if emit:
            emit("sources", {"hits": ps.hits})
        text, usage = self.generate(question, ps.hits, tr, emit)
        checks = self.check(text, ps.hits, tr)
        return done(text=text, hits=ps.hits, quarantined=ps.quarantined, generation=usage, checks=checks,
                    refused_by="llm" if prompt.is_refusal(text) else None, route_reason=why)

    def _ask_agent(self, question, tr, user, emit, done, why) -> Answer:
        allowed = set(user.tickers) if user and user.tickers is not None else None
        res = self.agent.ask(question, tr, allowed, (lambda e: emit("step", e)) if emit else None)
        if self.resilient:
            BREAKERS["generate"].success()
        info = {"stop_reason": res.stop_reason, "self_corrected": res.self_corrected, "tool_sequence": res.tool_sequence,
                **res.budget}
        if user and (bad := violations(res.hits, user)):
            # the evidence entered the agent's context, so the answer may use it: withheld, not just filtered
            with tr.span("access_violation") as sp:
                sp.update(dropped=bad, withheld=True)
            return done(text="This answer can't be shown with your access level.", refused_by="access_violation",
                        route="agent", route_reason=why, agent=info, agent_cost_usd=res.cost_usd)
        if emit:  # the agent's answer arrives whole (its last LLM call isn't streamed)
            emit("sources", {"hits": res.hits})
            emit("token", {"text": res.text})
        checks = self.check(res.text, res.hits, tr, computed=res.calcs)
        # the agent's evidence isn't quarantined (it has already read it): flagged passages are reported
        checks["injection_flagged"] = [h["id"] for h in res.hits if detect_injection(h["text"])]
        return done(text=res.text, hits=res.hits, checks=checks, refused_by="llm" if prompt.is_refusal(res.text) else None,
                    route="agent", route_reason=why, agent=info, agent_cost_usd=res.cost_usd)


def build_pipeline(index: str = "structctx350", k: int = 6, resilient: bool = True, agent: bool = True) -> Pipeline:
    """The configured pipeline: default workspace; EMBED_*, LLM_PROVIDER, PLANNER_MODEL, CHAT_MODEL from the
    environment. agent=True attaches the agent (not with LLM_PROVIDER=stub or without an API key)."""
    from ledgerlens import config
    from ledgerlens.embeddings import Embedder
    from ledgerlens.query.companies import Catalog
    from ledgerlens.workspace import Workspace

    ws = Workspace()
    retriever = Retriever(ws, Embedder(), index)
    retriever.warmup()
    catalog = Catalog.from_workspace(ws)
    planner = Planner(catalog, LLM(config.PLANNER_MODEL))
    llm = LLM(config.CHAT_MODEL, reasoning_effort=config.CHAT_REASONING_EFFORT)
    the_agent = None
    if agent and not llm.stub and config.OPENAI_API_KEY:
        from ledgerlens.agent.run import Agent, chat_model
        the_agent = Agent(retriever, catalog, chat_model(config.CHAT_MODEL), config.CHAT_MODEL)
    return Pipeline(retriever, planner, llm, k, resilient=resilient, max_output_tokens=config.MAX_OUTPUT_TOKENS,
                    agent=the_agent)
