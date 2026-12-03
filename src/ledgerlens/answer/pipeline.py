"""Question -> cited, checked answer. Every stage is a span of the request's trace.

    plan ─► route ≠ answer? ─► router refusal
       └─► access check (named tickers vs the user's) ─► retrieve_for_plan (pre-filtered to the user's tickers)
           ─► access post-check ─► injection scan (quarantine) ─► relevance floor ─► [spend check] ─► generate
           ─► output checks (citations, numeric grounding, PII not in sources) ─► Answer

resilient=False (evaluation): any dependency failure is an error, results are exactly reproducible.
resilient=True (the service): planner, query embedding and generation sit behind circuit breakers with fallbacks
(rule_plan, BM25 only, extractive answer); the Answer lists what degraded.
"""
from collections.abc import Callable
from dataclasses import dataclass, field

from ledgerlens.answer import prompt
from ledgerlens.answer.generate import extractive_answer, generate
from ledgerlens.guardrails.injection import scan
from ledgerlens.guardrails.output import check_answer
from ledgerlens.guardrails.pii import redact
from ledgerlens.llm import LLM, Usage
from ledgerlens.platform import resilience
from ledgerlens.platform.access import User, denied, violations
from ledgerlens.platform.resilience import BREAKERS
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
    # "router:<route>" | "access" | "relevance_floor" | "llm" | None
    refused_by: str | None = None
    generation: Usage | None = None  # None: refused before generation, the stub, or the extractive fallback
    timings_s: dict[str, float] = field(default_factory=dict)
    quarantined: list[dict] = field(default_factory=list)  # passages dropped by the injection scan
    checks: dict | None = None  # output checks (None if refused before generation)
    degraded: list[str] = field(default_factory=list)  # dependencies served by a fallback

    @property
    def refused(self) -> bool:
        return self.refused_by is not None

    @property
    def cost_usd(self) -> float:
        return sum(u.cost_usd or 0.0 for u in (self.plan.usage, self.generation) if u)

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
                 max_output_tokens: int | None = None):
        self.retriever, self.planner, self.llm, self.k = retriever, planner, llm, k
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

    def generate(self, question: str, hits: list[dict], tr: Trace) -> tuple[str, Usage | None]:
        model = "stub" if self.llm.stub else self.llm.model
        with tr.span("generate", model=model) as sp:
            if self.resilient and not self.llm.stub:
                (text, usage), fell_back = BREAKERS["generate"].call(
                    generate, lambda *_: (extractive_answer(question, hits), None), self.llm, question, hits,
                    self.max_output_tokens)
                sp["fallback"] = fell_back
            else:
                text, usage = generate(self.llm, question, hits, self.max_output_tokens)
            if usage:
                sp.update(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                          cost_usd=usage.cost_usd or 0.0)
        return text, usage

    @staticmethod
    def check(text: str, hits: list[dict], tr: Trace) -> dict:
        with tr.span("output_checks", tolerant=True) as sp:
            report = check_answer(text, [h["text"] for h in hits])
            # PII in the answer that no passage contains: the model made it up or echoed the user's
            source_pii = {k for h in hits for k in redact(h["text"])[1]}
            report["pii_not_in_sources"] = sorted(set(redact(text)[1]) - source_pii)
            sp.update(report)
        return report

    # ------------------------------------------------------------------ the whole request
    def ask(self, question: str, tr: Trace | None = None, user: User | None = None,
            before_generate: Callable[[list[dict]], None] | None = None) -> Answer:
        """before_generate(messages): called with the exact prompt right before the LLM call; may raise (the
        service's spend check raises a Refusal)."""
        tr = tr or Trace("ask")
        p = self.plan(question, tr)

        def done(**kw) -> Answer:
            a = Answer(question, plan=p, degraded=resilience.current(), **kw)
            a.timings_s = {name: tr.seconds(name) for name in ("plan", "retrieve", "generate") if tr.seconds(name)}
            return a

        if p.route != "answer":
            text = prompt.router_refusal(p.route, self.planner.catalog.names(), p.unsupported_companies)
            return done(text=text, refused_by=f"router:{p.route}")
        if user and (no := denied([s["ticker"] for s in p.sub_questions] + p.companies, user)):
            with tr.span("access_check") as sp:
                sp["denied"] = no
            return done(text=f"Your account doesn't have access to the filings of {', '.join(no)}.", refused_by="access")

        ps = self.passages(question, p, tr, user)
        if ps.blocked:
            return done(text=prompt.REFUSAL, hits=ps.hits, quarantined=ps.quarantined, refused_by="relevance_floor")
        if before_generate:
            before_generate(prompt.messages(question, ps.hits))
        text, usage = self.generate(question, ps.hits, tr)
        checks = self.check(text, ps.hits, tr)
        return done(text=text, hits=ps.hits, quarantined=ps.quarantined, generation=usage, checks=checks,
                    refused_by="llm" if prompt.is_refusal(text) else None)


def build_pipeline(index: str = "structctx350", k: int = 6, resilient: bool = True) -> Pipeline:
    """The configured pipeline: default workspace; EMBED_*, LLM_PROVIDER, PLANNER_MODEL, CHAT_MODEL from the environment."""
    from ledgerlens import config
    from ledgerlens.embeddings import Embedder
    from ledgerlens.query.companies import Catalog
    from ledgerlens.workspace import Workspace

    ws = Workspace()
    retriever = Retriever(ws, Embedder(), index)
    retriever.warmup()
    planner = Planner(Catalog.from_workspace(ws), LLM(config.PLANNER_MODEL))
    return Pipeline(retriever, planner, LLM(config.CHAT_MODEL, reasoning_effort=config.CHAT_REASONING_EFFORT), k,
                    resilient=resilient, max_output_tokens=config.MAX_OUTPUT_TOKENS)
