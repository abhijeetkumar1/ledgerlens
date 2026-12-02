"""Question -> cited answer:

    plan ─► route ≠ answer? ─► router refusal
       └─► retrieve_for_plan (hybrid + rerank per sub-question) ─► generate over <passage> tags ─► Answer

Guardrails (injection scan, relevance floor, citation and numeric checks) and tracing wrap this in migration step 3.
"""
import time
from dataclasses import dataclass, field

from ledgerlens.answer import prompt
from ledgerlens.answer.generate import generate
from ledgerlens.llm import LLM, Usage
from ledgerlens.query.planner import Plan, Planner
from ledgerlens.retrieval.retriever import Retriever


@dataclass
class Answer:
    question: str
    text: str
    plan: Plan
    hits: list[dict] = field(default_factory=list)
    refused_by: str | None = None  # "router:<route>" | "llm" | None
    generation: Usage | None = None  # None: refused by the router, or the stub's extractive answer
    timings_s: dict[str, float] = field(default_factory=dict)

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


class Pipeline:
    def __init__(self, retriever: Retriever, planner: Planner, llm: LLM, k: int = 6):
        self.retriever, self.planner, self.llm, self.k = retriever, planner, llm, k

    def ask(self, question: str) -> Answer:
        t = {}
        t0 = time.perf_counter()
        plan = self.planner.plan(question)
        t["plan"] = time.perf_counter() - t0
        if plan.route != "answer":
            text = prompt.router_refusal(plan.route, self.planner.catalog.names(), plan.unsupported_companies)
            return Answer(question, text, plan, refused_by=f"router:{plan.route}", timings_s=t)

        t0 = time.perf_counter()
        hits = self.retriever.retrieve_for_plan(question, plan.sub_questions, self.k)
        t["retrieve"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        text, generation = generate(self.llm, question, hits)
        t["generate"] = time.perf_counter() - t0
        return Answer(question, text, plan, hits, "llm" if prompt.is_refusal(text) else None, generation, t)


def build_pipeline(index: str = "structctx350", k: int = 6) -> Pipeline:
    """The configured pipeline: default workspace; EMBED_*, LLM_PROVIDER, PLANNER_MODEL, CHAT_MODEL from the environment."""
    from ledgerlens.embeddings import Embedder
    from ledgerlens.query.companies import Catalog
    from ledgerlens.workspace import Workspace

    ws = Workspace()
    retriever = Retriever(ws, Embedder(), index)
    retriever.warmup()
    from ledgerlens import config

    planner = Planner(Catalog.from_workspace(ws), LLM(config.PLANNER_MODEL))
    return Pipeline(retriever, planner, LLM(config.CHAT_MODEL, reasoning_effort=config.CHAT_REASONING_EFFORT), k)
