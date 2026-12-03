"""Route each question to the cheapest path that can answer it: the pipeline for single-fact questions, the agent for
questions that need several companies, arithmetic or relations.

Measured in rag-mastery (dev, 68 questions): the pipeline and the agent both scored 0.85 with opposite errors. The
agent won every multi-hop question (6/6 vs 4/6) but made 4x as many wrong single-fact answers (its own queries and
stopping decisions are worse than the tuned retrieval). Routing scored 0.90 at 2.7x the pipeline's cost.

The rule reads the PLAN (already computed, so routing costs no LLM call) and the question: >= 3 sub-questions, or
wording that asks to aggregate, rank, compute or relate. Free, instant and inspectable; it was written on dev, so its
dev score is optimistic.
"""
import re

from ledgerlens.query.planner import Plan

AGGREGATE = re.compile(r"\b(which of the (five|5)|rank|combined|total of|sum of|most|least|highest|lowest|fastest|"
                       r"by what percentage|how much more|grew more|partner|suppl|compet)\w*", re.IGNORECASE)
MODES = ("auto", "pipeline", "agent")


def route(question: str, plan: Plan, mode: str = "auto") -> tuple[str, str]:
    """('pipeline' | 'agent', why). mode forces a route; only "answer" plans can go to the agent."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if plan.route != "answer":
        return "pipeline", f"router: {plan.route}"
    if mode != "auto":
        return mode, "forced"
    n = len(plan.sub_questions)
    if n >= 3:
        return "agent", f"{n} sub-questions"
    m = AGGREGATE.search(question)
    return ("agent", f"aggregate wording: '{m.group(0)}'") if m else ("pipeline", f"{n} sub-question(s), no aggregation")
