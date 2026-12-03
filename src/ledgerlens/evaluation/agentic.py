"""Evaluation of the agent and the router (hybrid = the router picks pipeline or agent per question).

Questions: the golden split (single-company, two-company comparisons, unanswerables) PLUS the hand-verified multi-hop
set (several companies, arithmetic, relations: what an agent is for), reported together and by type, so the two kinds
of question don't average each other away.

Gates:
  routing     offline, exact: the route of every dev question vs rag-mastery's recorded Hybrid run (12 of 68 -> agent)
  relations   offline, exact: the relation graph re-extracted on the eval corpus (from the cache) vs the recorded one
  answers     `eval answers --pipeline hybrid|agent`: regrade = rag-mastery's recorded Phase 6 answers graded by
              JUDGE_MODEL (sets the baseline); live = our answers, tolerance gate. Agent answers aren't cached:
              every live run calls the API.
Faithfulness here is judged on the passages the answer CITED (agents collect 5-25 passages and cite a few): the
same definition as rag-mastery Phase 6, not comparable with the pipeline-only gate's numbers.
"""
import json
import time
from pathlib import Path

from ledgerlens import config
from ledgerlens.agent.router import route
from ledgerlens.answer import prompt
from ledgerlens.answer.pipeline import Answer, Pipeline
from ledgerlens.evaluation import end_to_end as e2e
from ledgerlens.evaluation.retrieval import golden
from ledgerlens.guardrails.output import CITE_RE

PIPELINES = ("hybrid", "agent")
# the pipeline-only tolerances, plus multi-hop: may not lose more than one of the six questions
RULES = {**e2e.RULES, "multihop_correct": ("higher", 1 / 6 + 1e-9), "cost_per_q": ("factor", 2.0)}


def multihop_path() -> Path:
    return config.EVAL_DIR / "golden_multihop.jsonl"


def fixture_path(pipeline: str, split: str) -> Path:
    return config.EVAL_DIR / f"replay_{pipeline}_{split}.json"


def relations_baseline_path() -> Path:
    return config.EVAL_DIR / "baseline_relations.json"


def baseline_path(pipeline: str, split: str, judge: str) -> Path:
    return config.EVAL_DIR / f"baseline_e2e_{split}_{pipeline}_{judge}.json"


def edge_key(e: dict) -> str:
    return json.dumps(e, sort_keys=True, ensure_ascii=False)


def multihop(split: str) -> list[dict]:
    rows = [json.loads(line) for line in multihop_path().read_text().splitlines() if line]
    return [x for x in rows if x["split"] == split]


def items(split: str) -> list[dict]:
    return golden(split) + multihop(split)


def eval_hybrid(generator: str = e2e.REPLAY_GENERATOR, log=print) -> Pipeline:
    """The eval pipeline (pinned corpus and date, recorded plans) with the agent attached (generator = its LLM)."""
    from ledgerlens.agent.run import Agent, chat_model
    from ledgerlens.embeddings import Embedder
    from ledgerlens.evaluation.retrieval import EMBED_MODELS
    pipe = e2e.eval_pipeline("openai", generator, log=log)
    # the agent's search queries are new text on every run: the recorded vectors still come from the cache, new
    # queries are embedded by the API (text-embedding-3-small, ~$0.00002 per query)
    pipe.retriever.embedder = Embedder("openai", EMBED_MODELS["openai"])
    pipe.agent = Agent(pipe.retriever, pipe.planner.catalog, chat_model(generator), generator)
    return pipe


# ---------------------------------------------------------------- routing and relations (offline gates)
def routing(pipe: Pipeline, xs: list[dict], split: str = "dev") -> dict:
    """Routes from the (cached) plans, compared with the recorded Hybrid run."""
    rec = {r["id"]: r for r in json.loads(fixture_path("hybrid", split).read_text())["rows"]}
    out = {"routes": {}, "reasons": {}}
    for x in xs:
        target, why = route(x["question"], pipe.planner.plan(x["question"]))
        out["routes"][x["id"]] = target
        out["reasons"][x["id"]] = why
    recorded = {i: "agent" if rec[i]["routed_to"] == "react" else "pipeline" for i in out["routes"]}
    out["to_agent"] = sum(t == "agent" for t in out["routes"].values())
    out["mismatches"] = {i: [recorded[i], t] for i, t in out["routes"].items() if t != recorded[i]}
    return out


def relations_diff(edges: list[dict]) -> list[str]:
    want = {edge_key(e) for e in json.loads(relations_baseline_path().read_text())}
    have = {edge_key(e) for e in edges}
    return [f"missing: {e}" for e in sorted(want - have)] + [f"new: {e}" for e in sorted(have - want)]


# ---------------------------------------------------------------- answers
def cited_passages(text: str, hits: list[dict]) -> list[str]:
    cited = sorted({int(n) for n in CITE_RE.findall(text) if 1 <= int(n) <= len(hits)})
    return [e2e.source_line(h) for h in ([hits[n - 1] for n in cited] or hits)]


def _row(x: dict, a: Answer, latency_s: float) -> dict:
    ag = a.agent or {}
    return {"id": x["id"], "answer": a.text, "refused": a.refused or prompt.is_router_refusal(a.text),
            "refused_by": a.refused_by, "passages": cited_passages(a.text, a.hits), "n_evidence": len(a.hits),
            "hit_ids": [h["id"] for h in a.hits], "route": a.route, "route_reason": a.route_reason,
            "stop_reason": ag.get("stop_reason"), "steps": ag.get("steps"), "tool_calls": ag.get("tool_calls"),
            "prompt_tokens": a.prompt_tokens or None, "cost_usd": a.cost_usd, "latency_s": latency_s}


def run(pipe: Pipeline, xs: list[dict], mode: str, log=print) -> list[dict]:
    """mode: auto (hybrid) | agent."""
    rows = []
    for i, x in enumerate(xs, 1):
        t = time.perf_counter()
        a = pipe.ask(x["question"], mode=mode)
        rows.append(_row(x, a, time.perf_counter() - t))
        if i % 10 == 0:
            log(f"  answered {i}/{len(xs)}")
    return rows


def recorded(pipeline: str, split: str, xs: list[dict]) -> list[dict]:
    """rag-mastery's answers, in the item order, with our row fields."""
    rec = {r["id"]: r for r in json.loads(fixture_path(pipeline, split).read_text())["rows"]}
    out = []
    for x in xs:
        r = dict(rec[x["id"]])
        r["recorded_verdict"] = r.pop("verdict")
        r["route"] = "agent" if r.get("routed_to", "react") == "react" else "pipeline"
        out.append(r)
    return out


def summarize(xs: list[dict], rows: list[dict]) -> dict:
    s = e2e.summarize(xs, rows)
    mh = [r["correct"] for x, r in zip(xs, rows) if x["type"] == "multihop"]
    s["multihop_correct"] = sum(mh) / len(mh) if mh else None
    s["agent_share"] = sum(r["route"] == "agent" for r in rows) / len(rows)
    agent = [r for r in rows if r["route"] == "agent"]
    s["agent_cost_per_q"] = sum(r["cost_usd"] or 0 for r in agent) / len(agent) if agent else None
    return s


def report(xs: list[dict], rows: list[dict], s: dict, label: str) -> str:
    stops: dict[str, int] = {}
    for r in rows:
        if r["route"] == "agent":
            k = r.get("stop_reason") or "answered"
            stops[k] = stops.get(k, 0) + 1
    return "\n".join([e2e.report(xs, rows, s, label),
                      f"  multi-hop {s['multihop_correct']:.2f}   routed to the agent {s['agent_share']:.0%}"
                      + (f" (${s['agent_cost_per_q']:.4f}/q, stops {stops})" if s["agent_cost_per_q"] is not None else "")])


def compare_tolerant(s: dict, base: dict) -> list[str]:
    return e2e.compare_tolerant(s, base, RULES)
