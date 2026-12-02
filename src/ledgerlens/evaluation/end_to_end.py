"""End-to-end evaluation: plan -> retrieve -> answer on a golden split, graded by an LLM judge, gated against a baseline.

Three modes (`ledgerlens eval answers --mode ...`), all on the pinned eval corpus with rag-mastery's embeddings:
  replay   OFFLINE, EXACT. rag-mastery Phase 5's recorded answers (eval/replay_<split>.json). Checks that our planner,
           retrieval and prompt reproduce its plans, passages and prompt size, then grades the recorded answers with
           gpt-4.1 served from the cache: the summary must equal baseline_e2e_<split>.json exactly. Covers every
           stage except the answer generation itself (sampling is not reproducible, so it is not cached).
  regrade  The same recorded answers graded by JUDGE_MODEL (live): measures a judge change on FIXED answers
           (agreement with the recorded gpt-4.1 verdicts), and --save-baseline records the baseline for that judge.
  live     Our pipeline generates (CHAT_MODEL), JUDGE_MODEL grades; tolerance gate vs baseline_e2e_<split>_<judge>.json.
           Tolerances because generation and judging are noisy: a gate failing on every ±1 flip gets ignored.

The prompt date is pinned to the day rag-mastery ran (EVAL_TODAY): golden answers to "latest"/"last year"
questions depend on it, and the recorded planner outputs replay only with that date in the prompt.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import tiktoken

from ledgerlens import config
from ledgerlens.answer import prompt
from ledgerlens.answer.pipeline import Answer, Pipeline
from ledgerlens.evaluation.judges import faithfulness_score, judge_correctness, judge_faithfulness, number_matches
from ledgerlens.evaluation.metrics import bootstrap_ci
from ledgerlens.evaluation.retrieval import setup_eval_index
from ledgerlens.llm import LLM
from ledgerlens.query.companies import Catalog
from ledgerlens.query.planner import Planner
from ledgerlens.retrieval.retriever import Retriever

EVAL_TODAY = date(2026, 10, 1)
REPLAY_GENERATOR = "gpt-4o-mini"  # the recorded answers' model
REPLAY_JUDGE = "gpt-4.1"  # the recorded verdicts' judge
CHAT_OVERHEAD_TOKENS = 11  # OpenAI chat framing of a system + user prompt: (3 + 1 per message) * 2 + 3
# metric: (direction, tolerance). higher = may not drop more than tol; lower = may not rise more than tol;
# factor = may not exceed baseline * tol. From rag-mastery's regression gate.
RULES = {
    "correct": ("higher", 0.05),
    "refused_ok": ("higher", 0.0),
    "false_refusals": ("lower", 1),
    "faithfulness": ("higher", 0.05),
    "latency_p50_s": ("factor", 1.5),
    "cost_per_q": ("factor", 1.5),
}
_enc = tiktoken.get_encoding("o200k_base")


def eval_pipeline(embed: str = "openai", generator: str = REPLAY_GENERATOR, offline: bool = False,
                  seed_from: Path | None = None, index: str = "structctx350", reasoning_effort: str | None = None,
                  log=print) -> Pipeline:
    """The pipeline on the pinned eval corpus, with the prompt date pinned. The planner is always REPLAY_GENERATOR
    (gpt-4o-mini) served from rag-mastery's recorded plans, so a run varies only the generator, and the sub-question
    vectors (OpenAI, offline cache) exist. offline: a planner cache miss is an error (replay)."""
    ws, embedder = setup_eval_index(embed, log=log)
    retriever = Retriever(ws, embedder, index)
    retriever.warmup()
    planner = Planner(Catalog.from_workspace(ws), LLM(REPLAY_GENERATOR, "openai", offline=offline, seed_from=seed_from),
                      today=EVAL_TODAY)
    return Pipeline(retriever, planner, LLM(generator, "openai", reasoning_effort=reasoning_effort))


def judge_llm(model: str, offline: bool = False, seed_from: Path | None = None) -> LLM:
    return LLM(model, "openai", offline=offline, seed_from=seed_from)


def baseline_path(split: str, judge: str) -> Path:
    return config.EVAL_DIR / (f"baseline_e2e_{split}.json" if judge == REPLAY_JUDGE else f"baseline_e2e_{split}_{judge}.json")


def replay_path(split: str) -> Path:
    return config.EVAL_DIR / f"replay_{split}.json"


def source_line(h: dict) -> str:
    """A passage as the faithfulness judge sees it: with the source line the generator saw."""
    m = h["meta"]
    return f"{m['ticker']} 10-K FY{m['fiscal_year']}, {m['item']}: {m['section']}\n{h['text']}"


def prompt_tokens(question: str, hits: list[dict]) -> int:
    return CHAT_OVERHEAD_TOKENS + sum(len(_enc.encode(m["content"])) for m in prompt.messages(question, hits))


def _row(x: dict, a: Answer, latency_s: float) -> dict:
    return {"id": x["id"], "answer": a.text, "refused": a.refused or prompt.is_router_refusal(a.text),
            "refused_by": a.refused_by, "hit_ids": [h["id"] for h in a.hits],
            "passages": [source_line(h) for h in a.hits], "prompt_tokens": a.prompt_tokens,
            "cost_usd": a.cost_usd, "latency_s": latency_s}


def run(pipeline: Pipeline, items: list[dict], log=print) -> list[dict]:
    rows = []
    for i, x in enumerate(items, 1):
        t = time.perf_counter()
        a = pipeline.ask(x["question"])
        rows.append(_row(x, a, time.perf_counter() - t))
        if i % 10 == 0:
            log(f"  answered {i}/{len(items)}")
    return rows


def replay(pipeline: Pipeline, items: list[dict], split: str) -> tuple[list[dict], list[str]]:
    """The recorded answers, with our plans/passages checked against the recording. Returns (rows, mismatches)."""
    rec = {r["id"]: r for r in json.loads(replay_path(split).read_text())["rows"]}
    rows, bad = [], []
    for x in items:
        r = rec[x["id"]]
        p = pipeline.planner.plan(x["question"])
        got_plan = {"route": p.route, "overrides": p.overrides,
                    "sub_questions": [[s["ticker"], s["filing_years"], s["question"]] for s in p.sub_questions]}
        if got_plan != r["plan"]:
            bad.append(f"{x['id']} plan: recorded {r['plan']}  now {got_plan}")
        hits = pipeline.retriever.retrieve_for_plan(x["question"], p.sub_questions, pipeline.k) if p.route == "answer" else []
        if [h["id"] for h in hits] != r["hit_ids"]:
            bad.append(f"{x['id']} passages: recorded {r['hit_ids']}  now {[h['id'] for h in hits]}")
        n_tok = prompt_tokens(x["question"], hits) if hits else 0
        if hits and n_tok != r["prompt_tokens"]:
            bad.append(f"{x['id']} prompt: recorded {r['prompt_tokens']} tokens, now {n_tok}")
        rows.append({"id": x["id"], "answer": r["answer"], "refused": r["refused"], "refused_by": r["refused_by"],
                     "hit_ids": r["hit_ids"], "passages": [source_line(h) for h in hits],
                     "prompt_tokens": r["prompt_tokens"], "cost_usd": r["cost_usd"], "latency_s": r["latency_s"],
                     "recorded_verdict": r["verdict"]})
    return rows, bad


def _grade_one(x: dict, r: dict, judge: LLM, faithfulness: bool) -> None:
    prompt_version = "v2" if judge.model == REPLAY_JUDGE else "v3"  # the recorded gpt-4.1 verdicts used v2
    if x["expected"] == "refuse":
        r["correct"] = float(r["refused"])
        r["verdict"] = "refused" if r["refused"] else "answered_unanswerable"
        return
    j, _ = judge_correctness(judge, x["question"], x["answer"], r["answer"])
    r["verdict"] = "refused" if r["refused"] else j["verdict"]
    r["judge_reasoning"] = j["reasoning"]
    r["correct"] = float(r["verdict"] == "correct")
    r["numbers_ok"] = float(all(number_matches(n, r["answer"]) for n in x["numbers"])) if x["numbers"] else None
    if faithfulness and not r["refused"] and r["passages"]:
        f, _ = judge_faithfulness(judge, r["answer"], r["passages"], prompt_version)
        r["faithfulness"] = faithfulness_score(f)
        r["unsupported_claims"] = [f"{c['claim']} | failed: {', '.join(c['failed']) or 'contradicted'}"
                                   for c in f["claims"] if c["verdict"] != "supported"]


def grade(items: list[dict], rows: list[dict], judge: LLM, faithfulness: bool = True, workers: int = 8,
          log=print) -> None:
    """Judge calls are independent: `workers` run concurrently (each result lands in its own row)."""
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(_grade_one, x, r, judge, faithfulness) for x, r in zip(items, rows)]
        for i, fut in enumerate(as_completed(futures), 1):
            fut.result()
            if i % 10 == 0:
                log(f"  graded {i}/{len(items)}")


def summarize(items: list[dict], rows: list[dict]) -> dict:
    ans = [i for i, x in enumerate(items) if x["expected"] == "answer"]
    una = [i for i, x in enumerate(items) if x["expected"] == "refuse"]
    mean, lo, hi = bootstrap_ci([rows[i]["correct"] for i in ans])
    faith = [rows[i]["faithfulness"] for i in ans if rows[i].get("faithfulness") is not None]
    lat = sorted(r["latency_s"] for r in rows)
    toks = [r["prompt_tokens"] for r in rows if r.get("prompt_tokens")]
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    return {"correct": mean, "correct_ci": [lo, hi],
            "refused_ok": sum(rows[i]["refused"] for i in una) / len(una) if una else None,
            "false_refusals": sum(rows[i]["refused"] for i in ans),
            "faithfulness": sum(faith) / len(faith) if faith else None,
            "prompt_tokens": sum(toks) / len(toks) if toks else None, "latency_p50_s": lat[len(lat) // 2],
            "cost_per_q": sum(costs) / max(len(costs), 1)}


def report(items: list[dict], rows: list[dict], s: dict, label: str) -> str:
    ans = [i for i, x in enumerate(items) if x["expected"] == "answer"]
    una = len(items) - len(ans)
    dist: dict[str, int] = {}
    for i in ans:
        dist[rows[i]["verdict"]] = dist.get(rows[i]["verdict"], 0) + 1
    kinds = sorted({items[i]["type"] for i in ans})
    by_type = "  ".join(f"{k} {sum(rows[i]['correct'] for i in ans if items[i]['type'] == k):.0f}/"
                        f"{sum(items[i]['type'] == k for i in ans)}" for k in kinds)
    return "\n".join([
        f"{label}: {len(ans)} answerable + {una} unanswerable",
        (f"  correct {s['correct']:.3f} [{s['correct_ci'][0]:.2f},{s['correct_ci'][1]:.2f}]   "
        f"faithfulness {s['faithfulness'] or 0:.3f}   refused ok {s['refused_ok'] if s['refused_ok'] is not None else '-'}   "
        f"false refusals {s['false_refusals']}/{len(ans)}"),
        f"  prompt tokens {s['prompt_tokens'] or 0:.0f}   latency p50 {s['latency_p50_s']:.2f} s   $/q {s['cost_per_q']:.6f}",
        f"  verdicts {dist}", f"  by type: {by_type}"])


def agreement(items: list[dict], rows: list[dict]) -> tuple[float, list[str]]:
    """New judge vs the recorded gpt-4.1 verdicts, on the same answers."""
    ans = [i for i, x in enumerate(items) if x["expected"] == "answer"]
    flips = [f"  {rows[i]['recorded_verdict']:>17s} → {rows[i]['verdict']:17s} {items[i]['question'][:80]}"
             for i in ans if rows[i]["verdict"] != rows[i]["recorded_verdict"]]
    return 1 - len(flips) / len(ans), flips


def _close(a, b, tol: float) -> bool:
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol
    return a == b


def compare_exact(s: dict, base: dict, tol: float = 1e-9) -> list[str]:
    return [f"{m:16s} baseline {want}  now {s.get(m)}" for m, want in base["metrics"].items()
            if not _close(s.get(m), want, tol)]


def compare_tolerant(s: dict, base: dict) -> list[str]:
    out = []
    for m, (direction, tol) in RULES.items():
        b, c = base["metrics"].get(m), s.get(m)
        if b is None or c is None:
            continue
        ok = (c >= b - tol) if direction == "higher" else (c <= b + tol) if direction == "lower" else (c <= b * tol)
        rule = {"higher": f"≥ baseline − {tol}", "lower": f"≤ baseline + {tol}", "factor": f"≤ baseline × {tol}"}[direction]
        line = f"{m:16s} baseline {b:>10.4g}  now {c:>10.4g}  {rule}"
        if not ok:
            out.append(line)
    return out
