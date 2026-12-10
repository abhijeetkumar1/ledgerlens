"""Follow-up rewrite gate (query.followup): hand-written conversations, eval/golden_followup_{dev,test}.jsonl.

  dev    30 cases: the prompt was tuned on these
  test   20 cases written before any tuning, run once at the end: the number to quote

Each case is the last turns, a follow-up and what its standalone question must name, checked in code (no judge):
  companies   exactly these companies (the catalog's aliases), nothing inherited that shouldn't be
  years       exactly these 20XX years (omitted: not checked)
  contains    these words, case-insensitive (the metric carried over)
  unchanged   returned exactly as asked (already standalone, or a new topic)

The rewrites are recorded in eval/followup_cache (chat_json's cache, committed), so the gate replays offline and
exactly in CI; a changed prompt, schema or model misses the cache: run it live (`--live`) and record a new baseline.
The catalog is the five eval companies' names and aliases (query.companies.KNOWN): no index needed.
"""
import json

from ledgerlens import config
from ledgerlens.llm import LLM
from ledgerlens.query.companies import KNOWN, Catalog, Company
from ledgerlens.query.followup import YEAR, Rewriter


def cases(split: str = "dev") -> list[dict]:
    path = config.EVAL_DIR / f"golden_followup_{split}.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def baseline_path(split: str = "dev"):
    return config.EVAL_DIR / f"baseline_followup_{split}.json"


def cache_dir():
    return config.EVAL_DIR / "followup_cache"


def catalog() -> Catalog:
    return Catalog([Company(t, name, (), tuple(aliases)) for t, (name, aliases) in KNOWN.items()])


def rewriter(model: str, live: bool) -> Rewriter:
    return Rewriter(catalog(), LLM(model, "openai", offline=not live, cache_dir=cache_dir()))


def score(case: dict, rewrite: str, cat: Catalog) -> list[str]:
    """What the standalone question gets wrong ([] = pass)."""
    e, fails = case["expect"], []
    if e.get("unchanged") and rewrite != case["question"]:
        fails.append("changed a standalone question")
    if "companies" in e and sorted(cat.mentioned(rewrite)) != sorted(e["companies"]):
        fails.append(f"companies {sorted(cat.mentioned(rewrite))}, want {sorted(e['companies'])}")
    if "years" in e and sorted({int(y) for y in YEAR.findall(rewrite)}) != sorted(e["years"]):
        fails.append(f"years {sorted({int(y) for y in YEAR.findall(rewrite)})}, want {sorted(e['years'])}")
    fails += [f"missing {w!r}" for w in e.get("contains", []) if w.lower() not in rewrite.lower()]
    return fails


def run(rw: Rewriter, items: list[dict]) -> dict:
    rows = []
    for c in items:
        out = rw.rewrite(c["question"], c["history"])
        fails = score(c, out.question, rw.catalog)
        rows.append({"id": c["id"], "question": c["question"], "rewrite": out.question, "by": out.by,
                     "passed": not fails, "fails": fails, **({"rejected": out.reason} if out.by == "rejected" else {})})
    unchanged = [r for r, c in zip(rows, items, strict=True) if c["expect"].get("unchanged")]
    return {"model": rw.llm.model, "n": len(rows), "passed": sum(r["passed"] for r in rows),
            "llm_calls": sum(r["by"] in ("llm", "rejected") for r in rows),
            "rejected": sum(r["by"] == "rejected" for r in rows),
            "standalone_changed": sum(r["rewrite"] != r["question"] for r in unchanged), "cases": rows}


def compare(out: dict, base: dict) -> list[str]:
    """Exact: every rewrite and verdict as recorded."""
    diffs = [f"{k}: baseline {base.get(k)}, now {out.get(k)}" for k in ("model", "n", "passed", "rejected",
                                                                         "standalone_changed") if base.get(k) != out.get(k)]
    was = {r["id"]: r for r in base["cases"]}
    for r in out["cases"]:
        b = was.get(r["id"])
        if b is None:
            diffs.append(f"{r['id']}: new case")
        elif (b["rewrite"], b["passed"]) != (r["rewrite"], r["passed"]):
            diffs.append(f"{r['id']}: baseline {b['rewrite']!r} ({'pass' if b['passed'] else 'fail'}), "
                         f"now {r['rewrite']!r} ({'pass' if r['passed'] else 'fail'})")
    return diffs


def report(out: dict) -> str:
    lines = [f"{'ok  ' if r['passed'] else 'FAIL'} {r['id']:30s} [{r['by']}] {r['rewrite']}"
             + (f"\n       {'; '.join(r['fails'])}" if r["fails"] else "")
             + (f"\n       rejected: {r['rejected']}" if r.get("rejected") else "") for r in out["cases"]]
    lines.append(f"\n{out['passed']}/{out['n']} passed ({out['model']}); {out['llm_calls']} LLM rewrites, "
                 f"{out['rejected']} rejected by the checks; standalone questions changed: {out['standalone_changed']}")
    return "\n".join(lines)
