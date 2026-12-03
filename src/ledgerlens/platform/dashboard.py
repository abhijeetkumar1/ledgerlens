"""Operations metrics from the service's traces, feedback and online-eval scores (the UI's dashboard page renders them).

What a RAG service dashboard shows, and why each one:
  volume, latency p50/p95, time to first token     is it up, is it fast (users feel p95 and TTFT, not the mean)
  latency per stage                                where the time goes (what to optimize or cache)
  cost per request, per stage                      is spend on budget, which stage spends it
  outcomes: answered / refused (by reason) / error a refusal spike = a broken router or retriever, not "safer"
  output checks pass rate                          ungrounded numbers trending up = a model or index regression
  degraded rate, by dependency                     fallbacks hide outages from users, so they must show up here
  cache hit rate, route mix                        is the cache earning its memory; how much goes to the agent
  score drift (PSI of the best rerank score)       traffic or retrieval changing: recent window vs earlier
  feedback: thumbs-down answers + their traces     the cheapest label source: golden-set candidates
  online eval (judge scores on sampled answers)    faithfulness on real questions, not the golden set
Production: Prometheus (/metrics) + Grafana for time series, a trace backend (Phoenix) for drill-down. This is the
same numbers from the JSONL files, so it works with no infrastructure.
"""
import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from ledgerlens import config
from ledgerlens.platform.telemetry import TOTAL_SPANS
from ledgerlens.platform.trace import load_traces


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def load(since: date | None = None, until: date | None = None, exclude_tags: set[str] = frozenset()) -> dict:
    traces = [t for t in load_traces("ask") if (t["attrs"].get("tag") or "-") not in exclude_tags
              and (since is None or t["started_at"][:10] >= since.isoformat())
              and (until is None or t["started_at"][:10] <= until.isoformat())]
    return {"traces": traces, "feedback": jsonl(config.DATA_DIR / "feedback" / "feedback.jsonl"),
            "scores": jsonl(config.DATA_DIR / "online_eval" / "scores.jsonl")}


def tags() -> list[str]:
    return sorted({t["attrs"].get("tag") or "-" for t in load_traces("ask")})


def pct(xs, q) -> float | None:
    return float(np.percentile(xs, q)) if len(xs) else None


def psi(baseline: list[float], current: list[float], bins: int = 10) -> float | None:
    """Population Stability Index over the baseline's deciles: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large."""
    if len(baseline) < 20 or len(current) < 20:
        return None
    edges = np.unique(np.percentile(baseline, np.linspace(0, 100, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    b = np.clip(np.histogram(baseline, edges)[0] / len(baseline), 1e-4, None)
    c = np.clip(np.histogram(current, edges)[0] / len(current), 1e-4, None)
    return float(((c - b) * np.log(c / b)).sum())


def best_score(t: dict) -> float | None:
    for s in t["spans"]:
        if s["name"] == "relevance_floor" and isinstance(s["attrs"].get("best_score"), int | float):
            return s["attrs"]["best_score"]
    return None


def compute(traces: list[dict], feedback: list[dict] = (), scores: list[dict] = (), recent_days: int = 7) -> dict:
    n = len(traces)
    rate = (lambda k: k / n) if n else (lambda k: None)
    lat = [t["duration_ms"] / 1000 for t in traces]
    ttft = [t["attrs"]["ttft_ms"] / 1000 for t in traces if t["attrs"].get("ttft_ms") is not None]
    outcomes = Counter(t["attrs"].get("outcome", "answered") for t in traces)
    fresh = [t for t in traces if t["attrs"].get("outcome") == "answered" and t["attrs"].get("cache") != "hit"]
    checked = [t for t in fresh if t["attrs"].get("checks_passed") is not None]
    stages: dict[str, list[float]] = {}
    stage_cost: Counter = Counter()
    for t in traces:
        for s in t["spans"]:
            stages.setdefault(s["name"], []).append(s.get("duration_ms", 0))
            if s["name"] not in TOTAL_SPANS:
                stage_cost[s["name"]] += s["attrs"].get("cost_usd") or 0
    # drift: the best rerank score of fresh answers, the last `recent_days` vs everything before
    cut = (date.fromisoformat(max(t["started_at"][:10] for t in traces)) - timedelta(days=recent_days - 1)).isoformat() \
        if traces else ""
    scored = [(t["started_at"][:10], best_score(t)) for t in fresh]
    base = [s for d, s in scored if s is not None and d < cut]
    recent = [s for d, s in scored if s is not None and d >= cut]
    by_id = {t["trace_id"]: t for t in traces}
    ids = set(by_id)
    fb = [f for f in feedback if f["trace_id"] in ids]
    sc = [s for s in scores if s["trace_id"] in ids]
    return {
        "n": n, "days": sorted({t["started_at"][:10] for t in traces}),
        "latency_p50": pct(lat, 50), "latency_p95": pct(lat, 95), "ttft_p50": pct(ttft, 50), "ttft_p95": pct(ttft, 95),
        "cost_total": sum(t["attrs"].get("cost_usd") or 0 for t in traces),
        "cost_per_request": rate(sum(t["attrs"].get("cost_usd") or 0 for t in traces)),
        "outcomes": dict(outcomes.most_common()),
        "refusal_rate": rate(sum(v for k, v in outcomes.items() if k.startswith("refused"))),
        "error_rate": rate(outcomes.get("error", 0)),
        "checks_pass_rate": sum(bool(t["attrs"]["checks_passed"]) for t in checked) / len(checked) if checked else None,
        "degraded_rate": rate(sum(bool(t["attrs"].get("degraded")) for t in traces)),
        "degraded": dict(Counter(d for t in traces for d in (t["attrs"].get("degraded") or []))),
        "cache_hit_rate": rate(sum(t["attrs"].get("cache") == "hit" for t in traces)),
        "routes": dict(Counter(t["attrs"].get("route") or "none" for t in traces)),
        "stages": {k: {"p50_ms": pct(v, 50), "p95_ms": pct(v, 95), "n": len(v)} for k, v in stages.items()},
        "stage_cost": {k: v for k, v in stage_cost.items() if v > 0},
        "drift": {"psi": psi(base, recent), "baseline": base, "recent": recent, "since": cut},
        "feedback": dict(Counter(f["rating"] for f in fb)),
        "thumbs_down": [{**f, "question": by_id[f["trace_id"]]["attrs"].get("question"),
                         "answer": by_id[f["trace_id"]]["attrs"].get("answer")} for f in fb if f["rating"] == "down"],
        "online": {"n": len(sc), "faithfulness": sum(s["faithfulness"] for s in sc) / len(sc) if sc else None,
                   "low": [s for s in sc if s["faithfulness"] < 1]},
    }
