"""Probe queries with verified relevant chunks (rag-mastery Phase 2): a fast sanity instrument, not an evaluation set.

A chunk is relevant to a probe if its id starts with `prefix` AND its text matches `pattern` (eval/probes.json).
Kinds: "keyword" = hinges on an exact name/term; "semantic" = paraphrase, few shared words; "numeric" = a figure.
A probe with no relevant chunk is an error: either the pattern or the ingest is broken.
"""
import json
import re
from pathlib import Path

from ledgerlens import config
from ledgerlens.retrieval.retriever import Retriever

K = 6


def load() -> list[dict]:
    return json.loads((config.EVAL_DIR / "probes.json").read_text())


def relevant_ids(probes: list[dict], rows: list[dict]) -> list[set[str]]:
    out = []
    for p in probes:
        ids = {r["id"] for r in rows if r["id"].startswith(p["prefix"]) and re.search(p["pattern"], r["text"], re.IGNORECASE)}
        if not ids:
            raise ValueError(f"probe has no relevant chunk, fix its pattern or the ingest: {p['query']!r}")
        out.append(ids)
    return out


def run(R: Retriever) -> dict:
    """Per probe, for both configs: rank of the first relevant chunk in the top K (None = miss)."""
    probes = load()
    rel = relevant_ids(probes, R.rows)
    out = {}
    for cfg, rerank in {"rrf": False, "rerank": True}.items():
        ranks = []
        for p, ids in zip(probes, rel):
            got = [h["id"] for h in R.search(p["query"], K, rerank=rerank)]
            ranks.append(next((r for r, i in enumerate(got, 1) if i in ids), None))
        out[cfg] = {"ranks": ranks, "hit": sum(r is not None for r in ranks) / len(ranks),
                    "mrr": sum(1 / r for r in ranks if r) / len(ranks)}
    out["queries"] = [p["query"] for p in probes]
    return out


def baseline_path(provider: str) -> Path:
    return config.EVAL_DIR / f"baseline_probes_{provider}.json"


def compare(out: dict, baseline: dict) -> list[str]:
    """Every probe's rank, in both configs, must match (a probe moving from rank 1 to 2 is a change worth seeing)."""
    if out["queries"] != baseline["queries"]:
        return ["probe set changed (eval/probes.json): re-record the baseline"]
    return [f"{cfg:6s} {q[:50]!r}: baseline rank {a}, now {b}"
            for cfg in ("rrf", "rerank")
            for q, a, b in zip(out["queries"], baseline[cfg]["ranks"], out[cfg]["ranks"]) if a != b]
