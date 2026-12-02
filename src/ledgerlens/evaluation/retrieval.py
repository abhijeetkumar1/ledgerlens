"""Retrieval eval gate: the golden split over the pinned corpus (eval/corpus.json), in its own workspace.

For each index (structctx350; parent-child, scored on the PARENTS, what the LLM reads; parent-child@3 = 3 parents,
about the token budget of 6 chunks) and each config (rrf = hybrid without reranker, rerank = + cross-encoder):
hit, recall, MRR, nDCG @6 over the answerable questions, the prompt tokens of the passages, and entity coverage on
comparison questions. Compared with a stored baseline; any difference fails the gate.
The planner config ("plan") arrives with the query package (migration step 2).
"""
import json
from pathlib import Path

from ledgerlens import config
from ledgerlens.embeddings import Embedder
from ledgerlens.evaluation import labels
from ledgerlens.evaluation.metrics import METRICS, bootstrap_ci
from ledgerlens.ingest.chunking import count_tokens
from ledgerlens.ingest.edgar import Edgar, Filing
from ledgerlens.ingest.pipeline import ingest_filings
from ledgerlens.retrieval.retriever import Retriever
from ledgerlens.workspace import Workspace

K = 6
SPECS = ["structctx350", "parent-child", "parent-child@3"]
CONFIGS = {"rrf": False, "rerank": True}
EMBED_MODELS = {"hf": config.EMBED_MODEL if config.EMBED_PROVIDER == "hf" else "BAAI/bge-small-en-v1.5",
                "openai": "text-embedding-3-small"}


def eval_workspace() -> Workspace:
    # exact search: the gate compares to stored numbers with no tolerance, so dense rankings must be deterministic
    return Workspace(config.DATA_DIR / "eval", prefix="eval_", exact=True)


def eval_embedder(provider: str) -> Embedder:
    # openai is the reproduction of rag-mastery's numbers: served from the copied cache only, never the API
    return Embedder(provider, EMBED_MODELS[provider], offline=provider == "openai")


def setup_eval_index(provider: str, log=print) -> tuple[Workspace, Embedder]:
    """The pinned eval corpus, indexed for this embedder (idempotent: a no-op once built)."""
    ws, embedder = eval_workspace(), eval_embedder(provider)
    log(f"eval corpus -> {ws.root} ({embedder.model}{', offline cache' if embedder.offline else ''})")
    results = ingest_filings(corpus_filings(), ws, embedder, Edgar() if config.SEC_USER_AGENT else None, log=log)
    if any(r.action != "skipped" for r in results):
        ws.reopen_store()  # search what later runs will see (see Workspace.reopen_store)
    return ws, embedder


def corpus_filings(path: Path | None = None) -> list[Filing]:
    path = path or config.EVAL_DIR / "corpus.json"
    out = []
    for d in json.loads(path.read_text())["filings"]:
        cik = int(d["url"].split("/edgar/data/")[1].split("/")[0])
        out.append(Filing(d["ticker"], cik, "", d["accession"], d["filing_date"], d["period_end"], d["primary_doc"]))
    return out


def golden(split: str) -> list[dict]:
    return [json.loads(line) for line in (config.EVAL_DIR / f"golden_{split}.jsonl").read_text().splitlines()]


def baseline_path(provider: str, split: str) -> Path:
    suffix = "" if provider == "openai" else f"_{provider}"
    return config.EVAL_DIR / f"baseline_retrieval_{split}{suffix}.json"


def run(ws: Workspace, embedder: Embedder, split: str = "dev", log=print) -> dict:
    """-> {"index|config": {hit, recall, mrr, ndcg, tokens, coverage}}, plus per-question lists under "_per_q"."""
    items = [x for x in golden(split) if x["expected"] == "answer"]
    results, per_q_all = {}, {}
    retrievers: dict[str, Retriever] = {}
    for spec in SPECS:
        name, _, k = spec.partition("@")
        k = int(k) if k else K
        if name not in retrievers:
            retrievers[name] = Retriever(ws, embedder, name)
            retrievers[name].warmup()
        R = retrievers[name]
        rows = list(R.parents.values()) if R.parents else R.rows
        rel = [labels.relabel(x, rows) for x in items]
        log(f"{spec}: labels {sum(map(len, rel)) / len(rel):.1f}/question, {sum(not r for r in rel)} without")
        for cfg, rerank in CONFIGS.items():
            hits = [R.retrieve(x["question"], k=k, rerank=rerank) for x in items]
            ids = [[h["id"] for h in hs] for hs in hits]
            per_q = {m: [f(i, r, K) for i, r in zip(ids, rel)] for m, f in METRICS.items()}
            per_q["tokens"] = [sum(count_tokens(h["text"]) for h in hs[:K]) for hs in hits]
            cov = sum(bool(set(i) & set(v)) for x, i in zip(items, ids) if x["type"] == "comparison"
                      for v in labels.relabel_by_ticker(x, rows).values())
            results[f"{spec}|{cfg}"] = {**{m: sum(v) / len(v) for m, v in per_q.items()}, "coverage": cov}
            per_q_all[f"{spec}|{cfg}"] = per_q
    return {"split": split, "n_questions": len(items), "embed_model": embedder.model, "rerank_model": config.RERANK_MODEL,
            "results": results, "_per_q": per_q_all}


def report(out: dict) -> str:
    lines = [(f"{out['split']}: {out['n_questions']} answerable questions, @{K}, mean [95% bootstrap CI], "
             f"embed={out['embed_model']}")]
    lines.append(f"{'index|config':22s} " + " ".join(f"{m:>17s}" for m in METRICS) + f" {'ctx tokens':>10s} {'coverage':>8s}")
    for key, per_q in out["_per_q"].items():
        cells = []
        for m in METRICS:
            mean, lo, hi = bootstrap_ci(per_q[m])
            cells.append(f"{mean:.3f} [{lo:.2f},{hi:.2f}]")
        r = out["results"][key]
        lines.append(f"{key:22s} " + " ".join(f"{c:>17s}" for c in cells) + f" {r['tokens']:>10.1f} {r['coverage']:>8}")
    return "\n".join(lines)


def compare(results: dict, baseline: dict, tol: float = 1e-9) -> list[str]:
    """Every metric of every baseline row must match. Returns the differences (empty = gate passes)."""
    diffs = []
    for key, want in baseline["results"].items():
        got = results.get(key)
        if got is None:
            diffs.append(f"{key}: missing")
            continue
        for m, w in want.items():
            g = got.get(m)
            if g is None or abs(g - w) > tol:
                diffs.append(f"{key:22s} {m:8s} baseline {w:.4f}  now {g if g is None else round(g, 4)}"
                             + ("" if g is None else f"  ({g - w:+.4f})"))
    return diffs
