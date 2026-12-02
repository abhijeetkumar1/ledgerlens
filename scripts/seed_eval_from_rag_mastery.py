"""Copy what the offline (reproduction) evals need out of rag-mastery, which stays read-only. Idempotent.

Run: uv run python scripts/seed_eval_from_rag_mastery.py ~/Personal/rag-mastery

  1. text-embedding-3-small vectors: eval corpus chunks, golden questions, probes   (.cache/embeddings)
     rag-mastery's Phase 5 numbers were measured with these vectors; serving the very same ones (same cache key,
     sha256(model::text)) reproduces them exactly, with no API call and no drift from a newer model snapshot.
  2. the replay fixture: Phase 5's recorded test2 answers, plans and passage ids     (eval/replay_test2.json)
  3. planner outputs (gpt-4o-mini) and the sub-question vectors they lead to          (.cache/chat_json, embeddings)
  4. the gpt-4.1 judge verdicts on the recorded answers                               (.cache/chat_json)
Steps 3-4 run the planner and the replay grading once with LLM(seed_from=rag-mastery's cache), which copies exactly
the entries they read. Afterwards `ledgerlens eval retrieval --embed openai` and `ledgerlens eval answers --mode
replay` run offline: a missing entry is an error, never an API call.
"""
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

from ledgerlens import config
from ledgerlens.embeddings import Embedder, query_prefix
from ledgerlens.evaluation import end_to_end as e2e
from ledgerlens.evaluation import probes
from ledgerlens.evaluation.retrieval import EMBED_MODELS, corpus_filings, golden
from ledgerlens.ingest.chunks import build_rows
from ledgerlens.ingest.contextual import company_name
from ledgerlens.ingest.edgar import Edgar
from ledgerlens.ingest.parse import structure_filing
from ledgerlens.workspace import DENSE_SETS

REPLAY = {"dev": "P5 structctx350", "test2": "P5 structctx350"}  # split: the recorded pipeline replayed


def copy_embeddings(emb: Embedder, src: Path, texts: list[str]) -> dict:
    out = {"copied": 0, "already_present": 0, "missing": 0}
    for t in dict.fromkeys(texts):
        dst = emb._cache_path(t)
        if dst.exists():
            out["already_present"] += 1
        elif (s := src / dst.name).exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s, dst)
            out["copied"] += 1
        else:
            out["missing"] += 1
    return out


def replay_fixture(rm: Path, split: str, pipeline_name: str) -> dict:
    """The recorded answers (results/<split>_answers.json) + their plans (traces), trimmed to what replay needs."""
    answers = rm / "phase5_advanced_indexing/results" / f"{split}_answers.json"
    rows = json.loads(answers.read_text())[pipeline_name]
    index = pipeline_name.split(" ", 1)[1]
    # the run that produced the answers file: the latest trace per question written BEFORE the file (later traces
    # are reruns, e.g. after an index rebuild)
    cutoff = datetime.fromtimestamp(answers.stat().st_mtime, UTC).strftime("%Y-%m-%dT%H:%M:%S")
    plans = {}
    for f in sorted((rm / "data/traces").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            t = json.loads(line)
            a = t["attrs"]
            if (t["name"] == "ask_v5" and a.get("tag") == f"eval:{split}" and a.get("index") == index
                    and t["started_at"] <= cutoff):
                plan = next(s["attrs"] for s in t["spans"] if s["name"] == "plan")
                plans[a["question"]] = {"route": plan["route"], "overrides": plan["overrides"],
                                        "sub_questions": plan["sub_questions"]}  # the latest run wins
    items = {x["id"]: x for x in golden(split)}
    keep = ("id", "answer", "refused", "refused_by", "hit_ids", "prompt_tokens", "cost_usd", "latency_s", "verdict")
    return {"source": f"rag-mastery phase5_advanced_indexing/results/{split}_answers.json [{pipeline_name}] + traces",
            "generator": e2e.REPLAY_GENERATOR, "judge": e2e.REPLAY_JUDGE, "today": str(e2e.EVAL_TODAY),
            "rows": [{**{k: r[k] for k in keep}, "plan": plans[items[r["id"]]["question"]]} for r in rows]}


def main() -> None:
    rm = Path(sys.argv[1]).expanduser()
    emb = Embedder("openai", EMBED_MODELS["openai"], offline=True)
    texts = []
    edgar = Edgar()
    for f in corpus_filings():
        rows = build_rows({**f.to_dict(), "company": company_name(f.ticker)}, structure_filing(edgar.download(f)))
        texts += [r["text"] for s in DENSE_SETS for r in rows[s]]
    prefix = query_prefix(emb.model)
    queries = [x["question"] for split in ("dev", "test", "test2", "test3") for x in golden(split)]
    queries += [p["query"] for p in probes.load()]
    print("embeddings (corpus + questions):", copy_embeddings(emb, rm / ".cache/embeddings", texts + [prefix + q for q in queries]))

    for split, name in REPLAY.items():
        path = e2e.replay_path(split)
        path.write_text(json.dumps(replay_fixture(rm, split, name), indent=1) + "\n")
        print(f"replay fixture -> {path.relative_to(config.ROOT)}")

        # the planner, through the cache: copies its entries; then the sub-question vectors those plans need
        pipe = e2e.eval_pipeline("openai", offline=True, seed_from=rm / ".cache/chat_json")
        items = golden(split)
        subs = [s["question"] for x in items for s in pipe.planner.plan(x["question"]).sub_questions]
        print("embeddings (sub-questions):", copy_embeddings(emb, rm / ".cache/embeddings", [prefix + q for q in subs]))

        judge = e2e.judge_llm(e2e.REPLAY_JUDGE, offline=True, seed_from=rm / ".cache/chat_json")
        rows, bad = e2e.replay(pipe, items, split)
        e2e.grade(items, rows, judge, log=lambda *a: None)
        print(f"judge verdicts ({e2e.REPLAY_JUDGE}) copied for {len(rows)} answers; replay mismatches: {len(bad)}")


if __name__ == "__main__":
    main()
