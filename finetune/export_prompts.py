"""Export the generation prompts of a golden split, for an open model to answer elsewhere (e.g. on a Kaggle GPU).

Run: uv run python finetune/export_prompts.py [--split dev]

Offline and free: the plans come from the recorded planner outputs and the passages from the pinned eval index,
exactly as `ledgerlens eval answers --mode replay` rebuilds them. The passages are checked against the recorded
gpt-4o-mini run, so the open model answers from the SAME passages and only the generator differs.

Writes (under data/finetune/<split>/, git-ignored):
  kaggle/prompts.jsonl   {"id", "messages"}: one line per question that reaches generation (upload this)
  local.json             per question: the passages, or the refusal that happened before generation (for grading)
"""
import argparse
import json

from ledgerlens import config
from ledgerlens.answer import prompt
from ledgerlens.evaluation import end_to_end as e2e
from ledgerlens.evaluation.retrieval import golden
from ledgerlens.platform.trace import Trace


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="dev", choices=["dev", "test2"])
    args = ap.parse_args()

    items = golden(args.split)
    recorded = {r["id"]: r for r in json.loads(e2e.replay_path(args.split).read_text())["rows"]}
    pipe = e2e.eval_pipeline("openai", offline=True)
    out = config.DATA_DIR / "finetune" / args.split
    (out / "kaggle").mkdir(parents=True, exist_ok=True)

    local, lines, bad = {}, [], []
    for x in items:
        p = pipe.planner.plan(x["question"])
        if p.route != "answer":
            text = prompt.router_refusal(p.route, pipe.planner.catalog.names(), p.unsupported_companies)
            local[x["id"]] = {"refused_by": f"router:{p.route}", "text": text, "hits": []}
            continue
        ps = pipe.passages(x["question"], p, Trace("export"))
        if [h["id"] for h in ps.hits] != recorded[x["id"]]["hit_ids"]:
            bad.append(x["id"])
        if ps.blocked:
            local[x["id"]] = {"refused_by": "relevance_floor", "text": prompt.REFUSAL, "hits": ps.hits}
            continue
        local[x["id"]] = {"refused_by": None, "text": None, "hits": ps.hits}
        lines.append(json.dumps({"id": x["id"], "messages": prompt.messages(x["question"], ps.hits)}))

    if bad:
        raise SystemExit(f"passages differ from the recorded run for {len(bad)} questions ({', '.join(bad[:5])}...): "
                         "the comparison with gpt-4o-mini would not be like for like")
    (out / "kaggle" / "prompts.jsonl").write_text("\n".join(lines) + "\n")
    (out / "local.json").write_text(json.dumps(local))
    print(f"{args.split}: {len(items)} questions, {len(lines)} prompts to generate, "
          f"{len(items) - len(lines)} refused before generation (router or relevance floor)")
    print(f"upload: {config.display_path(out / 'kaggle' / 'prompts.jsonl')}")


if __name__ == "__main__":
    main()
