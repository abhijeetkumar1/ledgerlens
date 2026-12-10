"""Grade an open model's answers (finetune/kaggle/generate) exactly like `ledgerlens eval answers`, next to
gpt-4o-mini's recorded answers on the same passages and with the same judge.

Run: uv run python finetune/grade_answers.py answers.jsonl [--split dev] [--label qwen2.5-7b]

Correctness and faithfulness by JUDGE_MODEL (the API, cached after the first run); the grounding check
(guardrails.output.check_answer: citations valid, every number in a cited passage) in code, for both models.
Rows -> data/eval/results/<split>_<label>_<judge>.json (scripts/compare_runs.py takes two of them for a paired test).
"""
import argparse
import json
from pathlib import Path

from ledgerlens import config
from ledgerlens.answer import prompt
from ledgerlens.evaluation import end_to_end as e2e
from ledgerlens.evaluation.judges import source_line
from ledgerlens.evaluation.retrieval import golden
from ledgerlens.guardrails.output import check_answer


def grounding(rows: list[dict], local: dict) -> tuple[int, int]:
    """(passed, checked) over the answers that were generated and not refusals."""
    checked = [r for r in rows if local[r["id"]]["refused_by"] is None and not r["refused"]]
    ok = sum(check_answer(r["answer"], [h["text"] for h in local[r["id"]]["hits"]])["passed"] for r in checked)
    return ok, len(checked)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("answers", type=Path)
    ap.add_argument("--split", default="dev", choices=["dev", "test2"])
    ap.add_argument("--label", default="qwen2.5-7b")
    ap.add_argument("--judge", default=config.JUDGE_MODEL)
    args = ap.parse_args()

    items = golden(args.split)
    local = json.loads((config.DATA_DIR / "finetune" / args.split / "local.json").read_text())
    got = {r["id"]: r for r in (json.loads(line) for line in args.answers.read_text().splitlines() if line.strip())}
    missing = [x["id"] for x in items if local[x["id"]]["refused_by"] is None and x["id"] not in got]
    if missing:
        raise SystemExit(f"{len(missing)} answers missing ({', '.join(missing[:5])}...): wrong file or split?")

    rows = []
    for x in items:
        q, g = local[x["id"]], got.get(x["id"], {})
        text = q["text"] if q["refused_by"] else g["answer"]
        rows.append({"id": x["id"], "answer": text,
                     "refused": bool(q["refused_by"]) or prompt.is_refusal(text) or prompt.is_router_refusal(text),
                     "refused_by": q["refused_by"] or ("llm" if prompt.is_refusal(text) else None),
                     "hit_ids": [h["id"] for h in q["hits"]], "passages": [source_line(h) for h in q["hits"]],
                     "prompt_tokens": g.get("input_tokens", 0), "cost_usd": 0.0, "latency_s": g.get("seconds", 0.0)})

    print(f"grading {len(rows)} {args.split} answers ({args.label}) with {args.judge}...")
    e2e.grade(items, rows, e2e.judge_llm(args.judge))
    s = e2e.summarize(items, rows)
    print("\n" + e2e.report(items, rows, s, f"{args.split} {args.label} judge={args.judge}"))

    base_path = e2e.baseline_path(args.split, args.judge)
    base = json.loads(base_path.read_text())["metrics"] if base_path.exists() else {}
    recorded = [{"id": r["id"], "answer": r["answer"], "refused": r["refused"]}
                for r in json.loads(e2e.replay_path(args.split).read_text())["rows"]]
    ok, n = grounding(rows, local)
    ok_b, n_b = grounding(recorded, local)
    print(f"\n{'':22s}{'gpt-4o-mini (recorded)':>24s}{args.label:>16s}")
    for m in ("correct", "faithfulness", "refused_ok", "false_refusals"):
        b, c = base.get(m), s.get(m)
        print(f"{m:22s}{'-' if b is None else f'{b:.3f}' if isinstance(b, float) else b:>24}"
              f"{'-' if c is None else f'{c:.3f}' if isinstance(c, float) else c:>16}")
    print(f"{'grounding passed':22s}{f'{ok_b}/{n_b}':>24s}{f'{ok}/{n}':>16s}")
    if not base:
        print(f"(no {base_path.name}: gpt-4o-mini column empty for this judge)")

    out = config.DATA_DIR / "eval" / "results" / f"{args.split}_{args.label}_{args.judge}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"\nanswers and verdicts -> {config.display_path(out)}")


if __name__ == "__main__":
    main()
