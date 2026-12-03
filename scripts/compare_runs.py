"""Paired comparison of two graded runs on the same questions (e.g. the held-out test3 run: hybrid vs pipeline).

Run: uv run python scripts/compare_runs.py data/eval/results/test3_pipeline_....json data/eval/results/test3_hybrid_....json
     [--split test3] [--save eval/test3_hybrid_vs_pipeline.json]

Paired bootstrap over the answerable questions: the difference B − A in correctness, its 95% CI, and P(diff ≤ 0).
Pairing matters: both runs answer the SAME questions, so most of the question-to-question variance cancels.
"""
import argparse
import json
from pathlib import Path

from ledgerlens.evaluation.agentic import items
from ledgerlens.evaluation.metrics import paired_bootstrap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--split", default="test3")
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    xs = {x["id"]: x for x in items(args.split)}
    A = {r["id"]: r for r in json.loads(args.a.read_text())}
    B = {r["id"]: r for r in json.loads(args.b.read_text())}
    ids = [i for i in xs if xs[i]["expected"] == "answer"]
    out = {"a": args.a.name, "b": args.b.name, "split": args.split, "n_answerable": len(ids), "slices": {}}
    for name, sel in [("all", ids), *[(t, [i for i in ids if xs[i]["type"] == t])
                                      for t in sorted({xs[i]["type"] for i in ids})]]:
        a, b = [A[i]["correct"] for i in sel], [B[i]["correct"] for i in sel]
        d, lo, hi, p = paired_bootstrap(a, b)
        out["slices"][name] = {"n": len(sel), "a": sum(a) / len(a), "b": sum(b) / len(b), "diff": d,
                               "ci95": [lo, hi], "p_diff_le_0": p}
        print(f"{name:11s} n={len(sel):2d}  A {sum(a) / len(a):.3f}  B {sum(b) / len(b):.3f}  "
              f"diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  P(diff<=0) {p:.3f}")
    for k in ("cost_usd", "latency_s"):
        ma, mb = (sum(R[i][k] for i in xs) / len(xs) for R in (A, B))
        out[k] = {"a": ma, "b": mb}
        print(f"{k:11s} A {ma:.5f}  B {mb:.5f}  (x{mb / ma:.2f})")
    out["changed"] = [{"id": i, "a": A[i]["verdict"], "b": B[i]["verdict"], "route_b": B[i].get("route"),
                       "question": xs[i]["question"]} for i in ids if A[i]["correct"] != B[i]["correct"]]
    for c in out["changed"]:
        print(f"  {c['a']:>17s} -> {c['b']:17s} [{c['route_b']}] {c['question'][:80]}")
    if args.save:
        args.save.write_text(json.dumps(out, indent=1) + "\n")
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
