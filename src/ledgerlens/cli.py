"""`ledgerlens` command line. Subcommands are filled in as modules are migrated from rag-mastery."""
import argparse
import json
import sys


def cmd_ingest(args) -> None:
    from ledgerlens.embeddings import Embedder
    from ledgerlens.ingest.edgar import Edgar
    from ledgerlens.ingest.pipeline import ingest
    from ledgerlens.workspace import Workspace

    embedder = Embedder()
    results = ingest([t.upper() for t in args.tickers], args.years, Workspace(), embedder, Edgar())
    n = {a: sum(r.action == a for r in results) for a in ("indexed", "embedded", "skipped")}
    print(f"\n{len(results)} filings ({embedder.model}): " + ", ".join(f"{v} {k}" for k, v in n.items()))


def _eval_retriever_setup(provider: str):
    from ledgerlens import config
    from ledgerlens.evaluation import retrieval as ev
    from ledgerlens.ingest.edgar import Edgar
    from ledgerlens.ingest.pipeline import ingest_filings

    ws, embedder = ev.eval_workspace(), ev.eval_embedder(provider)
    print(f"eval corpus -> {ws.root} ({embedder.model}{', offline cache' if embedder.offline else ''})")
    results = ingest_filings(ev.corpus_filings(), ws, embedder, Edgar() if config.SEC_USER_AGENT else None)
    if any(r.action != "skipped" for r in results):
        ws.reopen_store()  # search what later runs will see (see Workspace.reopen_store)
    return ws, embedder


def cmd_eval_retrieval(args) -> None:
    from ledgerlens.evaluation import retrieval as ev

    ws, embedder = _eval_retriever_setup(args.embed)
    out = ev.run(ws, embedder, args.split)
    print("\n" + ev.report(out))
    _gate(ev.baseline_path(args.embed, args.split), {k: v for k, v in out.items() if k != "_per_q"},
          lambda base: ev.compare(out["results"], base), args.save_baseline)


def _gate(path, out: dict, compare, save: bool) -> None:
    """Record `out` as the baseline, or compare with the stored one and exit 1 on any difference."""
    if save:
        path.write_text(json.dumps(out, indent=1) + "\n")
        print(f"\nsaved baseline {path.name}")
        return
    if not path.exists():
        raise SystemExit(f"\nno baseline {path.name}: rerun with --save-baseline to record one")
    diffs = compare(json.loads(path.read_text()))
    if diffs:
        print(f"\nGATE FAILED: {len(diffs)} differences vs {path.name}\n  " + "\n  ".join(diffs))
        sys.exit(1)
    print(f"\ngate passed: every result matches {path.name}")


def cmd_eval_probes(args) -> None:
    from ledgerlens.evaluation import probes
    from ledgerlens.retrieval.retriever import Retriever

    ws, embedder = _eval_retriever_setup(args.embed)
    R = Retriever(ws, embedder, "structctx350")
    R.warmup()
    out = probes.run(R)
    print(f"\n{'probe':58s} {'rrf':>4s} {'rerank':>6s}")
    for q, a, b in zip(out["queries"], out["rrf"]["ranks"], out["rerank"]["ranks"]):
        print(f"{q[:58]:58s} {a or '-':>4} {b or '-':>6}")
    for cfg in ("rrf", "rerank"):
        print(f"{cfg:6s} hit@{probes.K} {out[cfg]['hit']:.2f}  MRR {out[cfg]['mrr']:.3f}")
    _gate(probes.baseline_path(args.embed), out, lambda base: probes.compare(out, base), args.save_baseline)


def main() -> None:
    parser = argparse.ArgumentParser(prog="ledgerlens")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="download and index the latest 10-K filings of tickers (idempotent)")
    p.add_argument("tickers", nargs="+")
    p.add_argument("--years", type=int, default=2, help="how many of the latest 10-Ks per ticker")
    p.set_defaults(fn=cmd_ingest)

    ev = sub.add_parser("eval", help="regression gates over the pinned eval corpus").add_subparsers(dest="what", required=True)
    for name, fn, help_ in [("retrieval", cmd_eval_retrieval, "golden-set retrieval metrics vs the stored baseline"),
                            ("probes", cmd_eval_probes, "the Phase 2 probe queries")]:
        e = ev.add_parser(name, help=help_)
        e.add_argument("--embed", choices=["hf", "openai"], default="hf",
                       help="openai = reproduce rag-mastery's numbers from the copied embedding cache (no API calls)")
        if name == "retrieval":
            e.add_argument("--split", default="dev", choices=["dev", "test", "test2", "test3"])
        e.add_argument("--save-baseline", action="store_true", help="record this run as the baseline")
        e.set_defaults(fn=fn)

    sub.add_parser("serve", help="run the API (not migrated yet)").set_defaults(fn=None)
    args = parser.parse_args()
    if args.fn is None:
        raise SystemExit(f"'{args.cmd}' is not migrated yet")
    args.fn(args)


if __name__ == "__main__":
    main()
