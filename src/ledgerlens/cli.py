"""`ledgerlens` command line. Subcommands are filled in as modules are migrated from rag-mastery."""
import argparse
import json
import os
import sys
from pathlib import Path


def cmd_ingest(args) -> None:
    from ledgerlens import config
    from ledgerlens.embeddings import Embedder
    from ledgerlens.ingest.edgar import Edgar
    from ledgerlens.ingest.pipeline import ingest
    from ledgerlens.llm import LLM
    from ledgerlens.workspace import Workspace

    embedder = Embedder()
    llm = None if args.no_relations else LLM(config.PLANNER_MODEL)
    results = ingest([t.upper() for t in args.tickers], args.years, Workspace(), embedder, Edgar(), llm=llm)
    n = {a: sum(r.action == a for r in results) for a in ("indexed", "embedded", "skipped")}
    print(f"\n{len(results)} filings ({embedder.model}): " + ", ".join(f"{v} {k}" for k, v in n.items()))


def _eval_retriever_setup(provider: str):
    from ledgerlens.evaluation.retrieval import setup_eval_index

    return setup_eval_index(provider)


def cmd_eval_retrieval(args) -> None:
    from ledgerlens.evaluation import retrieval as ev

    ws, embedder = _eval_retriever_setup(args.embed)
    out = ev.run(ws, embedder, args.split)
    print("\n" + ev.report(out))
    _gate(ev.baseline_path(args.embed, args.split), {k: v for k, v in out.items() if k != "_per_q"},
          lambda base: ev.compare(out["results"], base), args.save_baseline)


def cmd_ask(args) -> None:
    from ledgerlens.answer.pipeline import build_pipeline
    from ledgerlens.guardrails.output import CITE_RE
    from ledgerlens.platform import telemetry
    from ledgerlens.service import Service

    def progress(e: dict) -> None:
        if e.get("tool_calls"):
            print("  agent step {}: ".format(e["step"]) + "; ".join(
                f"{c['name']}({', '.join(f'{k}={v!r}' for k, v in c['args'].items() if v is not None)})"
                for c in e["tool_calls"]))
        elif e["node"] == "finalize":
            print(f"  agent stopped: {e['stop_reason']}")

    history = json.loads(Path(args.history).read_text()) if args.history else None
    r = Service(build_pipeline(args.index, args.k)).ask(
        args.question, mode=args.mode, emit=lambda k, d: progress(d) if k == "step" else None, history=history)
    telemetry.flush()
    if r.standalone_question:
        print(f"\nanswering: {r.standalone_question}")
    print(f"\n{r.answer}\n")
    if r.route:
        a = r.agent
        print(f"route: {r.route} ({r.route_reason})" + (f"; {a['steps']} steps, {a['tool_calls']} tool calls, "
                                                       f"stop: {a['stop_reason'] or 'answered'}" if a else ""))
    if r.plan and (r.plan["overrides"] or len(r.plan["sub_questions"]) > 1):
        print(f"plan ({r.plan['planner']}): " + " | ".join(f"{s['ticker'] or '*'} {s['filing_years'] or ''} {s['question']}"
                                                          for s in r.plan["sub_questions"]))
    cited = {int(n) for n in CITE_RE.findall(r.answer)}
    for s in r.sources:
        print(f" {'*' if s['n'] in cited else ' '}[{s['n']}] {s['score']:6.2f}  {s['ticker']} FY{s['fiscal_year']} "
              f"{s['item']:8s} {s['id']}")
    c = r.checks
    if c:
        notes = [f"{k} {c[k]}" for k in ("invalid_citations", "ungrounded_numbers", "pii_not_in_sources", "quarantined")
                 if c.get(k)] + (["uncited answer"] if c["uncited_answer"] else [])
        print(f"\nchecks: {'passed' if c['passed'] else 'WARNING'}" + (f" ({'; '.join(notes)})" if notes else "")
              + (f", derived {list(c['derived_numbers'])}" if c.get("derived_numbers") else ""))
    extra = [f"refused by {r.refused_by}" if r.refused_by else "", f"degraded: {', '.join(r.degraded)}" if r.degraded
             else "", f"PII redacted: {', '.join(r.pii_redacted)}" if r.pii_redacted else ""]
    print(f"{r.latency_ms / 1000:.2f}s   ${r.cost_usd:.5f}   trace {r.trace_id}   " + "   ".join(x for x in extra if x))
    if args.show_context:
        print(json.dumps(r.sources, indent=1))


def cmd_eval_guardrails(args) -> None:
    from ledgerlens.evaluation import guardrails as ev
    from ledgerlens.evaluation.retrieval import golden
    from ledgerlens.retrieval.retriever import Retriever

    ws, embedder = _eval_retriever_setup("hf")
    R = Retriever(ws, embedder, "structctx350")
    out = ev.run(R, [x["question"] for x in golden("dev")])
    print("\n" + ev.report(out))
    _gate(ev.baseline_path(), out, lambda base: ev.compare(out, base), args.save_baseline)


def cmd_eval_answers(args) -> None:
    from ledgerlens import config
    from ledgerlens.evaluation import end_to_end as e2e
    from ledgerlens.evaluation.retrieval import golden

    items = golden(args.split)
    judge_model = e2e.REPLAY_JUDGE if args.mode == "replay" else args.judge
    if args.mode != "live" and not e2e.replay_path(args.split).exists():
        raise SystemExit(f"no {e2e.replay_path(args.split).name}: run scripts/seed_eval_from_rag_mastery.py first")
    if args.save_baseline and args.mode != "regrade":
        raise SystemExit("--save-baseline: only --mode regrade records a baseline (graded FIXED answers)")
    if args.mode != "live" and (args.generator or args.effort):
        raise SystemExit("--generator/--effort: live mode only (replay and regrade use the recorded answers)")
    generator = args.generator or (config.CHAT_MODEL if args.mode == "live" else e2e.REPLAY_GENERATOR)
    effort = args.effort or (config.CHAT_REASONING_EFFORT if args.mode == "live" else None)
    pipe = e2e.eval_pipeline("openai", generator, offline=args.mode == "replay", reasoning_effort=effort)
    if args.mode == "live":
        print(f"answering {len(items)} {args.split} questions with {generator}" + (f" (effort {effort})" if effort else "") + "...")
        rows = e2e.run(pipe, items)
    else:
        rows, bad = e2e.replay(pipe, items, args.split)
        if bad:
            print(f"\nREPLAY FAILED: {len(bad)} differences from the recorded run\n  " + "\n  ".join(bad))
            sys.exit(1)
        print(f"replay: plans, passages and prompt sizes match the recorded run ({len(rows)} questions)")
    print(f"grading with {judge_model}...")
    e2e.grade(items, rows, e2e.judge_llm(judge_model, offline=args.mode == "replay"))
    summary = e2e.summarize(items, rows)
    print("\n" + e2e.report(items, rows, summary, f"{args.split} [{args.mode}] judge={judge_model}"))
    if args.mode == "regrade":
        agree, flips = e2e.agreement(items, rows)
        print(f"\nverdict agreement with the recorded {e2e.REPLAY_JUDGE} judge: {agree:.3f} ({len(flips)} differ)")
        print("\n".join(flips))
    tag = f"{generator}{'-' + effort if effort else ''}_" if args.mode == "live" else ""
    out = config.DATA_DIR / "eval" / "results" / f"{args.split}_{args.mode}_{tag}{judge_model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"\nanswers and verdicts -> {config.display_path(out)}")

    compare = e2e.compare_tolerant if args.mode == "live" else e2e.compare_exact
    record = {"split": args.split, "pipeline": "rag-mastery P5 structctx350 recorded answers", "judge": judge_model,
              "generator": generator, "metrics": summary}
    _gate(e2e.baseline_path(args.split, judge_model), record, lambda base: compare(summary, base), args.save_baseline)


def cmd_eval_routing(args) -> None:
    from ledgerlens.evaluation import agentic
    from ledgerlens.evaluation import end_to_end as e2e
    from ledgerlens.evaluation.retrieval import eval_workspace
    from ledgerlens.ingest.relations import extract_relations, load_relations
    from ledgerlens.llm import LLM

    pipe = e2e.eval_pipeline("openai", offline=True)
    r = agentic.routing(pipe, agentic.items("dev"))
    print(f"\nrouting: {r['to_agent']}/{len(r['routes'])} dev questions to the agent; "
          f"{len(r['mismatches'])} differ from the recorded Hybrid run")
    for i, why in r["reasons"].items():
        if r["routes"][i] == "agent":
            print(f"  agent  {i:14s} {why}")
    ws = eval_workspace()
    extract_relations(ws, LLM(e2e.REPLAY_GENERATOR, "openai", offline=True), log=lambda _: None)
    edges = load_relations(ws)
    rel = agentic.relations_diff(edges)
    print(f"relations: {len(edges)} edges extracted (from the cache); {len(rel)} differ from the recorded graph")
    diffs = [f"route {i}: recorded {a}, now {b}" for i, (a, b) in r["mismatches"].items()] + rel
    if diffs:
        print(f"\nGATE FAILED: {len(diffs)} differences\n  " + "\n  ".join(diffs))
        sys.exit(1)
    print("\ngate passed: routes = replay_hybrid_dev.json, relations = baseline_relations.json")


def cmd_eval_agent(args) -> None:
    from ledgerlens import config
    from ledgerlens.evaluation import agentic
    from ledgerlens.evaluation import end_to_end as e2e

    items = agentic.items(args.split)
    if args.save_baseline and args.mode != "regrade":
        raise SystemExit("--save-baseline: only --mode regrade records a baseline (graded FIXED answers)")
    if args.split == "test3" and (args.mode != "live" or args.save_baseline):
        raise SystemExit("test3 is held out: live runs only, reported once, never a baseline")
    if args.mode == "regrade":
        if not agentic.fixture_path(args.pipeline, args.split).exists():
            raise SystemExit(f"no recorded {args.pipeline} answers for {args.split}")
        rows, generator = agentic.recorded(args.pipeline, args.split, items), e2e.REPLAY_GENERATOR
    else:
        generator = args.generator or config.CHAT_MODEL
        pipe = agentic.eval_hybrid(generator)
        mode = {"hybrid": "auto", "agent": "agent", "pipeline": "pipeline"}[args.pipeline]
        print(f"answering {len(items)} {args.split} questions ({args.pipeline}, {generator})...")
        rows = agentic.run(pipe, items, mode)
    print(f"grading with {args.judge}...")
    e2e.grade(items, rows, e2e.judge_llm(args.judge))
    summary = agentic.summarize(items, rows)
    print("\n" + agentic.report(items, rows, summary, f"{args.split} {args.pipeline} [{args.mode}] judge={args.judge}"))
    if args.mode == "regrade":
        agree, flips = e2e.agreement(items, rows)
        print(f"\nverdict agreement with the recorded {e2e.REPLAY_JUDGE} verdicts: {agree:.3f} ({len(flips)} differ)")
        print("\n".join(flips))
    out = config.DATA_DIR / "eval" / "results" / f"{args.split}_{args.pipeline}_{args.mode}_{generator}_{args.judge}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"\nanswers and verdicts -> {config.display_path(out)}")
    if args.split == "test3":
        print("test3 is held out: no gate (compare runs with scripts/compare_runs.py)")
        return
    compare = agentic.compare_tolerant if args.mode == "live" else e2e.compare_exact
    record = {"split": args.split, "pipeline": f"rag-mastery Phase 6 {args.pipeline} recorded answers",
              "judge": args.judge, "generator": generator, "metrics": summary}
    _gate(agentic.baseline_path(args.pipeline, args.split, args.judge), record, lambda base: compare(summary, base),
          args.save_baseline)


def cmd_eval_online(args) -> None:
    from ledgerlens.evaluation import online

    todo, n_queue, n_done = online.pending(args.max)
    tokens, usd = online.estimate(todo, args.judge)
    print(f"queue {n_queue}, already judged {n_done}, to judge now {len(todo)}: ~{tokens:,} input tokens "
          f"(~${usd:.3f} at {args.judge} list prices)")
    if args.dry_run or not todo:
        return
    rows = online.judge_queue(todo, args.judge)
    if rows:
        low = [r for r in rows if r["faithfulness"] < 1]
        print(f"judged {len(rows)}: mean faithfulness {sum(r['faithfulness'] for r in rows) / len(rows):.2f}; "
              f"below 1.0: {len(low)}")
        for r in low:
            print(f"  {r['trace_id']} [{r['route']}] {r['faithfulness']:.2f}: {'; '.join(r['unsupported'])[:160]}")


def refuse_unsafe_production(component: str) -> None:
    """LEDGERLENS_ENV=production: exit before starting on demo settings."""
    from ledgerlens import config

    problems = config.production_problems(component)
    if problems:
        sys.exit(f"refusing to start the {component} with LEDGERLENS_ENV=production:\n  " + "\n  ".join(problems))


def cmd_ui(args) -> None:
    import subprocess

    refuse_unsafe_production("ui")
    app = Path(__file__).parent / "ui" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port),
                    "--server.address", args.host,
                    "--server.headless", "true", "--browser.gatherUsageStats", "false"], check=False)


def cmd_serve(args) -> None:
    import uvicorn
    refuse_unsafe_production("api")
    uvicorn.run("ledgerlens.api.app:app", host=args.host, port=args.port, workers=args.workers)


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
    print(f"\ngate passed: {path.name}")


def cmd_accounts(args) -> None:
    from ledgerlens.platform.accounts import Accounts

    accounts = Accounts()
    if args.action == "list":
        rows = accounts.list()
        for a in rows:
            print(f"{a['email']:<40} {a['status']:<9} {a['rpm']:>5g}/min  ${a['daily_usd']:.2f}/day  "
                  f"since {a['created_at'][:10]}  last seen {a['last_seen'][:10]}")
        print(f"{len(rows)} accounts")
        return
    if not args.email:
        sys.exit("accounts set: give the account's EMAIL")
    if not accounts.set(args.email, status=args.status, rpm=args.rpm, daily_usd=args.daily_usd):
        sys.exit(f"no account for {args.email} (it is created at the first sign-in)")
    print(f"updated {args.email} (takes effect at its next request)")


def cmd_eval_followup(args) -> None:
    from ledgerlens import config
    from ledgerlens.evaluation import followup as ev
    from ledgerlens.llm import LLMCacheMiss

    try:
        out = ev.run(ev.rewriter(args.model or config.PLANNER_MODEL, args.live), ev.cases(args.split))
    except LLMCacheMiss:
        sys.exit("a rewrite isn't recorded in eval/followup_cache (new case, prompt or model): rerun with --live")
    print(ev.report(out))
    _gate(ev.baseline_path(args.split), out, lambda base: ev.compare(out, base), args.save_baseline)


def cmd_prune(args) -> None:
    from ledgerlens import config
    from ledgerlens.platform.retention import prune

    days = config.TRACE_RETENTION_DAYS if args.days is None else args.days
    if days <= 0:
        sys.exit("retention is off (TRACE_RETENTION_DAYS=0): give --days N")
    removed = prune(days, dry_run=args.dry_run)
    verb = "would remove" if args.dry_run else "removed"
    print(f"older than {days} days, {verb}: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in removed.items()))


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
    p.add_argument("--no-relations", action="store_true", help="skip company-relation extraction (LLM calls)")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("ask", help="answer a question from the indexed filings, with citations")
    p.add_argument("question")
    p.add_argument("--index", choices=["structctx350", "parent-child"], default="structctx350")
    p.add_argument("-k", type=int, default=6, help="passages given to the LLM")
    p.add_argument("--mode", choices=["auto", "pipeline", "agent"], default="auto",
                   help="auto: the router picks pipeline or agent")
    p.add_argument("--show-context", action="store_true", help="print the sources as JSON")
    p.add_argument("--history", metavar="FILE", help='the conversation so far, JSON [{"question", "answer"}]: the '
                   "question is a follow-up (rewritten into a standalone question first)")
    p.set_defaults(fn=cmd_ask)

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

    e = ev.add_parser("guardrails", help="PII, injection, output checks, access and limits on labeled cases and the "
                                         "real corpus (no API calls), vs the stored baseline")
    e.add_argument("--save-baseline", action="store_true")
    e.set_defaults(fn=cmd_eval_guardrails)

    e = ev.add_parser("routing", help="router decisions and the relation graph vs the recorded runs (offline, exact)")
    e.set_defaults(fn=cmd_eval_routing)

    e = ev.add_parser("agent", help="agent / hybrid answers (golden + multi-hop) graded by an LLM judge vs the baseline")
    e.add_argument("--pipeline", choices=["hybrid", "agent", "pipeline"], default="hybrid",
                   help="hybrid: the router picks per question; agent / pipeline: every question goes there")
    e.add_argument("--mode", choices=["regrade", "live"], default="live",
                   help="regrade: rag-mastery's recorded answers (sets the baseline); live: ours (API calls)")
    e.add_argument("--split", default="dev", choices=["dev", "test3"])
    e.add_argument("--generator", help="live only: the agent's and generator's model (default: CHAT_MODEL)")
    e.add_argument("--judge", default=None, help="default: JUDGE_MODEL")
    e.add_argument("--save-baseline", action="store_true", help="regrade only")
    e.set_defaults(fn=cmd_eval_agent)

    e = ev.add_parser("answers", help="end-to-end answers graded by an LLM judge vs the stored baseline")
    e.add_argument("--mode", choices=["replay", "regrade", "live"], default="replay",
                   help="replay: recorded answers, offline exact gate; regrade: recorded answers, live judge; "
                        "live: our answers and judge, tolerance gate")
    e.add_argument("--split", default="test2", choices=["dev", "test2"])
    e.add_argument("--generator", help="live only: the answer model (default: CHAT_MODEL); the planner stays gpt-4o-mini (recorded plans)")
    e.add_argument("--effort", choices=["none", "minimal", "low", "medium", "high"],
                   help="live only, reasoning models: the generator's reasoning effort")
    e.add_argument("--judge", default=None, help="judge model for regrade/live (default: JUDGE_MODEL)")
    e.add_argument("--save-baseline", action="store_true", help="regrade only: record the judge's baseline")
    e.set_defaults(fn=cmd_eval_answers)

    e = ev.add_parser("followup", help="follow-up -> standalone question rewrites, checked in code, vs the baseline "
                                       "(replays the recorded rewrites: offline, exact)")
    e.add_argument("--live", action="store_true", help="call the API for rewrites not recorded yet (and record them)")
    e.add_argument("--model", help="default: PLANNER_MODEL (the service rewrites with the planner's model)")
    e.add_argument("--split", default="dev", choices=["dev", "test"], help="test: held out, see evaluation.followup")
    e.add_argument("--save-baseline", action="store_true")
    e.set_defaults(fn=cmd_eval_followup)

    e = ev.add_parser("online", help="judge the sampled production answers' faithfulness (reference-free, batch)")
    e.add_argument("--dry-run", action="store_true", help="show the queue and the estimated cost, call nothing")
    e.add_argument("--max", type=int, default=100)
    e.add_argument("--judge", default=None, help="default: JUDGE_MODEL")
    e.set_defaults(fn=cmd_eval_online)

    p = sub.add_parser("serve", help="run the API (FastAPI + SSE)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workers", type=int, default=1, help="processes; each loads its own index and models")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("ui", help="run the Streamlit UI (Ask + Operations); needs the API (API_URL)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8501)
    p.set_defaults(fn=cmd_ui)

    p = sub.add_parser("prune", help="delete request logs older than TRACE_RETENTION_DAYS (the API also does it daily)")
    p.add_argument("--days", type=int, help="default: TRACE_RETENTION_DAYS")
    p.add_argument("--dry-run", action="store_true", help="count, delete nothing")
    p.set_defaults(fn=cmd_prune)

    p = sub.add_parser("accounts", help="the accounts of people who sign in to the UI (UI_AUTH=google)")
    p.add_argument("action", choices=["list", "set"])
    p.add_argument("email", nargs="?")
    p.add_argument("--status", choices=["active", "disabled"])
    p.add_argument("--rpm", type=float, help="questions per minute")
    p.add_argument("--daily-usd", type=float, help="spend limit per day")
    p.set_defaults(fn=cmd_accounts)
    args = parser.parse_args()
    if args.cmd == "eval":
        os.environ.setdefault("RERANK_CACHE", "on")  # see retrieval.rerank: reruns and CI replay recorded scores
    if getattr(args, "judge", "unset") is None:
        from ledgerlens import config

        args.judge = config.JUDGE_MODEL
    from ledgerlens.llm import MissingAPIKey

    try:
        args.fn(args)
    except MissingAPIKey as e:
        raise SystemExit(str(e)) from None


if __name__ == "__main__":
    main()
