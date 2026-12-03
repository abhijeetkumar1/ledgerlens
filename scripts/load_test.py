"""Load test: latency percentiles, time to first token (TTFT) and throughput as concurrency grows, plus what the exact
cache and buffer mode change. Runs the real server (uvicorn subprocess) with LLM_PROVIDER=stub, so it costs nothing
and measures OUR overhead (planning rules, hybrid retrieval, rerank, guardrails, SSE) plus a simulated LLM stream.

Run: uv run python scripts/load_test.py [--quick] [--save eval/load_test.json]

Scenarios (each on a fresh server, so the cache starts empty), golden dev questions over /ask/stream:
  concurrency 1 / 4 / 16, all distinct              latency vs load: where does it start queueing?
  concurrency 4, the questions, then all again      exact-cache hits on the second pass
  concurrency 4, each question twice AT ONCE        a cache stampede: neither copy is cached yet, both compute
  concurrency 4, GUARDRAIL_MODE=buffer              TTFT when the answer is held until checked
The stub streams its extractive answer at STUB_TOKEN_MS per word (15 ms ~ gpt-4o-mini's pace). Not included: the
real planner call (~0.5-4 s), query-embedding API calls with EMBED_PROVIDER=openai and a real model's first-token
latency (~0.3-0.7 s). Needs the default index (`ledgerlens ingest ...`).
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np

from ledgerlens import config
from ledgerlens.evaluation.retrieval import golden

KEY = "demo-key-load"


def start_server(port: int, extra: dict) -> subprocess.Popen:
    env = {**os.environ, "LLM_PROVIDER": "stub", "USERS_FILE": str(config.ROOT / "users.example.json"),
           "MODERATION": "0", "WRITE_TRACES": "0", "OTEL_EXPORT": "0", "ONLINE_EVAL_RATE": "0",
           "STUB_TOKEN_MS": "15", **extra}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "ledgerlens.api.app:app", "--port", str(port),
                          "--log-level", "warning"], env=env)
    for _ in range(600):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/ready", timeout=1).status_code == 200:
                return p
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    p.kill()
    raise SystemExit("server never became ready")


async def one(client: httpx.AsyncClient, url: str, q: str) -> dict:
    t0, ttft, event, outcome = time.perf_counter(), None, None, None
    async with client.stream("POST", url, json={"question": q}, headers={"X-API-Key": KEY}) as r:
        async for line in r.aiter_lines():
            if line.startswith("event: "):
                event = line[7:].strip()
                if event == "token" and ttft is None:
                    ttft = time.perf_counter() - t0
                if event in ("done", "error"):
                    outcome = event
            elif line.startswith("data: ") and event == "done":
                outcome = "hit" if json.loads(line[6:])["cache"] == "hit" else "done"
    return {"total": time.perf_counter() - t0, "ttft": ttft, "outcome": outcome}


async def run(port: int, questions: list[str], concurrency: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    url = f"http://127.0.0.1:{port}/ask/stream"
    async with httpx.AsyncClient(timeout=120) as client:
        async def bounded(q):
            async with sem:
                return await one(client, url, q)
        t0 = time.perf_counter()
        rows = await asyncio.gather(*(bounded(q) for q in questions))
        wall = time.perf_counter() - t0
    tot = np.array([r["total"] for r in rows])
    ttft = np.array([r["ttft"] for r in rows if r["ttft"] is not None])
    outcomes: dict[str, int] = {}
    for r in rows:
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    pct = lambda a, q: round(float(np.percentile(a, q)), 3) if len(a) else None
    return {"n": len(rows), "concurrency": concurrency, "req_per_s": round(len(rows) / wall, 2),
            "p50_s": pct(tot, 50), "p95_s": pct(tot, 95), "ttft_p50_s": pct(ttft, 50), "ttft_p95_s": pct(ttft, 95),
            "outcomes": outcomes}


def scenario(name: str, questions: list[str], concurrency: int, env: dict, port: int = 8765) -> dict:
    p = start_server(port, env)
    try:
        asyncio.run(run(port, ["What was Apple's total net sales in its latest fiscal year?"], 1))  # warm the path
        res = {"scenario": name, **asyncio.run(run(port, questions, concurrency))}
    finally:
        p.terminate()
        p.wait()
    print(f"{name:28s} n={res['n']:3d} c={concurrency:2d}  {res['req_per_s']:5.2f} req/s  p50 {res['p50_s']:.2f}s  "
          f"p95 {res['p95_s']:.2f}s  TTFT p50 {res['ttft_p50_s']}s p95 {res['ttft_p95_s']}s  {res['outcomes']}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--save", type=Path)
    args = ap.parse_args()
    qs = [x["question"] for x in golden("dev") if x["expected"] == "answer"]
    n = 12 if args.quick else 40
    results = [scenario("distinct", qs[: min(n, 20)], 1, {}),
               scenario("distinct", qs[:n], 4, {}),
               scenario("distinct", qs if not args.quick else qs[:n], 16, {}),
               scenario("repeated later (cache)", qs[: n // 2] * 2, 4, {}),
               scenario("duplicates at once", [q for q in qs[: n // 2] for _ in (0, 1)], 4, {}),
               scenario("buffer mode", qs[:n], 4, {"GUARDRAIL_MODE": "buffer"})]
    if args.save:
        args.save.write_text(json.dumps({"llm": "stub (STUB_TOKEN_MS=15)", "embed": config.EMBED_MODEL,
                                         "rerank": config.RERANK_MODEL, "results": results}, indent=1) + "\n")
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
