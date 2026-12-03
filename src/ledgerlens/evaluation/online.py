"""Online evaluation: judge a SAMPLE of real answers, after the fact, off the request path.

Offline gates measure the golden sets; online eval measures the questions users actually ask, which drift away from
any golden set. Real traffic has no reference answer, so only reference-free judgments are possible: faithfulness
(are the answer's claims supported by the passages it cited?). The service queues ONLINE_EVAL_RATE of its answered,
non-cached requests in data/online_eval/queue.jsonl, PII-redacted; this batch (cron, a queue worker) judges them into
scores.jsonl, keyed by trace_id. Its cost is a dial: the sampling rate.
"""
import json
from pathlib import Path

from ledgerlens import config
from ledgerlens.evaluation.judges import faithfulness_score, judge_faithfulness
from ledgerlens.llm import LLM, cost_usd
from ledgerlens.platform.limits import prompt_tokens


def queue_path() -> Path:
    return config.DATA_DIR / "online_eval" / "queue.jsonl"


def scores_path() -> Path:
    return config.DATA_DIR / "online_eval" / "scores.jsonl"


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def pending(limit: int = 100) -> tuple[list[dict], int, int]:
    """(to judge now, queue size, already judged)."""
    queue, done = _rows(queue_path()), {r["trace_id"] for r in _rows(scores_path())}
    return [q for q in queue if q["trace_id"] not in done][:limit], len(queue), len(done)


def estimate(todo: list[dict], judge: str) -> tuple[int, float]:
    """Input tokens and list-price USD (the judge's reasoning tokens make the output side loose: ~600 per answer)."""
    tokens = sum(prompt_tokens([{"role": "user", "content": q["answer"] + "\n".join(q["passages"])}]) + 700
                 for q in todo)
    return tokens, cost_usd(judge, tokens, 600 * len(todo)) or 0.0


def judge_queue(todo: list[dict], judge: str, log=print) -> list[dict]:
    llm, out = LLM(judge), []
    for q in todo:
        try:
            res, _ = judge_faithfulness(llm, q["answer"], q["passages"])
        except Exception as e:  # noqa: BLE001 -- the API is down: keep what's judged, the rest stays queued
            log(f"  stopped: {type(e).__name__}: {str(e)[:120]}")
            break
        row = {"trace_id": q["trace_id"], "route": q["route"], "degraded": q["degraded"], "judge": judge,
               "faithfulness": faithfulness_score(res),
               "unsupported": [c["claim"] for c in res["claims"] if c["verdict"] != "supported"]}
        scores_path().parent.mkdir(parents=True, exist_ok=True)
        with open(scores_path(), "a") as f:
            f.write(json.dumps(row) + "\n")
        out.append(row)
    return out
