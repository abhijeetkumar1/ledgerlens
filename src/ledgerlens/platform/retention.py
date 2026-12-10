"""Retention: what the service logs about requests is deleted after TRACE_RETENTION_DAYS (0 = keep forever).

  data/traces/YYYY-MM-DD.jsonl   request traces (question, answer, user id)   whole files older than the cutoff
  data/otel/spans.jsonl          the OTel export's local copy                 spans that started before it
  data/feedback/feedback.jsonl   thumbs and comments                          rows given before it
  data/online_eval/queue.jsonl   answers sampled for the faithfulness judge   rows queued before it
  data/online_eval/scores.jsonl  their scores                                 rows whose answer left the queue

Not covered: accounts.db (an account, not a log: `ledgerlens accounts set EMAIL --status disabled`), evaluation
results, and Phoenix, which keeps its own copy of the spans (set retention there).

The API prunes at startup and then once a day; `ledgerlens prune` does it by hand. Rewriting a file holds LOCK, which
every in-process writer of these files holds too. Several API workers each run their own pruning: a row another
process appends while a file is rewritten can be lost (rare, and only log rows).
"""
import json
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from ledgerlens import config

LOCK = threading.Lock()  # every in-process append to the files above, and every rewrite of one
DAY_S = 24 * 3600


def paths() -> dict[str, Path]:
    d = config.DATA_DIR
    return {"traces": d / "traces", "spans": d / "otel" / "spans.jsonl", "feedback": d / "feedback" / "feedback.jsonl",
            "queue": d / "online_eval" / "queue.jsonl", "scores": d / "online_eval" / "scores.jsonl"}


def append(path: Path, row: dict) -> None:
    with LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")


def _when(value) -> datetime | None:
    try:
        t = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def _filter(path: Path, keep, dry_run: bool) -> int:
    """Rewrite `path` with only the rows keep(row) accepts; returns how many were dropped. Unparseable lines stay."""
    if not path.exists():
        return 0
    with LOCK:
        lines = path.read_text().splitlines()
        kept = []
        for line in lines:
            if not line.strip():
                continue
            try:
                ok = keep(json.loads(line))
            except ValueError:
                ok = True
            if ok:
                kept.append(line)
        dropped = sum(1 for x in lines if x.strip()) - len(kept)
        if dropped and not dry_run:
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(x + "\n" for x in kept))
            tmp.replace(path)
    return dropped


def prune(days: int | None = None, now: datetime | None = None, dry_run: bool = False) -> dict[str, int]:
    """Delete what is older than `days` (default TRACE_RETENTION_DAYS). Returns what was (or would be) removed:
    trace files and rows per file. days <= 0: nothing."""
    days = config.TRACE_RETENTION_DAYS if days is None else days
    if days <= 0:
        return {}
    cutoff = (now or datetime.now(UTC)) - timedelta(days=days)
    p, out = paths(), {}

    old = []
    for f in sorted(p["traces"].glob("*.jsonl")) if p["traces"].exists() else []:
        try:
            if date.fromisoformat(f.stem) < cutoff.date():
                old.append(f)
        except ValueError:
            continue
    if not dry_run:
        for f in old:
            f.unlink(missing_ok=True)
    out["trace_files"] = len(old)

    def recent(field: str):
        return lambda row: (t := _when(row.get(field))) is None or t >= cutoff

    out["spans"] = _filter(p["spans"], recent("start_time"), dry_run)
    out["feedback"] = _filter(p["feedback"], recent("at"), dry_run)
    out["queue"] = _filter(p["queue"], recent("at"), dry_run)
    if p["queue"].exists() or p["scores"].exists():
        queued = {r["trace_id"] for r in _rows(p["queue"]) if (t := _when(r.get("at"))) is None or t >= cutoff}
        out["scores"] = _filter(p["scores"], lambda row: row.get("trace_id") in queued, dry_run)
    return out


def _rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def run_daily(stop: threading.Event, log=print) -> None:
    """Prune now, then every 24 h until `stop` is set (the API runs it in a daemon thread)."""
    while True:
        try:
            removed = prune()
            if any(removed.values()):
                log(f"retention ({config.TRACE_RETENTION_DAYS} days): removed {removed}")
        except Exception as e:  # noqa: BLE001 -- never take the API down over log cleanup; retried tomorrow
            log(f"retention failed: {type(e).__name__}: {e}")
        if stop.wait(DAY_S):
            return
