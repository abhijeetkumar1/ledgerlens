"""Retention of request logs (platform.retention): what is deleted, what is kept, dry runs, the daily loop."""
import json
import threading
from datetime import UTC, datetime

import pytest

from ledgerlens import config
from ledgerlens.platform import retention

NOW = datetime(2026, 12, 10, 12, tzinfo=UTC)


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "TRACE_RETENTION_DAYS", 30)


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def seed() -> dict:
    p = retention.paths()
    for day in ("2026-10-01", "2026-11-10", "2026-11-11", "2026-12-10"):
        retention.append(p["traces"] / f"{day}.jsonl", {"trace_id": day})
    (p["traces"] / "notes.jsonl").write_text("{}\n")  # not a day file: never touched
    for t in ("2026-10-01T00:00:00.123456Z", "2026-12-01T00:00:00.123456Z"):
        retention.append(p["spans"], {"name": "ask", "start_time": t})
    p["spans"].write_text(p["spans"].read_text() + "not json\n")
    for i, at in enumerate(["2026-10-01T00:00:00+00:00", "2026-12-09T00:00:00+00:00", None]):
        retention.append(p["feedback"], {"trace_id": f"f{i}", "rating": "up", **({"at": at} if at else {})})
    retention.append(p["queue"], {"trace_id": "old", "at": "2026-09-01T00:00:00+00:00"})
    retention.append(p["queue"], {"trace_id": "new", "at": "2026-12-01T00:00:00+00:00"})
    retention.append(p["scores"], {"trace_id": "old", "faithfulness": 1.0})
    retention.append(p["scores"], {"trace_id": "new", "faithfulness": 0.5})
    return p


def test_prune_deletes_what_is_older_than_the_cutoff():
    p = seed()
    expected = {"trace_files": 1, "spans": 1, "feedback": 1, "queue": 1, "scores": 1}
    assert retention.prune(now=NOW, dry_run=True) == expected
    assert len(list(p["traces"].glob("*.jsonl"))) == 5 and len(rows(p["queue"])) == 2  # a dry run deletes nothing
    assert retention.prune(now=NOW) == expected
    # the cutoff is 2026-11-10 12:00: its whole day is kept (a file holds a whole UTC day)
    assert sorted(f.stem for f in p["traces"].glob("*.jsonl")) == ["2026-11-10", "2026-11-11", "2026-12-10", "notes"]
    assert p["spans"].read_text().splitlines()[-1] == "not json"  # unreadable rows are kept, not guessed at
    assert [r["trace_id"] for r in rows(p["feedback"])] == ["f1", "f2"]  # no timestamp: kept
    assert [r["trace_id"] for r in rows(p["queue"])] == ["new"] and [r["trace_id"] for r in rows(p["scores"])] == ["new"]
    assert retention.prune(now=NOW) == {k: 0 for k in expected}  # idempotent


def test_zero_days_keeps_everything():
    seed()
    assert retention.prune(days=0, now=NOW) == {}


def test_daily_loop_prunes_then_stops(monkeypatch):
    calls = []
    monkeypatch.setattr(retention, "prune", lambda: calls.append(1) or {"trace_files": 1})
    stop, logs = threading.Event(), []
    stop.set()  # already asked to stop: prunes once, doesn't wait a day
    retention.run_daily(stop, logs.append)
    assert calls == [1] and "removed" in logs[0]


def test_service_traces_go_to_day_files_that_prune_removes(ws, tmp_path):
    from test_service import service

    from ledgerlens.platform.trace import load_traces
    service(ws, tmp_path).ask("What was WIDG total revenue?")
    day = load_traces("ask")[0]["started_at"][:10]
    assert (retention.paths()["traces"] / f"{day}.jsonl").exists()
    assert retention.prune(days=1, now=datetime(2099, 1, 1, tzinfo=UTC))["trace_files"] == 1
    assert load_traces("ask") == []
