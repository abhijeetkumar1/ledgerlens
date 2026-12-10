"""Request traces: one record per request with timed spans per stage, written as JSONL and exported over OTel.

  trace = one request (a question)   id, name, attrs, total duration
  span  = one stage inside it        name, start offset, duration, attrs (plan, retrieve, generate, checks, ...)

The same data model as OpenTelemetry / Langfuse / LangSmith, kept as plain dicts: the JSONL file is what offline
analysis reads, platform.telemetry turns a finished record into OTel spans for Phoenix. Strings that may hold user
input are PII-redacted by the caller before they are set, and again by the OTel exporter.
"""
import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from ledgerlens import config
from ledgerlens.platform.retention import append


class Trace:
    def __init__(self, name: str, **attrs):
        self.id = uuid.uuid4().hex[:16]
        self.name = name
        self.attrs = dict(attrs)
        if os.getenv("TRACE_TAG"):  # e.g. "eval:test2": separates evaluation runs from real traffic
            self.attrs["tag"] = os.environ["TRACE_TAG"]
        self.spans: list[dict] = []
        self.started_at = datetime.now(UTC).isoformat(timespec="milliseconds")
        self._t0 = time.perf_counter()

    @contextmanager
    def span(self, name: str, **attrs):
        """Time a stage. Yields the span's attrs dict so the caller can record results into it."""
        s = {"name": name, "start_ms": self._ms(), "attrs": dict(attrs)}
        t = time.perf_counter()
        try:
            yield s["attrs"]
        except Exception as e:
            s["attrs"]["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            raise
        finally:
            s["duration_ms"] = round((time.perf_counter() - t) * 1000, 1)
            self.spans.append(s)

    def set(self, **attrs) -> None:
        self.attrs.update(attrs)

    def seconds(self, name: str) -> float:
        return sum(s["duration_ms"] for s in self.spans if s["name"] == name) / 1000

    def record(self) -> dict:
        return {"trace_id": self.id, "name": self.name, "started_at": self.started_at, "duration_ms": self._ms(),
                "attrs": self.attrs, "spans": self.spans}

    def _ms(self) -> float:
        return round((time.perf_counter() - self._t0) * 1000, 1)


def trace_dir() -> Path:
    return config.DATA_DIR / "traces"


def write(record: dict) -> None:
    """One file per UTC day: retention deletes whole days (platform.retention)."""
    append(trace_dir() / f"{record['started_at'][:10]}.jsonl", record)


def load_traces(name: str | None = None) -> list[dict]:
    rows = []
    for path in sorted(trace_dir().glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if name is None or r["name"] == name]
