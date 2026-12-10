"""Graceful degradation: what the service does when a dependency fails, decided in advance.

  dependency          fallback                                          what the user gets
  query embedding     BM25 only (skip the dense side)                   slightly worse retrieval, still an answer
  planner             rule_plan (aliases + the same year/vocab rules)   no out-of-scope routing, still an answer
  follow-up rewrite   rule_rewrite (the previous question as context)   coarser follow-ups, still an answer
  generation          extractive answer: the best passage, quoted       marked as degraded, never invents a number
  moderation          fail OPEN (logged): low-harm domain; a medical or child-safety app would fail CLOSED

A CircuitBreaker sits in front of each. After `threshold` consecutive failures it OPENS: calls aren't attempted for
`cooldown_s` (they would fail anyway, each after its own timeout and retries) and the fallback is used at once. After
the cooldown one trial call goes through (HALF-OPEN): success closes the breaker, failure re-opens it. Without a
breaker, an outage makes EVERY request wait for N retries x timeout before falling back.

Which dependencies degraded during a request is collected in a context variable (`degraded()`), so code deep in
retrieval can report a fallback without threading a list through every call.
"""
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field

_degraded: ContextVar[list[str] | None] = ContextVar("degraded", default=None)


def start_request() -> list[str]:
    """Begin collecting degradations for the current request (thread / context); returns the live list."""
    out: list[str] = []
    _degraded.set(out)
    return out


def current() -> list[str]:
    """The dependencies degraded so far in this request ([] outside a request)."""
    return list(_degraded.get() or [])


def note_degraded(dependency: str) -> None:
    lst = _degraded.get()
    if lst is not None and dependency not in lst:
        lst.append(dependency)


@dataclass
class CircuitBreaker:
    name: str
    threshold: int = 3
    cooldown_s: float = 30.0
    failures: int = 0
    opened_at: float | None = None
    last_error: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if time.monotonic() - self.opened_at >= self.cooldown_s else "open"

    def allow(self) -> bool:
        return self.state != "open"

    def success(self) -> None:
        with self._lock:
            self.failures, self.opened_at, self.last_error = 0, None, None

    def failure(self, err: Exception) -> None:
        with self._lock:
            self.failures += 1
            self.last_error = f"{type(err).__name__}: {str(err)[:200]}"
            if self.failures >= self.threshold or self.opened_at is not None:  # a failed half-open trial re-opens
                self.opened_at = time.monotonic()

    def call(self, fn, fallback, *args, **kw):
        """fn(*args, **kw), or fallback(*args, **kw) if the breaker is open or fn raises. Returns (result, degraded).
        A degraded call is also noted for the current request under the breaker's name."""
        if self.allow():
            try:
                out = fn(*args, **kw)
            except Exception as e:  # noqa: BLE001 -- any failure of a dependency means "use the fallback"
                self.failure(e)
            else:
                self.success()
                return out, False
        note_degraded(self.name)
        return fallback(*args, **kw), True

    def status(self) -> dict:
        return {"state": self.state, "failures": self.failures, "last_error": self.last_error}


# one breaker per dependency, shared by all requests in the process
BREAKERS = {name: CircuitBreaker(name) for name in ("embed", "rewrite", "plan", "generate", "moderation")}
