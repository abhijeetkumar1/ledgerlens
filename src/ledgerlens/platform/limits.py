"""Rate limits and spend limits per user, checked BEFORE the work is done.

  TokenBucket    requests per minute: a bucket of `capacity` tokens refilling at `rate`/s; a request takes one or
                 gets 429 + Retry-After. Allows short bursts while bounding the average rate (fixed windows let 2x
                 through at a boundary; sliding logs store every timestamp).
  SpendLimiter   dollars per user per day. The cost is known only AFTER the LLM call, so the check reserves a
                 PRE-CALL ESTIMATE (prompt tokens counted exactly + max_tokens as the output upper bound) and swaps it
                 for the actual cost afterwards. Charging only after the call overshoots the limit by one call.
In memory per process: with several workers each has its own buckets (a user gets N x the limit), so production keeps
them in Redis or at the API gateway.
"""
import threading
import time
from dataclasses import dataclass, field

import tiktoken

from ledgerlens.llm import cost_usd

_enc = tiktoken.get_encoding("o200k_base")
CHAT_OVERHEAD_TOKENS = 11  # OpenAI chat framing of a system + user prompt: (3 + 1 per message) * 2 + 3


def prompt_tokens(messages: list[dict]) -> int:
    """Exactly what the API reports as prompt_tokens for a system + user prompt (o200k models)."""
    return CHAT_OVERHEAD_TOKENS + sum(len(_enc.encode(m["content"])) for m in messages)


def estimate_cost(model: str, messages: list[dict], max_output_tokens: int) -> tuple[int, float]:
    """(prompt tokens, upper-bound cost in USD)."""
    tokens = prompt_tokens(messages)
    return tokens, cost_usd(model, tokens, max_output_tokens) or 0.0


@dataclass
class TokenBucket:
    rate: float      # tokens added per second
    capacity: float  # burst size
    tokens: float | None = None
    updated: float = field(default_factory=time.monotonic)

    def __post_init__(self):
        self.tokens = self.capacity if self.tokens is None else self.tokens

    def take(self) -> float:
        """0.0 if allowed, else the seconds until a token is available (the Retry-After)."""
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now
        if self.tokens >= 1:
            self.tokens -= 1
            return 0.0
        return (1 - self.tokens) / self.rate


class RateLimiter:
    def __init__(self):
        self.buckets: dict[str, TokenBucket] = {}
        self.lock = threading.Lock()

    def check(self, user: str, rpm: float) -> float:
        with self.lock:
            b = self.buckets.setdefault(user, TokenBucket(rate=rpm / 60, capacity=max(1.0, rpm / 6)))  # burst = 10 s
            return b.take()


class SpendLimiter:
    """total_usd: a cap on all users together per day (0 = none), so many accounts can't add up to a large bill."""
    TOTAL = "*total*"

    def __init__(self, total_usd: float = 0.0):
        self.spent: dict[tuple[str, str], float] = {}  # (user, day) -> USD
        self.total_usd = total_usd
        self.lock = threading.Lock()

    @staticmethod
    def _key(user: str) -> tuple[str, str]:
        return user, time.strftime("%Y-%m-%d")

    def reserve(self, user: str, limit_usd: float, estimate: float) -> bool:
        """Reserve the estimate; False (refuse) if it would push today's spend over the user's limit or the total."""
        key, total = self._key(user), self._key(self.TOTAL)
        with self.lock:
            if self.spent.get(key, 0.0) + estimate > limit_usd or self.over_total(estimate):
                return False
            self.spent[key] = self.spent.get(key, 0.0) + estimate
            self.spent[total] = self.spent.get(total, 0.0) + estimate
            return True

    def over_total(self, estimate: float) -> bool:
        return self.total_usd > 0 and self.spent.get(self._key(self.TOTAL), 0.0) + estimate > self.total_usd

    def settle(self, user: str, estimate: float, actual: float) -> None:
        """Swap the reservation for the actual cost (usually far lower: max_tokens is an upper bound)."""
        with self.lock:
            for key in (self._key(user), self._key(self.TOTAL)):
                self.spent[key] = self.spent.get(key, 0.0) - estimate + actual

    def today(self, user: str) -> float:
        return self.spent.get(self._key(user), 0.0)
