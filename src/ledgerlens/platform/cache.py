"""Exact response cache: the SAME question (after normalization), from the same access scope -> the stored answer.

Every key includes the access SCOPE (which tickers the user may see) and a VERSION (index, models, prompt version,
provider). Without the scope, an answer built from documents user A may see is served to user B: a cross-tenant
leak through the cache. Without the version, a re-index or prompt change keeps serving old answers.

No semantic cache, on purpose (measured in rag-mastery): for financial questions, questions with DIFFERENT answers
are closer in embedding space than true paraphrases ("Apple's net sales in fiscal 2025" vs "... 2024": cosine 0.935;
a real paraphrase: 0.801). Lower layers still cache: embeddings and structured LLM calls.

Only clean answers are stored (output checks passed, nothing degraded, not refused): caching a bad answer turns a
one-off failure into a persistent one. In memory per process; production: Redis (shared, TTL and eviction built in).
"""
import hashlib
import re
import threading
import time
from collections import OrderedDict

_FY = re.compile(r"\b(?:fy\s?|fiscal\s+(?:year\s+)?)(20\d\d)\b", re.IGNORECASE)


def normalize(question: str) -> str:
    """Case, punctuation, whitespace and 'FY2025' / 'fiscal year 2025' -> 'fiscal 2025'. Only rewrites that can't
    change the answer."""
    q = _FY.sub(r"fiscal \1", question.lower().replace("’", "'"))
    q = re.sub(r"[^\w\s%$.']", " ", q)
    q = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", q)  # drop sentence dots, keep decimals
    return re.sub(r"\s+", " ", q).strip()


class ExactCache:
    """LRU + TTL."""

    def __init__(self, version: str, max_items: int = 10_000, ttl_s: float = 24 * 3600):
        self.version, self.max_items, self.ttl_s = version, max_items, ttl_s
        self.items: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
        self.hits = self.misses = 0

    def key(self, question: str, scope: tuple) -> str:
        return hashlib.sha256(f"{self.version}|{','.join(scope)}|{normalize(question)}".encode()).hexdigest()

    def get(self, question: str, scope: tuple):
        k = self.key(question, scope)
        with self.lock:
            item = self.items.get(k)
            if item is None or time.time() - item[0] > self.ttl_s:
                self.items.pop(k, None)
                self.misses += 1
                return None
            self.items.move_to_end(k)
            self.hits += 1
            return item[1]

    def put(self, question: str, scope: tuple, value) -> None:
        k = self.key(question, scope)
        with self.lock:
            self.items[k] = (time.time(), value)
            self.items.move_to_end(k)
            while len(self.items) > self.max_items:
                self.items.popitem(last=False)

    def __len__(self) -> int:
        return len(self.items)
