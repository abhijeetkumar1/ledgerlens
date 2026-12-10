"""Per-user access control: a user only ever sees chunks they are entitled to.

The check belongs in RETRIEVAL, as a metadata filter applied inside Qdrant and the BM25 mask:
  pre-filter (what we do)   the search only considers allowed chunks: nothing else can reach the prompt
  post-filter               search everything, drop afterwards: leaks via counts and timing, and can return
                            fewer than k results (all top hits were someone else's)
  prompt instruction        "don't use documents from X": never an access control, the LLM still reads them
We pre-filter AND check after retrieval (defense in depth): a filter bug shows up as a logged violation with the
chunk dropped, not as a leaked answer.

Users have a ticker allowlist (a stand-in for tenant / document ACLs); None = every indexed ticker. The scope is part
of every cache key.
"""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class User:
    id: str
    tickers: tuple[str, ...] | None = None  # None = all indexed tickers
    rpm: float = 30                          # requests per minute
    daily_usd: float = 1.0                   # spend limit per day
    email: str | None = None                 # signed-in accounts (platform.accounts)
    provisioner: bool = False                # the UI's key: may act for a signed-in email (X-User-Email)

    def allows(self, ticker: str) -> bool:
        return self.tickers is None or ticker in self.tickers

    def scope(self) -> tuple[str, ...]:
        """Cache-key scope. "*" = everything: it stays valid when new tickers are ingested (the cache VERSION covers
        the index change)."""
        return ("*",) if self.tickers is None else tuple(sorted(self.tickers))


LOCAL = User("local")  # the CLI: no limits that matter, sees everything


def load_users(path: Path) -> dict[str, User]:
    """{api_key: User} from JSON: [{"api_key", "id", "tickers"?, "rpm"?, "daily_usd"?, "role"?}]. role "provisioner":
    the UI's key, which may act for signed-in accounts (platform.accounts). People who sign in get accounts; this file
    holds the service keys and your own."""
    out = {}
    for u in json.loads(path.read_text()):
        t = u.get("tickers")
        out[u["api_key"]] = User(u["id"], tuple(x.upper() for x in t) if t else None, u.get("rpm", 30),
                                 u.get("daily_usd", 1.0), provisioner=u.get("role") == "provisioner")
    return out


def denied(tickers: list[str | None], user: User) -> list[str]:
    """The named tickers the user may not see."""
    return sorted({t for t in tickers if t and not user.allows(t)})


def violations(hits: list[dict], user: User) -> list[str]:
    """Ids of retrieved chunks the user may NOT see (should always be empty)."""
    return [h["id"] for h in hits if not user.allows(h["meta"]["ticker"])]
