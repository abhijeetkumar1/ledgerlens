"""Accounts: people who sign in to the UI with Google, each with their own rate and spend limits.

Who is who: the UI does the sign-in (Streamlit's OIDC login, Google verifies the email) and then calls the API with
its own key, a user whose role is "provisioner" (USERS_FILE), plus the header X-User-Email. Only a provisioner key may
act for an email; the API then creates the account on first sight and applies THAT account's limits, not the UI key's.
A leaked provisioner key can act as anyone: it is a server-side secret of the UI, never sent to a browser.

Storage: SQLite under DATA_DIR (accounts.db), one row per email. The account id in traces and limits is a hash of the
email, so traces never carry the address itself. New accounts get the default limits (ACCOUNT_RPM, ACCOUNT_DAILY_USD);
`ledgerlens accounts set` changes one, or disables it.
"""
import hashlib
import re
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from ledgerlens import config
from ledgerlens.platform.access import User

EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
SCHEMA = """CREATE TABLE IF NOT EXISTS accounts (
    id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, status TEXT NOT NULL DEFAULT 'active',
    rpm REAL NOT NULL, daily_usd REAL NOT NULL, created_at TEXT NOT NULL, last_seen TEXT NOT NULL)"""


class AccountDisabled(Exception):
    pass


def account_id(email: str) -> str:
    return "acct-" + hashlib.sha256(email.encode()).hexdigest()[:16]


def normalize(email: str) -> str:
    e = email.strip().lower()
    if not EMAIL.match(e) or len(e) > 254:
        raise ValueError("not an email address")
    return e


class Accounts:
    def __init__(self, path: Path | None = None):
        self.path = path or config.DATA_DIR / "accounts.db"
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute(SCHEMA)

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def user(self, email: str) -> User:
        """The account's User, created with the default limits on first sign-in. Raises AccountDisabled, ValueError."""
        email = normalize(email)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self.lock, self._db() as db:
            db.execute("INSERT INTO accounts (id, email, rpm, daily_usd, created_at, last_seen) VALUES (?,?,?,?,?,?) "
                       "ON CONFLICT(email) DO UPDATE SET last_seen = excluded.last_seen",
                       (account_id(email), email, config.ACCOUNT_RPM, config.ACCOUNT_DAILY_USD, now, now))
            row = db.execute("SELECT * FROM accounts WHERE email = ?", (email,)).fetchone()
        if row["status"] != "active":
            raise AccountDisabled(email)
        return User(row["id"], None, row["rpm"], row["daily_usd"], email=email)

    def list(self) -> list[dict]:
        with self._db() as db:
            return [dict(r) for r in db.execute("SELECT * FROM accounts ORDER BY created_at")]

    def set(self, email: str, **fields) -> bool:
        """Change status / rpm / daily_usd of one account. False if there is no such account."""
        fields = {k: v for k, v in fields.items() if v is not None}
        if not fields:
            return True
        assert set(fields) <= {"status", "rpm", "daily_usd"}, fields
        if fields.get("status", "active") not in ("active", "disabled"):
            raise ValueError("status is active or disabled")
        with self.lock, self._db() as db:
            cur = db.execute(f"UPDATE accounts SET {', '.join(f'{k} = ?' for k in fields)} WHERE email = ?",
                             (*fields.values(), normalize(email)))
        return cur.rowcount == 1
