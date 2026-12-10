"""Central settings. Every model name and provider comes from the environment (.env); never hardcode them."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

# Chat provider: openai | stub (stub = no LLM calls; rule-based plan + extractive answer)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
CHAT_MODEL = os.getenv("CHAT_MODEL") or "gpt-4o-mini"  # writes the answer
# Routes and decomposes the question (prompt v3 was developed on gpt-4o-mini; its outputs are cached for the eval)
PLANNER_MODEL = os.getenv("PLANNER_MODEL") or "gpt-4o-mini"
# The judge grades CHAT_MODEL's answers: a different (stronger) model, since a model grading itself is biased
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "gpt-5.4-mini"
# Reasoning models (gpt-5*) only: low/medium/high, empty = the model's default. The answer is latency-bound.
CHAT_REASONING_EFFORT = os.getenv("CHAT_REASONING_EFFORT") or None
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MAX_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "8"))  # backoff honouring retry-after (429 / 5xx)
OPENAI_TIMEOUT_S = float(os.getenv("OPENAI_TIMEOUT_S", "60"))

# Embeddings: hf (local, no key) | openai
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "hf").lower()
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
HF_TOKEN = os.getenv("HF_TOKEN") or None          # only for gated models / higher Hub rate limits

# Service guardrails and limits (ledgerlens.service)
MODERATION = os.getenv("MODERATION", "1") == "1"            # OpenAI moderation on the question (free; fails open)
PII_TO_LLM = os.getenv("PII_TO_LLM", "redact").lower()     # redact | allow: what the LLM sees of PII in a question
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "600"))  # answer length bound = the spend check's reservation
USERS_FILE = os.getenv("USERS_FILE", "")                    # API users (JSON); empty = users.example.json (demo keys)
# production: the API and UI refuse to start on demo settings (production_problems below)
ENV = os.getenv("LEDGERLENS_ENV", "dev").lower()            # dev | production
# Streaming vs output checks: post = stream, then the verdict (low time to first token); buffer = hold the answer
# until it is checked. GUARDRAIL_ON_FAIL=withhold replaces an answer that fails the checks (sources still shown).
GUARDRAIL_MODE = os.getenv("GUARDRAIL_MODE", "post").lower()
GUARDRAIL_ON_FAIL = os.getenv("GUARDRAIL_ON_FAIL", "warn").lower()
ONLINE_EVAL_RATE = float(os.getenv("ONLINE_EVAL_RATE", "0.1"))  # share of answers queued for the faithfulness judge
WRITE_TRACES = os.getenv("WRITE_TRACES", "1") == "1"        # JSONL traces under data/traces
# Request logs (traces, OTel spans file, feedback, online-eval queue) are deleted after this many days; 0 = never
TRACE_RETENTION_DAYS = int(os.getenv("TRACE_RETENTION_DAYS", "30"))
OTEL_EXPORT = os.getenv("OTEL_EXPORT", "1") == "1"          # OTel spans (Phoenix if listening + data/otel)

# The Streamlit UI is a client of the API
API_URL = os.getenv("API_URL", "http://localhost:8000")
UI_API_KEY = os.getenv("UI_API_KEY", "")                    # empty = pick a demo key in the UI
# Accounts: UI_AUTH=google = visitors sign in with Google (.streamlit/secrets.toml [auth]); the UI then acts for each
# account with UI_API_KEY, which must be a "provisioner" user. New accounts get these limits (ledgerlens accounts set).
UI_AUTH = os.getenv("UI_AUTH", "off").lower()               # off | google
ADMIN_EMAILS = {e.strip().lower() for e in os.getenv("ADMIN_EMAILS", "").split(",") if e.strip()}  # see Operations
ACCOUNT_RPM = float(os.getenv("ACCOUNT_RPM", "6"))
ACCOUNT_DAILY_USD = float(os.getenv("ACCOUNT_DAILY_USD", "0.10"))
# All users together, per day (0 = no cap): what many accounts can spend at most, whatever their own limits
DAILY_USD_TOTAL = float(os.getenv("DAILY_USD_TOTAL", "0"))

QDRANT_URL = os.getenv("QDRANT_URL", "")          # empty = embedded local store under data/qdrant
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")  # the Qdrant server's key (QDRANT__SERVICE__API_KEY on the server)
PHOENIX_ENDPOINT = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006")
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "")  # SEC requires "Name email"

DATA_DIR = Path(os.getenv("LEDGERLENS_DATA_DIR", ROOT / "data"))
CACHE_DIR = Path(os.getenv("LEDGERLENS_CACHE_DIR", ROOT / ".cache"))
EVAL_DIR = ROOT / "eval"


def display_path(path: Path) -> str:
    """A path for messages: relative to the repo when inside it (DATA_DIR may be elsewhere, e.g. /data in Docker)."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def production_problems(component: str) -> list[str]:
    """Why `component` ("api" | "ui") must not start with LEDGERLENS_ENV=production: demo keys, an open Qdrant, answers
    that fail the output checks shown anyway. Empty = fine, and always empty outside production."""
    import json

    if ENV != "production":
        return []
    problems = []
    if component == "api":
        path = Path(USERS_FILE) if USERS_FILE else None
        if path is None:
            problems.append("USERS_FILE is not set (the API would fall back to the public demo keys)")
        elif path.resolve() == (ROOT / "users.example.json").resolve():
            problems.append("USERS_FILE points at users.example.json (public demo keys)")
        elif not path.is_file():
            problems.append(f"USERS_FILE {path} does not exist")
        else:
            users = json.loads(path.read_text())
            keys = [u.get("api_key", "") for u in users]
            if any(u.get("role") == "provisioner" for u in users) and DAILY_USD_TOTAL <= 0:
                problems.append("DAILY_USD_TOTAL is not set (anyone with a Google account can sign up: cap the total "
                                "spend per day)")
            if any(k.startswith("demo-key") for k in keys):
                problems.append("USERS_FILE contains demo keys (demo-key-*)")
            if any(len(k) < 24 for k in keys):
                problems.append("USERS_FILE has an api_key shorter than 24 characters")
        if QDRANT_URL and not QDRANT_API_KEY:
            problems.append("QDRANT_URL is set but QDRANT_API_KEY is not")
        if GUARDRAIL_ON_FAIL != "withhold":
            problems.append("GUARDRAIL_ON_FAIL must be withhold (answers failing the output checks would be shown)")
    if component == "ui":
        if not UI_API_KEY:
            problems.append("UI_API_KEY is not set (the UI would offer the public demo keys)")
        elif UI_API_KEY.startswith("demo-key"):
            problems.append("UI_API_KEY is a demo key")
        if UI_AUTH not in ("off", "google"):
            problems.append(f"UI_AUTH is {UI_AUTH!r}: off or google")
        elif UI_AUTH == "google" and not streamlit_auth_configured():
            problems.append("UI_AUTH=google but no .streamlit/secrets.toml with an [auth] section (Google client)")
    return problems


def streamlit_auth_configured() -> bool:
    """A secrets.toml where Streamlit looks for it (the working directory, then home) with [auth] and [auth.google]."""
    import tomllib

    for path in (Path.cwd() / ".streamlit" / "secrets.toml", Path.home() / ".streamlit" / "secrets.toml"):
        if path.is_file():
            auth = tomllib.loads(path.read_text()).get("auth", {})
            if auth.get("redirect_uri") and auth.get("cookie_secret") and auth.get("google", {}).get("client_id"):
                return True
    return False
