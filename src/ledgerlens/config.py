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
# Streaming vs output checks: post = stream, then the verdict (low time to first token); buffer = hold the answer
# until it is checked. GUARDRAIL_ON_FAIL=withhold replaces an answer that fails the checks (sources still shown).
GUARDRAIL_MODE = os.getenv("GUARDRAIL_MODE", "post").lower()
GUARDRAIL_ON_FAIL = os.getenv("GUARDRAIL_ON_FAIL", "warn").lower()
ONLINE_EVAL_RATE = float(os.getenv("ONLINE_EVAL_RATE", "0.1"))  # share of answers queued for the faithfulness judge
WRITE_TRACES = os.getenv("WRITE_TRACES", "1") == "1"        # JSONL traces under data/traces
OTEL_EXPORT = os.getenv("OTEL_EXPORT", "1") == "1"          # OTel spans (Phoenix if listening + data/otel)

# The Streamlit UI is a client of the API
API_URL = os.getenv("API_URL", "http://localhost:8000")
UI_API_KEY = os.getenv("UI_API_KEY", "")                    # empty = pick a demo key in the UI

QDRANT_URL = os.getenv("QDRANT_URL", "")          # empty = embedded local store under data/qdrant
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
