"""Central settings. Every model name and provider comes from the environment (.env); never hardcode them."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

# Chat provider is pluggable: openai | anthropic | stub (stub = no LLM calls; rule plan + extractive answer)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
CHAT_MODEL = os.getenv("CHAT_MODEL", "")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# Embeddings: hf (local, no key) | openai
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "hf").lower()
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
HF_TOKEN = os.getenv("HF_TOKEN") or None          # only for gated models / higher Hub rate limits

QDRANT_URL = os.getenv("QDRANT_URL", "")          # empty = embedded local store under data/qdrant
PHOENIX_ENDPOINT = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006")
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "")  # SEC requires "Name email"

DATA_DIR = Path(os.getenv("LEDGERLENS_DATA_DIR", ROOT / "data"))
CACHE_DIR = Path(os.getenv("LEDGERLENS_CACHE_DIR", ROOT / ".cache"))
EVAL_DIR = ROOT / "eval"
