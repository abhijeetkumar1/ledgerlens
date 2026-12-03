"""Text embeddings with a disk cache.

Same input + same model => same vector, so every vector is cached on disk by sha256(model + text). The key format
is the one rag-mastery used, so a copy of its cache serves identical vectors (that is how the Phase 5 numbers are
reproduced without API calls). The model name is part of the key: switching model never mixes vectors.

Providers: "hf" (local sentence-transformers, no key) or "openai". offline=True serves the cache only and raises on a
miss instead of calling the API: a reproduction run must not silently embed with a different model version.
"""
import hashlib
import json
import re
import threading
from pathlib import Path

import numpy as np

from ledgerlens import config
from ledgerlens.llm import MissingAPIKey

_hf_models: dict = {}
_hf_lock = threading.Lock()  # concurrent encode() calls on Apple's GPU (MPS) crash the process
_openai_client = None


class EmbeddingCacheMiss(RuntimeError):
    pass


def query_prefix(model: str) -> str:
    """Asymmetric models want an instruction on the QUERY side only (BGE v1.5); OpenAI models are symmetric."""
    if model.startswith("BAAI/bge-") and "-en" in model:
        return "Represent this sentence for searching relevant passages: "
    return ""


class Embedder:
    def __init__(self, provider: str = config.EMBED_PROVIDER, model: str = config.EMBED_MODEL,
                 offline: bool = False, cache_dir: Path | None = None, batch_size: int = 256):
        if provider not in ("hf", "openai"):
            raise ValueError(f"EMBED_PROVIDER must be hf or openai, got {provider!r}")
        self.provider, self.model, self.offline, self.batch_size = provider, model, offline, batch_size
        self.cache_dir = cache_dir or config.CACHE_DIR / "embeddings"

    def _cache_path(self, text: str) -> Path:
        return self.cache_dir / f"{hashlib.sha256(f'{self.model}::{text}'.encode()).hexdigest()}.json"

    def _remote(self, texts: list[str]) -> list[list[float]]:
        if self.provider == "hf":
            if self.model not in _hf_models:
                from sentence_transformers import SentenceTransformer  # lazy: pulls in torch
                _hf_models[self.model] = SentenceTransformer(self.model, token=config.HF_TOKEN)
            with _hf_lock:  # normalized, so dot == cosine (OpenAI vectors come normalized)
                return _hf_models[self.model].encode(texts, normalize_embeddings=True).tolist()
        global _openai_client
        if _openai_client is None:
            if not config.OPENAI_API_KEY:
                raise MissingAPIKey("EMBED_PROVIDER=openai needs OPENAI_API_KEY in .env")
            from openai import OpenAI
            _openai_client = OpenAI(api_key=config.OPENAI_API_KEY, max_retries=8)
        resp = _openai_client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]

    def embed(self, texts: list[str]) -> np.ndarray:
        """(n, d) float32. Cache hits are read from disk; misses are embedded in batches and written back."""
        vectors: list = [None] * len(texts)
        misses = []
        for i, t in enumerate(texts):
            p = self._cache_path(t)
            if p.exists():
                vectors[i] = json.loads(p.read_text())
            else:
                misses.append(i)
        if misses and self.offline:
            raise EmbeddingCacheMiss(f"{len(misses)} of {len(texts)} texts not in the {self.model} cache "
                                     f"(offline mode), e.g. {texts[misses[0]][:80]!r}")
        for s in range(0, len(misses), self.batch_size):
            idx = misses[s:s + self.batch_size]
            for i, vec in zip(idx, self._remote([texts[i] for i in idx])):
                vectors[i] = vec
                p = self._cache_path(texts[i])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(vec))
        return np.array(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([query_prefix(self.model) + query])[0]

    @property
    def slug(self) -> str:
        """Model name usable in a collection name: 'BAAI/bge-small-en-v1.5' -> 'bge-small-en-v1-5'."""
        return re.sub(r"[^a-zA-Z0-9]+", "-", self.model.split("/")[-1]).strip("-").lower()
