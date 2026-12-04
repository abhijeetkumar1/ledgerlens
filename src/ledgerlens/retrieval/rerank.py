"""Cross-encoder reranking: re-score a SHORTLIST of candidates by reading query + chunk together.

Bi-encoder (embeddings): query and chunk encoded separately -> fast, precomputable, coarse.
Cross-encoder:           [CLS] query [SEP] chunk [SEP] -> one relevance score. Attention runs ACROSS the query and
                         chunk tokens, so it can see "fiscal 2025" vs a 2023 column, negation, which entity a number
                         belongs to... but it costs one forward pass per pair, so only the top ~50 are reranked.

Score cache (RERANK_CACHE, evaluation only): off (the service) | on | strict. The regression gates rerank the same
(query, shortlist) pairs on every run; caching the scores on disk (.cache/rerank, keyed by sha256 of model, query and
texts) makes reruns ~10x faster, and CI replays the scores recorded here (strict: a miss is an error, never a silent
recomputation on other hardware). `ledgerlens eval ...` turns it on unless set.
"""
import hashlib
import json
import os
import threading

from ledgerlens import config

_models: dict = {}
# One inference at a time: on Apple's GPU (MPS), two threads calling predict() at once crash the process.
_lock = threading.Lock()


def _model(name: str):
    if name not in _models:
        from sentence_transformers import CrossEncoder  # lazy: pulls in torch
        _models[name] = CrossEncoder(name, token=config.HF_TOKEN)
    return _models[name]


class RerankCacheMiss(LookupError):
    """RERANK_CACHE=strict and these scores weren't recorded."""


def _cache_path(query: str, texts: list[str], model: str):
    key = hashlib.sha256(json.dumps([model, query, texts]).encode()).hexdigest()
    return config.CACHE_DIR / "rerank" / key[:2] / f"{key}.json"


def rerank_scores(query: str, texts: list[str], model: str = config.RERANK_MODEL) -> list[float]:
    """Relevance score per text (higher = more relevant). ms-marco cross-encoders output a raw logit."""
    if not texts:
        return []
    mode = os.getenv("RERANK_CACHE", "off")
    path = _cache_path(query, texts, model) if mode != "off" else None
    if path is not None and path.exists():
        return json.loads(path.read_text())
    if mode == "strict":
        raise RerankCacheMiss(f"RERANK_CACHE=strict: {model} scores for {query[:60]!r} ({len(texts)} texts) not cached")
    m = _model(model)
    with _lock:
        scores = [float(s) for s in m.predict([(query, t) for t in texts], batch_size=32)]
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(scores))
        tmp.replace(path)
    return scores
