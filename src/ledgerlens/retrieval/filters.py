"""Metadata filters: restrict retrieval to chunks whose metadata matches.

A filter is a plain dict:  {"ticker": ["MSFT", "AMZN"], "fiscal_year": [2025]}   (values OR-ed, keys AND-ed)
The same filter is applied to both retrievers:
  to_qdrant_filter()  -> Qdrant Filter (dense side, filtered inside the vector DB)
  to_mask()           -> boolean array over chunk rows (BM25 side, our own index)
Who builds the filter (the query planner) is not retrieval's business.
"""
import numpy as np
from qdrant_client import models


def to_qdrant_filter(f: dict | None) -> models.Filter | None:
    if not f:
        return None
    return models.Filter(must=[models.FieldCondition(key=k, match=models.MatchAny(any=list(v))) for k, v in f.items()])


def to_mask(f: dict | None, rows: list[dict]) -> np.ndarray | None:
    if not f:
        return None
    return np.array([all(r.get(k) in v for k, v in f.items()) for r in rows], dtype=bool)
