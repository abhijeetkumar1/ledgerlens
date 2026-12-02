"""Reciprocal Rank Fusion: combine ranked lists from different retrievers (BM25 + dense) into one ranking.

BM25 scores are unbounded (0..~30), cosine scores live in a narrow band (~0.4..0.8): they can't be added. RRF ignores
scores and uses RANKS:  score(d) = Σ_r 1 / (k + rank_r(d)).
"""


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """rankings: lists of doc ids, best first. k=60 is the constant from the original paper (Cormack et al., 2009):
    it damps the gap between rank 1 and rank 2 so no single list dominates. Ties keep first-seen order."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])
