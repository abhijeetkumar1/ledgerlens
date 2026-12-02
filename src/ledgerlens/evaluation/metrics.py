"""Retrieval metrics and statistics.

Metrics take a ranked list of chunk ids and a {chunk_id: grade} dict of relevant chunks (grade 2 = the evidence in
the filing the question is about, 1 = the same evidence in another filing, or a chunk with all the answer's figures).
"""
import math
import random


def recall_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    return len(set(ranked[:k]) & rel.keys()) / len(rel) if rel else 0.0


def hit_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    return float(bool(set(ranked[:k]) & rel.keys()))


def mrr_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    return next((1.0 / r for r, i in enumerate(ranked[:k], 1) if i in rel), 0.0)


def ndcg_at(ranked: list[str], rel: dict[str, int], k: int) -> float:
    """DCG = Σ (2^grade − 1) / log2(rank + 1), normalized by the DCG of the ideal ordering."""
    dcg = sum((2 ** rel.get(i, 0) - 1) / math.log2(r + 1) for r, i in enumerate(ranked[:k], 1))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(r + 1) for r, g in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0


METRICS = {"hit": hit_at, "recall": recall_at, "mrr": mrr_at, "ndcg": ndcg_at}


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile-bootstrap CI: resample the QUESTIONS with replacement."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return sum(values) / len(values), means[int(0.025 * n)], means[int(0.975 * n)]


def paired_bootstrap(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float, float]:
    """Difference b − a on the SAME questions: mean, 95% CI, and P(diff ≤ 0)."""
    rng = random.Random(seed)
    diffs = [y - x for x, y in zip(a, b)]
    boots = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n))
    return sum(diffs) / len(diffs), boots[int(0.025 * n)], boots[int(0.975 * n)], sum(d <= 0 for d in boots) / n
