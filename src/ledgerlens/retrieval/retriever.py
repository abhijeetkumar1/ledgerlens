"""Hybrid retrieval over one index of a workspace:

    query ─┬─► dense (Qdrant, top-N, filter) ─┐
           │                                   ├─► RRF ─► top-N candidates ─► cross-encoder rerank ─► top-k
           └─► BM25  (top-N, mask=filter)     ┘                                         │
                                                       parent-child index: k×3 children ─► their parents, top-k

Indexes: "structctx350" (contextual 350-token chunks) or "parent-child" (child200 searched, parent800 returned).

retrieve_for_plan() runs a planner's sub-questions: k split across them, each with its own {ticker, filing_years}
filter, each searched with its rewrite AND the user's own words (a rewrite may add words, it must never be the only
query: the planner once rewrote "purchases of property and equipment", the filing's exact phrase, into "capital
expenditures"), fused with RRF and reranked once against the sub-question.

Access control: `allowed` tickers become part of every sub-question's filter (a PRE-filter inside Qdrant and the
BM25 mask), so chunks of other companies are never candidates. With dense_fallback=True a failed query embedding
(API down, breaker open) degrades to BM25 only instead of failing the request.
"""
from ledgerlens import config
from ledgerlens.embeddings import Embedder
from ledgerlens.platform.resilience import BREAKERS
from ledgerlens.retrieval.bm25 import BM25Index
from ledgerlens.retrieval.filters import to_mask
from ledgerlens.retrieval.fusion import rrf
from ledgerlens.retrieval.parent_child import expand_to_parents
from ledgerlens.retrieval.rerank import rerank_scores
from ledgerlens.workspace import Workspace

INDEXES = {"structctx350": ("structctx350", None), "parent-child": ("child200", "parent800")}
CHILD_FACTOR = 3  # retrieve 3x as many children as parents wanted: several children often share a parent
META_KEYS = ("ticker", "fiscal_year", "item", "section", "url", "kind", "accession")


class Retriever:
    def __init__(self, ws: Workspace, embedder: Embedder, index: str = "structctx350",
                 rerank_model: str = config.RERANK_MODEL):
        if index not in INDEXES:
            raise ValueError(f"index must be one of {list(INDEXES)}, got {index!r}")
        searched, parent_set = INDEXES[index]
        self.index, self.ws, self.embedder, self.rerank_model = index, ws, embedder, rerank_model
        self.dense_fallback = False  # True: an embedding failure -> BM25 only (noted as degraded "embed")
        self.rows = ws.load_rows(searched)
        if not self.rows:
            raise SystemExit(f"no filings in {ws.root}: run `ledgerlens ingest TICKER ...` first")
        self.by_id = {r["id"]: r for r in self.rows}
        self.parents = {r["id"]: r for r in ws.load_rows(parent_set)} if parent_set else None
        self.bm25 = BM25Index([r["text"] for r in self.rows])
        self.collection = ws.collection(searched, embedder.slug)
        n = ws.store.count(self.collection)
        if n != len(self.rows):
            raise SystemExit(f"{self.collection} has {n} vectors but the chunk store has {len(self.rows)} rows: "
                             f"run `ledgerlens ingest` again with EMBED_MODEL={embedder.model}")

    def warmup(self) -> None:
        """Load the reranker (and torch) now, not inside the first request (~10 s cold start)."""
        rerank_scores("warm up", ["warm up"], self.rerank_model)

    def dense(self, query: str, n: int, filters: dict | None = None) -> list[tuple[str, float]]:
        if not self.dense_fallback:
            return self._dense(query, n, filters)
        return BREAKERS["embed"].call(self._dense, lambda *_: [], query, n, filters)[0]

    def _dense(self, query: str, n: int, filters: dict | None = None) -> list[tuple[str, float]]:
        return self.ws.store.search(self.collection, self.embedder.embed_query(query), n, filters)

    def sparse(self, query: str, n: int, filters: dict | None = None) -> list[tuple[str, float]]:
        return [(self.rows[i]["id"], s) for i, s in self.bm25.search(query, n, mask=to_mask(filters, self.rows))]

    def search(self, query: str, k: int, filters: dict | None = None, rerank: bool = True,
               n_candidates: int = 50) -> list[dict]:
        """Top-k rows of the SEARCHED chunk set (children, for parent-child), with every stage's rank and score."""
        d = self.dense(query, n_candidates, filters)
        b = self.sparse(query, n_candidates, filters)
        stages: dict[str, dict] = {}
        for rank, (i, s) in enumerate(d, 1):
            stages.setdefault(i, {}).update(dense_rank=rank, dense_score=s)
        for rank, (i, s) in enumerate(b, 1):
            stages.setdefault(i, {}).update(bm25_rank=rank, bm25_score=s)
        fused = rrf([[i for i, _ in d], [i for i, _ in b]])[:n_candidates]
        hits = [{"id": i, "text": self.by_id[i]["text"], "meta": self._meta(self.by_id[i]), "rrf_score": s,
                 "fused_rank": r, **stages[i]} for r, (i, s) in enumerate(fused, 1)]
        if rerank and hits:
            for h, s in zip(hits, rerank_scores(query, [h["text"] for h in hits], self.rerank_model)):
                h["rerank_score"] = s
            hits.sort(key=lambda h: -h["rerank_score"])
        out = hits[:k]
        for h in out:
            h["score"] = h.get("rerank_score", h["rrf_score"])
        return out

    def retrieve(self, query: str, k: int = 6, filters: dict | None = None, rerank: bool = True,
                 n_candidates: int = 50) -> list[dict]:
        """The k passages to show the LLM: chunks, or for parent-child the parents of the best children."""
        if self.parents is None:
            return self.search(query, k, filters, rerank, n_candidates)
        children = self.search(query, k * CHILD_FACTOR, filters, rerank, n_candidates)
        out = expand_to_parents(children, self.by_id, self.parents, k)
        for p in out:
            p["meta"] = self._meta(self.parents[p["id"]])
        return out

    def search_multi(self, queries: list[str], rerank_query: str, k: int, filters: dict | None = None,
                     n_candidates: int = 50) -> list[dict]:
        """Hybrid candidates for EACH query, RRF across all of them, then ONE rerank against `rerank_query`."""
        per_query = [self.search(q, n_candidates, filters, rerank=False, n_candidates=n_candidates) for q in queries]
        fused = rrf([[h["id"] for h in hits] for hits in per_query])[:n_candidates]
        hits = [{"id": i, "text": self.by_id[i]["text"], "meta": self._meta(self.by_id[i]), "rrf_score": s,
                 "fused_rank": r} for r, (i, s) in enumerate(fused, 1)]
        for h, s in zip(hits, rerank_scores(rerank_query, [h["text"] for h in hits], self.rerank_model)):
            h["rerank_score"] = h["score"] = s
        hits.sort(key=lambda h: -h["rerank_score"])
        return hits[:k]

    @staticmethod
    def plan_filter(sub: dict, allowed: set[str] | None = None) -> dict | None:
        """A sub-question's filter, intersected with the allowed tickers (None = no restriction)."""
        tickers = [sub["ticker"]] if sub["ticker"] else None
        if allowed is not None:
            tickers = sorted(set(tickers or allowed) & allowed)
        f = {**({"ticker": tickers} if tickers is not None else {}),
             **({"fiscal_year": sub["filing_years"]} if sub["filing_years"] else {})}
        return f or None

    def _search_plan(self, question: str, subs: list[dict], k: int, allowed: set[str] | None = None) -> list[dict]:
        k_each = k if len(subs) == 1 else max(2, k // len(subs))
        hits = []
        for s in subs:
            f = self.plan_filter(s, allowed)
            if f and f.get("ticker") == []:  # nothing this user may see: never search unfiltered
                continue
            if s["question"] != question:
                sub_hits = self.search_multi([s["question"], question], s["question"], k_each, f)
            else:
                sub_hits = self.search(s["question"], k_each, f)
            for h in sub_hits:
                h["sub_question"] = s["question"]
            hits += sub_hits
        return hits

    def retrieve_for_plan(self, question: str, subs: list[dict], k: int = 6,
                          allowed: set[str] | None = None) -> list[dict]:
        """The passages for a plan, grouped by sub-question. A chunk found by two sub-questions appears twice (as
        measured in rag-mastery). Parent-child: CHILD_FACTOR*k children, then per sub-question their parents,
        deduplicated across sub-questions."""
        if self.parents is None:
            return self._search_plan(question, subs, k, allowed)
        children = self._search_plan(question, subs, k * CHILD_FACTOR, allowed)
        k_each = k if len(subs) == 1 else max(2, k // len(subs))
        groups: dict[str, list[dict]] = {}
        for h in children:
            groups.setdefault(h["sub_question"], []).append(h)
        out, seen = [], set()
        for group in groups.values():
            fresh = [h for h in group if self.by_id[h["id"]]["parent_id"] not in seen]
            for p in expand_to_parents(fresh, self.by_id, self.parents, k_each):
                p["meta"] = self._meta(self.parents[p["id"]])
                seen.add(p["id"])
                out.append(p)
        return out

    @staticmethod
    def _meta(r: dict) -> dict:
        return {k: r[k] for k in META_KEYS if k in r}
