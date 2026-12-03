"""Ingest: ticker -> latest 10-Ks -> parse -> structure -> chunk sets -> embed -> Qdrant (+ chunk store for BM25).

Idempotent, per filing (accession number), in two stages, each recorded in the workspace registry:
  chunked   the chunk files exist and were built with the current CHUNK_VERSION
  embedded  for this embedding model, every dense chunk set is in Qdrant with the recorded count, built from the
            current CHUNK_VERSION
A filing whose stages are both current is skipped: no download, no parse, no embedding (EDGAR's filing list is
still fetched, to learn which 10-Ks are the latest). A new embedding model only re-embeds
(no download, no parse); a new CHUNK_VERSION redoes both. Points are deleted per accession before an upsert, so a
re-index never leaves stale chunks behind, and the registry is written only after a stage completes.
With an LLM, a third stage extracts company relations from each ticker's latest filing (ingest.relations).
"""
from collections.abc import Callable
from dataclasses import dataclass

from ledgerlens.embeddings import Embedder
from ledgerlens.ingest.chunks import CHUNK_VERSION, build_rows
from ledgerlens.ingest.contextual import company_name
from ledgerlens.ingest.edgar import Edgar, Filing
from ledgerlens.ingest.parse import structure_filing
from ledgerlens.ingest.relations import extract_relations
from ledgerlens.llm import LLM
from ledgerlens.workspace import CHUNK_SETS, DENSE_SETS, Workspace


@dataclass
class Result:
    key: str
    action: str  # "skipped" | "embedded" | "indexed"
    counts: dict[str, int]


def filing_key(f: Filing) -> str:
    return f"{f.ticker}_FY{f.fiscal_year}_{f.accession}"


def _chunked(ws: Workspace, entry: dict | None) -> bool:
    return bool(entry and entry.get("chunked") == CHUNK_VERSION
                and all(ws.chunk_path(s, entry["key"]).exists() for s in CHUNK_SETS))


def _embedded(ws: Workspace, entry: dict, embedder: Embedder) -> bool:
    if entry.get("embedded", {}).get(embedder.model) != CHUNK_VERSION:
        return False
    return all(ws.store.count(ws.collection(s, embedder.slug), {"accession": [entry["accession"]]}) == entry["counts"][s]
               for s in DENSE_SETS)


def index_filing(f: Filing, ws: Workspace, embedder: Embedder, edgar: Edgar | None) -> Result:
    reg = ws.registry()
    entry = reg.get(f.accession)
    key = filing_key(f)
    if _chunked(ws, entry) and _embedded(ws, entry, embedder):
        return Result(key, "skipped", entry["counts"])

    action = "embedded"
    if not _chunked(ws, entry):
        if edgar is None:
            raise RuntimeError(f"{key} must be (re)parsed but no EDGAR client was given")
        meta = {**f.to_dict(), "company": company_name(f.ticker, f.company)}
        rows = build_rows(meta, structure_filing(edgar.download(f)))
        for s in CHUNK_SETS:
            ws.write_chunks(s, key, rows[s])
        entry = {**f.to_dict(), "key": key, "chunked": CHUNK_VERSION, "embedded": {},  # old vectors are now stale
                 "counts": {s: len(rows[s]) for s in CHUNK_SETS}}
        reg[f.accession] = entry
        ws.save_registry(reg)
        action = "indexed"

    for s in DENSE_SETS:
        rows = ws.read_chunks(s, key)
        vectors = embedder.embed([r["text"] for r in rows])
        name = ws.collection(s, embedder.slug)
        ws.store.ensure(name, vectors.shape[1])
        ws.store.delete_accession(name, f.accession)
        ws.store.upsert(name, rows, vectors)
    reg = ws.registry()
    reg[f.accession]["embedded"][embedder.model] = CHUNK_VERSION
    ws.save_registry(reg)
    return Result(key, action, entry["counts"])


def ingest(tickers: list[str], years: int, ws: Workspace, embedder: Embedder, edgar: Edgar,
           log: Callable[[str], None] = print, llm: LLM | None = None) -> list[Result]:
    """The latest `years` 10-Ks of each ticker; with `llm`, then the relations of each ticker's latest filing."""
    filings = []
    for t in tickers:
        filings += edgar.latest_10ks(t, years)
    return ingest_filings(filings, ws, embedder, edgar, log, llm)


def ingest_filings(filings: list[Filing], ws: Workspace, embedder: Embedder, edgar: Edgar | None,
                   log: Callable[[str], None] = print, llm: LLM | None = None) -> list[Result]:
    out = []
    for f in filings:
        r = index_filing(f, ws, embedder, edgar)
        log(f"{r.action:8s} {r.key}  " + "  ".join(f"{s}={n}" for s, n in r.counts.items()))
        out.append(r)
    if llm is not None:
        extract_relations(ws, llm, log)
    return out
