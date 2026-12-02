"""One filing's structured sections -> the chunk rows of every index.

  structctx350  table-aware chunks (350 tokens, overlap 50) with the contextual header line prepended
  parent800     parent chunks (800 tokens, with header): what the LLM reads in parent-child retrieval
  child200      children of each parent (200 tokens, with header, parent_id): what parent-child searches

Every row: id, text (what is embedded, BM25-indexed and shown to the LLM), body (the filing's own text, used to
derive relevance labels), ctx_header, kind (text|table), caption, ticker, fiscal_year, item, section, url, accession.
"""
from ledgerlens.ingest.chunking import recursive_chunks, structured_chunks, table_pieces
from ledgerlens.ingest.contextual import context_header
from ledgerlens.ingest.structure import render_table

CHUNK_SIZE, CHUNK_OVERLAP = 350, 50
PARENT_SIZE, PARENT_OVERLAP = 800, 100
CHILD_SIZE, CHILD_OVERLAP = 200, 30
# Bump when parsing, chunking or the header format changes: every filing is then re-indexed on the next ingest.
CHUNK_VERSION = "structctx350.parent800.child200/v1"


def _row(f: dict, sec: dict, i: int, kind: str, body: str, caption: str) -> dict:
    h = context_header(f["company"], f["ticker"], f["fiscal_year"], f["period_end"], sec["item"])  # caption: in body
    return {"id": f"{f['ticker']}_FY{f['fiscal_year']}_{sec['item'].replace(' ', '')}_{i:03d}",
            "text": f"{h}\n{body}", "body": body, "ctx_header": h, "kind": kind, "caption": caption,
            "ticker": f["ticker"], "fiscal_year": f["fiscal_year"], "item": sec["item"],
            "section": sec["title"][:120], "url": f["url"], "accession": f["accession"]}


def build_rows(filing: dict, sections: list[dict]) -> dict[str, list[dict]]:
    """filing: ticker, company, fiscal_year, period_end, url, accession. sections: parse.structure_filing output."""
    out: dict[str, list[dict]] = {"structctx350": [], "parent800": [], "child200": []}
    # numbering continues if a filing repeats an Item heading, so ids stay unique (Qdrant point ids derive from them)
    next_chunk: dict[str, int] = {}
    next_parent: dict[str, int] = {}
    for sec in sections:
        start = next_chunk.get(sec["item"], 0)
        chunks = structured_chunks(sec["blocks"], CHUNK_SIZE, CHUNK_OVERLAP)
        for i, c in enumerate(chunks, start):
            out["structctx350"].append(_row(filing, sec, i, c["kind"], c["body"], c["caption"]))
        next_chunk[sec["item"]] = start + len(chunks)
        start = next_parent.get(sec["item"], 0)
        parents = structured_chunks(sec["blocks"], PARENT_SIZE, PARENT_OVERLAP)
        next_parent[sec["item"]] = start + len(parents)
        for i, p in enumerate(parents, start):
            parent = _row(filing, sec, i, p["kind"], p["body"], p["caption"])
            out["parent800"].append(parent)
            # children re-split the PARENT, so every child lies inside exactly one parent
            bodies = ([render_table(p["caption"], p["header"], rows)
                       for rows in table_pieces(p["header"], p["rows"], CHILD_SIZE, p["caption"])]
                      if p["kind"] == "table" else recursive_chunks(p["body"], CHILD_SIZE, CHILD_OVERLAP))
            for j, b in enumerate(bodies):
                child = _row(filing, sec, i, p["kind"], b, p["caption"])
                child["id"] = f"{parent['id']}_c{j:02d}"
                child["parent_id"] = parent["id"]
                out["child200"].append(child)
    return out
