"""Where an index lives on disk. Ingest writes a workspace, the Retriever reads it.

    <root>/filings.json                      registry: one entry per accession (what was chunked and embedded, how)
    <root>/chunks/<set>/<TICKER>_FY<year>_<accession>.jsonl   chunk rows per chunk set and filing
    <root>/relations/<filing key>.json       company relations of a ticker's latest filing (ingest.relations)
    <root>/qdrant/                           embedded Qdrant (unless QDRANT_URL points at a server)

The default workspace is data/index. The eval gate uses its own (data/eval, collection prefix "eval_") over a pinned
corpus, so ingesting more tickers never changes the evaluation.
"""
import json
from pathlib import Path

from ledgerlens import config
from ledgerlens.retrieval.store import VectorStore, close_client, open_client

CHUNK_SETS = ("structctx350", "parent800", "child200")
DENSE_SETS = ("structctx350", "child200")  # parent800 is looked up by id after its children are retrieved


class Workspace:
    def __init__(self, root: Path | None = None, prefix: str = "", store: VectorStore | None = None,
                 exact: bool = False):
        self.root = root or config.DATA_DIR / "index"
        self.prefix = prefix
        self._store = store
        self._owns_store = store is None
        self.exact = exact

    @property
    def store(self) -> VectorStore:
        if self._store is None:
            self._store = VectorStore(open_client(self.root / "qdrant"), exact=self.exact)
        return self._store

    def reopen_store(self) -> None:
        """Reload a local store from disk after writing to it. Qdrant local keeps freshly upserted vectors in float32
        but reloads persisted ones as float64, so near-tied dense scores can rank differently in the process that
        wrote the index than in every later one. Search the reloaded state, so results don't depend on that."""
        if self._owns_store and self._store is not None and self._store.local:
            close_client(self.root / "qdrant")
            self._store = None

    def collection(self, chunk_set: str, embed_slug: str) -> str:
        return f"{self.prefix}10k_{embed_slug}_{chunk_set}"

    # ---- registry
    @property
    def registry_path(self) -> Path:
        return self.root / "filings.json"

    def registry(self) -> dict[str, dict]:
        return json.loads(self.registry_path.read_text()) if self.registry_path.exists() else {}

    def save_registry(self, reg: dict[str, dict]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.registry_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(reg, indent=1, sort_keys=True))
        tmp.replace(self.registry_path)  # atomic: a crash never leaves a half-written registry

    # ---- chunk rows
    def chunk_path(self, chunk_set: str, key: str) -> Path:
        return self.root / "chunks" / chunk_set / f"{key}.jsonl"

    def write_chunks(self, chunk_set: str, key: str, rows: list[dict]) -> None:
        p = self.chunk_path(chunk_set, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))

    def read_chunks(self, chunk_set: str, key: str) -> list[dict]:
        text = self.chunk_path(chunk_set, key).read_text()
        return [json.loads(line) for line in text.splitlines() if line]

    # ---- company relations (ingest.relations)
    def relations_path(self, key: str) -> Path:
        return self.root / "relations" / f"{key}.json"

    def write_relations(self, key: str, edges: list[dict]) -> None:
        p = self.relations_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(edges, indent=1, ensure_ascii=False))

    def load_rows(self, chunk_set: str) -> list[dict]:
        """All rows of a chunk set over the registered filings, in a stable order (by ticker, fiscal year, accession):
        BM25 ties and RRF ties are broken by row order, so it must not depend on ingest order."""
        keys = sorted(e["key"] for e in self.registry().values() if e.get("chunked"))
        return [r for k in keys for r in self.read_chunks(chunk_set, k)]
