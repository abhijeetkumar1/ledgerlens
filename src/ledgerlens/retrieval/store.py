"""Qdrant vector store: one collection per (chunk set, embedding model), so vectors of different chunkings or models
never mix.

Local mode (QDRANT_URL empty): an embedded store under <workspace>/qdrant with exact (brute-force) search, for
development. Server mode (Docker qdrant/qdrant, Qdrant Cloud): same API with HNSW and payload indexes.
Qdrant point ids must be unsigned ints or UUIDs, so a chunk id becomes a deterministic UUID5: re-upserting the same
chunk overwrites it instead of duplicating it. Texts live in the chunk store, not here: payloads are only the
fields that filters need, plus the chunk id.
"""
import atexit
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from ledgerlens import config
from ledgerlens.retrieval.filters import to_qdrant_filter

_NS = uuid.UUID("6f1c2b9e-0000-4000-8000-000000000007")
PAYLOAD_KEYS = ("ticker", "fiscal_year", "item", "kind", "accession")
_local_clients: dict[str, QdrantClient] = {}


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


def open_client(local_path: Path, url: str = config.QDRANT_URL) -> QdrantClient:
    if url:
        # plain http inside the compose network: the client warns about a key over http, harmless there
        return QdrantClient(url=url, api_key=config.QDRANT_API_KEY or None)
    key = str(local_path)
    if key not in _local_clients:  # local mode takes a file lock on the directory: one client per process
        local_path.mkdir(parents=True, exist_ok=True)
        _local_clients[key] = QdrantClient(path=key)
    return _local_clients[key]


def close_client(local_path: Path) -> None:
    c = _local_clients.pop(str(local_path), None)
    if c is not None:
        c.close()


@atexit.register
def _close_local_clients() -> None:
    """Close before interpreter teardown; QdrantClient.__del__ at shutdown prints an ImportError traceback."""
    for c in _local_clients.values():
        c.close()
    _local_clients.clear()


class VectorStore:
    def __init__(self, client: QdrantClient, exact: bool = False):
        """exact=True forces brute-force search on a server too (HNSW is approximate: results can change from one
        index build to the next, which an eval gate with exact baselines cannot tolerate). Local mode is always exact."""
        self.client = client
        self.local = type(client._client).__name__ == "QdrantLocal"
        self.exact = exact and not self.local  # local search is brute force already (and warns on search_params)

    def exists(self, name: str) -> bool:
        return self.client.collection_exists(name)

    def ensure(self, name: str, dim: int) -> None:
        if self.client.collection_exists(name):
            have = self.client.get_collection(name).config.params.vectors.size
            if have != dim:
                raise ValueError(f"collection {name} has {have}-d vectors, got {dim}-d")
            return
        self.client.create_collection(name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
        if not self.local:  # payload indexes only exist on a server
            for key, schema in [("ticker", "keyword"), ("fiscal_year", "integer"), ("accession", "keyword"),
                                ("kind", "keyword")]:
                self.client.create_payload_index(name, key, field_schema=schema)

    def upsert(self, name: str, rows: list[dict], vectors: np.ndarray, batch: int = 256) -> None:
        for s in range(0, len(rows), batch):
            self.client.upsert(name, points=[
                models.PointStruct(id=point_id(r["id"]), vector=v.tolist(),
                                   payload={"chunk_id": r["id"], **{k: r[k] for k in PAYLOAD_KEYS if k in r}})
                for r, v in zip(rows[s:s + batch], vectors[s:s + batch])])

    def delete_accession(self, name: str, accession: str) -> None:
        if self.client.collection_exists(name):
            self.client.delete(name, points_selector=models.FilterSelector(filter=to_qdrant_filter({"accession": [accession]})))

    def count(self, name: str, filters: dict | None = None) -> int:
        if not self.client.collection_exists(name):
            return 0
        return self.client.count(name, count_filter=to_qdrant_filter(filters), exact=True).count

    def search(self, name: str, vector: np.ndarray, k: int, filters: dict | None = None) -> list[tuple[str, float]]:
        """Top-k (chunk_id, cosine similarity), best first."""
        res = self.client.query_points(name, query=vector.tolist(), limit=k, query_filter=to_qdrant_filter(filters),
                                       with_payload=["chunk_id"],
                                       search_params=models.SearchParams(exact=True) if self.exact else None)
        return [(p.payload["chunk_id"], float(p.score)) for p in res.points]
