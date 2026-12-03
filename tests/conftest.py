"""Shared fixtures: a fake two-company workspace (ACME, WIDG) with a word-overlap reranker (no network, no model)."""
import re
import sys
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).parent))

from fakes import FakeEdgar, FakeEmbedder

from ledgerlens.ingest import pipeline as ingest
from ledgerlens.platform.resilience import BREAKERS
from ledgerlens.retrieval import retriever as retriever_mod
from ledgerlens.retrieval.retriever import Retriever
from ledgerlens.retrieval.store import VectorStore
from ledgerlens.workspace import Workspace


def overlap(query, texts, model=None):
    q = set(re.findall(r"\w+", query.lower()))
    return [float(len(q & set(re.findall(r"\w+", t.lower())))) for t in texts]


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setattr(retriever_mod, "rerank_scores", overlap)
    w = Workspace(tmp_path / "index", store=VectorStore(QdrantClient(":memory:")))
    ingest.ingest(["ACME", "WIDG"], 2, w, FakeEmbedder(tmp_path), FakeEdgar(), log=lambda _: None)
    return w


def retriever(ws, tmp_path, index="structctx350"):
    return Retriever(ws, FakeEmbedder(tmp_path), index)


@pytest.fixture(autouse=True)
def closed_breakers():
    """Circuit breakers are process-wide: every test starts with all of them closed."""
    for b in BREAKERS.values():
        b.success()
    yield
    for b in BREAKERS.values():
        b.success()
