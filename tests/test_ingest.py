"""Ingest idempotency, with a fake EDGAR, a deterministic fake embedder and an in-memory Qdrant (no network, no model)."""
import pytest
from fakes import FakeEdgar, FakeEmbedder
from qdrant_client import QdrantClient

from ledgerlens.ingest import chunks as chunks_mod
from ledgerlens.ingest import pipeline
from ledgerlens.retrieval.retriever import Retriever
from ledgerlens.retrieval.store import VectorStore
from ledgerlens.workspace import DENSE_SETS, Workspace


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path / "index", store=VectorStore(QdrantClient(":memory:")))


def counts_in_qdrant(ws, emb):
    return {s: ws.store.count(ws.collection(s, emb.slug)) for s in DENSE_SETS}


def run(ws, emb, edgar, tickers=("ACME", "WIDG"), years=2):
    return pipeline.ingest(list(tickers), years, ws, emb, edgar, log=lambda _: None)


def test_first_ingest_indexes_every_filing(ws, tmp_path):
    edgar, emb = FakeEdgar(), FakeEmbedder(tmp_path)
    res = run(ws, emb, edgar)
    assert [r.action for r in res] == ["indexed"] * 3
    assert sorted(edgar.downloads) == sorted(f.accession for fs in edgar.filings.values() for f in fs)
    want = {s: sum(r.counts[s] for r in res) for s in DENSE_SETS}
    assert counts_in_qdrant(ws, emb) == want and all(n > 0 for n in want.values())
    reg = ws.registry()
    assert set(reg) == set(edgar.downloads)
    assert reg["0000000002-25-000001"]["fiscal_year"] == 2025  # FY = year the period ends (Jan 2025)


def test_second_ingest_skips_without_download_or_embedding(ws, tmp_path):
    edgar, emb = FakeEdgar(), FakeEmbedder(tmp_path)
    first = run(ws, emb, edgar)
    before = counts_in_qdrant(ws, emb)
    edgar.downloads.clear()
    emb.embed_calls = 0
    second = run(ws, emb, edgar)
    assert [r.action for r in second] == ["skipped"] * 3
    assert edgar.downloads == [] and emb.embed_calls == 0
    assert counts_in_qdrant(ws, emb) == before
    assert [r.counts for r in second] == [r.counts for r in first]


def test_new_filing_is_indexed_and_existing_ones_skipped(ws, tmp_path):
    edgar, emb = FakeEdgar(), FakeEmbedder(tmp_path)
    run(ws, emb, edgar, tickers=("ACME",), years=1)
    edgar.downloads.clear()
    res = run(ws, emb, edgar, tickers=("ACME",), years=2)
    assert [r.action for r in res] == ["skipped", "indexed"]
    assert edgar.downloads == ["0000000001-24-000001"]


def test_missing_vectors_are_re_embedded_without_download(ws, tmp_path):
    edgar, emb = FakeEdgar(), FakeEmbedder(tmp_path)
    run(ws, emb, edgar)
    before = counts_in_qdrant(ws, emb)
    for s in DENSE_SETS:  # e.g. the Qdrant volume was wiped, or an upsert crashed half-way
        ws.store.delete_accession(ws.collection(s, emb.slug), "0000000002-25-000001")
    edgar.downloads.clear()
    res = run(ws, emb, edgar)
    assert [r.action for r in res] == ["skipped", "skipped", "embedded"]
    assert edgar.downloads == []
    assert counts_in_qdrant(ws, emb) == before


def test_new_embedding_model_re_embeds_only(ws, tmp_path):
    edgar = FakeEdgar()
    a, b = FakeEmbedder(tmp_path, "fake/model-a"), FakeEmbedder(tmp_path, "fake/model-b")
    run(ws, a, edgar)
    edgar.downloads.clear()
    assert [r.action for r in run(ws, b, edgar)] == ["embedded"] * 3
    assert edgar.downloads == []
    assert counts_in_qdrant(ws, a) == counts_in_qdrant(ws, b)  # separate collections, both complete
    assert [r.action for r in run(ws, a, edgar)] == ["skipped"] * 3


def test_chunk_version_change_reindexes_and_leaves_no_stale_points(ws, tmp_path, monkeypatch):
    edgar, emb = FakeEdgar(), FakeEmbedder(tmp_path)
    run(ws, emb, edgar)
    monkeypatch.setattr(pipeline, "CHUNK_VERSION", "test/v2")
    monkeypatch.setattr(chunks_mod, "CHUNK_SIZE", 120)  # a different chunking -> more, smaller chunks
    edgar.downloads.clear()
    res = run(ws, emb, edgar)
    assert [r.action for r in res] == ["indexed"] * 3 and len(edgar.downloads) == 3
    assert counts_in_qdrant(ws, emb) == {s: sum(r.counts[s] for r in res) for s in DENSE_SETS}
    assert [r.action for r in run(ws, emb, edgar)] == ["skipped"] * 3


def test_retriever_over_an_ingested_workspace(ws, tmp_path):
    edgar, emb = FakeEdgar(), FakeEmbedder(tmp_path)
    run(ws, emb, edgar)
    R = Retriever(ws, emb, "structctx350")
    hits = R.retrieve("total revenue 9,876", k=3, rerank=False)
    assert hits[0]["meta"]["ticker"] == "WIDG" and "9,876" in hits[0]["text"]
    assert all(h["meta"]["ticker"] == "ACME" for h in R.retrieve("revenue", k=5, rerank=False, filters={"ticker": ["ACME"]}))
    pc = Retriever(ws, emb, "parent-child")
    parents = pc.retrieve("total revenue 9,876", k=2, rerank=False)
    assert len({p["id"] for p in parents}) == len(parents) and all(p["id"] in pc.parents for p in parents)


def test_retriever_refuses_an_incomplete_index(ws, tmp_path):
    edgar, emb = FakeEdgar(), FakeEmbedder(tmp_path)
    run(ws, emb, edgar)
    ws.store.delete_accession(ws.collection("structctx350", emb.slug), "0000000001-25-000001")
    with pytest.raises(SystemExit, match="run `ledgerlens ingest` again"):
        Retriever(ws, emb, "structctx350")
