"""Test doubles shared by the test modules: a fake EDGAR (two tickers, three filings) and a deterministic embedder."""
import hashlib

import numpy as np

from ledgerlens.embeddings import Embedder
from ledgerlens.ingest.edgar import Filing

PROSE = "The company designs and sells widgets and related services worldwide. " * 30


def html(name: str, revenue: str) -> str:
    return f"""<html><body><p>Item 1. Business</p><p>{name} {PROSE}</p>
<p>Item 7. Management's Discussion and Analysis</p><p>Revenues</p>
<table><tr><td>(Dollars in millions)</td><td>2025</td><td>2024</td></tr>
<tr><td>Total revenue</td><td>{revenue}</td><td>1,000</td></tr></table><p>{PROSE}</p></body></html>"""


class FakeEdgar:
    def __init__(self):
        self.downloads = []
        self.filings = {
            "ACME": [Filing("ACME", 1, "ACME CORP", "0000000001-25-000001", "2025-02-01", "2024-12-31", "acme.htm"),
                     Filing("ACME", 1, "ACME CORP", "0000000001-24-000001", "2024-02-01", "2023-12-31", "acme.htm")],
            "WIDG": [Filing("WIDG", 2, "WIDGETCO INC", "0000000002-25-000001", "2025-03-01", "2025-01-31", "w.htm")],
        }

    def latest_10ks(self, ticker, n):
        return self.filings[ticker][:n]

    def download(self, f):
        self.downloads.append(f.accession)
        return html(f.company, {"ACME": "4,471", "WIDG": "9,876"}[f.ticker])


class FakeEmbedder(Embedder):
    """Hash-seeded 16-d vectors, disk cache in tmp. Counts texts that reach the 'model'."""
    def __init__(self, tmp_path, model="fake/model-a"):
        super().__init__("hf", model, cache_dir=tmp_path / f"cache-{model.replace('/', '_')}")
        self.embed_calls = 0

    def embed(self, texts):
        self.embed_calls += 1
        return super().embed(texts)

    def _remote(self, texts):
        out = []
        for t in texts:
            rng = np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16))
            v = rng.normal(size=16)
            out.append((v / np.linalg.norm(v)).tolist())
        return out
