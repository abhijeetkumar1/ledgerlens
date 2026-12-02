import math

import numpy as np
import pytest

from ledgerlens.retrieval.bm25 import BM25Index, tokenize

DOCS = [
    "Apple's total net sales were 416,161 million in the 10-K.",   # 0
    "Tesla delivered the Cybertruck in volume.",                   # 1
    "Net sales of services grew; net sales of products declined.", # 2
    "The company is highly dependent on key personnel.",           # 3
]


def test_tokenize_keeps_identifiers_whole_and_drops_stopwords():
    toks = tokenize("Apple’s 10-K shows 416,161 of the U.S. sales")
    assert toks == ["apple", "10-k", "shows", "416,161", "u.s", "sales"]


def test_idf_is_higher_for_rarer_terms_and_never_negative():
    ix = BM25Index(DOCS)
    assert ix.idf["cybertruck"] > ix.idf["sales"] > 0
    n, df = 4, 2
    assert ix.idf["sales"] == pytest.approx(math.log(1 + (n - df + 0.5) / (df + 0.5)))


def test_exact_identifier_ranks_its_document_first():
    ix = BM25Index(DOCS)
    assert ix.search("416,161", k=2) == [(0, pytest.approx(ix.scores("416,161")[0]))]
    assert ix.search("cybertruck deliveries")[0][0] == 1


def test_term_frequency_saturates_and_length_normalizes():
    ix = BM25Index(["sales", "sales sales sales sales", "sales " + "filler " * 40])
    s = ix.scores("sales")
    assert s[1] > s[0] > s[2]           # more mentions help, a long doc is penalized
    assert s[1] < 4 * s[0]              # ...but tf saturates (k1)


def test_docs_without_query_terms_are_not_returned():
    ix = BM25Index(DOCS)
    assert {i for i, _ in ix.search("net sales", k=10)} == {0, 2}


def test_mask_restricts_results():
    ix = BM25Index(DOCS)
    mask = np.array([False, True, True, True])
    assert [i for i, _ in ix.search("net sales", k=10, mask=mask)] == [2]
    assert ix.search("net sales", k=10, mask=np.zeros(4, dtype=bool)) == []
