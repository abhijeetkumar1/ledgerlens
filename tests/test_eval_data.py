"""The multi-hop reference answers are hand-written: every figure they rely on must still be in the corpus text.
Needs the eval corpus (`ledgerlens eval retrieval` builds it); skipped where it isn't built."""
import re

import pytest

from ledgerlens.evaluation.agentic import multihop
from ledgerlens.evaluation.retrieval import eval_workspace


@pytest.fixture(scope="module")
def rows():
    ws = eval_workspace()
    if not ws.registry():
        pytest.skip("eval corpus not built")
    return ws.load_rows("structctx350")


@pytest.mark.parametrize("split", ["dev", "test3"])
def test_multihop_evidence_is_in_the_corpus(rows, split):
    items = multihop(split)
    assert len(items) == 6
    missing = [(x["id"], prefix) for x in items for prefix, pattern in x["check"].items()
               if not any(r["id"].startswith(prefix) and re.search(pattern, r["body"]) for r in rows)]
    assert missing == []
