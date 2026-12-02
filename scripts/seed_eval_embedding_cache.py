"""Copy the text-embedding-3-small vectors the eval needs from rag-mastery's embedding cache into ours.

Run: uv run python scripts/seed_eval_embedding_cache.py ~/Personal/rag-mastery/.cache/embeddings

rag-mastery's Phase 5 numbers were measured with OpenAI's text-embedding-3-small. Serving the very same vectors
(same cache key format: sha256(model::text)) reproduces them exactly, with no API call and no key, and avoids any
drift from a newer model snapshot. Only the entries for the eval corpus' chunk texts and the golden/probe queries
are copied. `ledgerlens eval retrieval --embed openai` then runs offline: a missing vector is an error.
"""
import json
import shutil
import sys
from pathlib import Path

from ledgerlens import config
from ledgerlens.embeddings import Embedder, query_prefix
from ledgerlens.evaluation import probes
from ledgerlens.evaluation.retrieval import EMBED_MODELS, corpus_filings, golden
from ledgerlens.ingest.chunks import build_rows
from ledgerlens.ingest.contextual import company_name
from ledgerlens.ingest.edgar import Edgar
from ledgerlens.ingest.parse import structure_filing
from ledgerlens.workspace import DENSE_SETS


def main() -> None:
    src = Path(sys.argv[1]).expanduser()
    emb = Embedder("openai", EMBED_MODELS["openai"], offline=True)
    edgar = Edgar()
    texts = []
    for f in corpus_filings():
        rows = build_rows({**f.to_dict(), "company": company_name(f.ticker)}, structure_filing(edgar.download(f)))
        texts += [r["text"] for s in DENSE_SETS for r in rows[s]]
    prefix = query_prefix(emb.model)
    queries = [x["question"] for split in ("dev", "test", "test2", "test3") for x in golden(split)]
    queries += [p["query"] for p in probes.load()]
    texts += [prefix + q for q in queries]

    copied = present = missing = 0
    for t in dict.fromkeys(texts):
        dst = emb._cache_path(t)
        if dst.exists():
            present += 1
            continue
        s = src / dst.name
        if s.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s, dst)
            copied += 1
        else:
            missing += 1
    print(json.dumps({"model": emb.model, "unique_texts": len(dict.fromkeys(texts)), "copied": copied,
                      "already_present": present, "missing": missing, "cache": str(emb.cache_dir.relative_to(config.ROOT))}))


if __name__ == "__main__":
    main()
