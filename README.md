# LedgerLens

Ask questions about public companies' SEC 10-K filings and get answers with citations you can click through to the source passages, plus checks that every number in the answer appears in the cited text.

> Status: early. The components are being migrated from the experiments in
> [rag-mastery](https://github.com/abhijeetkumar1/rag-mastery), where each design choice was measured on held-out golden sets.

## Architecture (target)

```
ingest:  EDGAR ─► parse ─► structure (tables + headers) ─► contextual chunks ─► embed ─► Qdrant + BM25
ask:     request ─► rate limit ─► input guardrails ─► cache ─► plan ─► ACL ─► route ─┬─► hybrid retrieve ─► rerank ─► answer [n]
                                                                                       └─► agent (tools, budgets)
         ─► output guardrails (citations, numeric grounding) ─► stream (SSE) ─► OTel/Phoenix + Prometheus
```

| Package | What it does |
|---|---|
| `ingest` | download, parse and index filings per ticker |
| `retrieval` | BM25 + dense, RRF, rerank, parent-child |
| `query` | question planning and decomposition |
| `answer` | cited generation |
| `agent` | ReAct agent with budgets, and the router |
| `guardrails` | injection, PII, moderation, grounding checks |
| `platform` | cache, limits, access control, resilience, telemetry |
| `api` / `ui` | FastAPI + SSE, Streamlit |

## Quick start

```bash
uv sync
cp .env.example .env    # fill in keys
uv run pytest
uv run ledgerlens --help
```
