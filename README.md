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
cp .env.example .env    # fill in OPENAI_API_KEY and SEC_USER_AGENT (or LLM_PROVIDER=stub: no LLM calls)
uv run pytest
uv run ledgerlens ingest AAPL MSFT NVDA TSLA AMZN --years 2
uv run ledgerlens ask "Compare the total revenue growth of Microsoft and Amazon in their latest fiscal year."
```

## Regression gates

On a pinned 10-filing corpus. The `openai` gates reproduce the rag-mastery measurements offline, from vectors,
planner outputs and judge verdicts copied out of its caches (`scripts/seed_eval_from_rag_mastery.py`).

| Command | What it checks |
|---|---|
| `ledgerlens eval retrieval [--embed hf\|openai]` | hit/recall/MRR/nDCG@6 on dev, exact |
| `ledgerlens eval probes [--embed hf\|openai]` | rank of each probe's first relevant chunk, exact |
| `ledgerlens eval answers --mode replay` | planner, passages and prompt vs rag-mastery's recorded test2 run, and its gpt-4.1 grades, exact (offline) |
| `ledgerlens eval answers --mode regrade` | the recorded answers graded by `JUDGE_MODEL`, exact once cached |
| `ledgerlens eval answers --mode live` | our answers (`CHAT_MODEL`) graded by `JUDGE_MODEL`, with tolerances |
