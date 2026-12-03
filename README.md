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
| `ledgerlens eval guardrails` | PII precision/recall and corpus false positives, injection detection on planted attacks and corpus false positives, output checks on the recorded answers plus a +7% tamper test, access pre-filter and post-check, cache scope isolation (no API calls), exact |

## Guardrails and platform

Every `ledgerlens ask` goes through `ledgerlens.service.Service`, the path the API will use:

| Layer | Behaviour |
|---|---|
| Input | length limit, PII redaction (traces, cache and, with `PII_TO_LLM=redact`, the LLM never see it), OpenAI moderation (free; fails open) |
| Cache | exact match on the normalized question, keyed by access scope and a version (index, models, prompt); only clean answers are stored. No semantic cache: similar financial questions often have different answers |
| Access | per-user ticker allowlist, applied as a retrieval pre-filter and checked again after retrieval |
| Retrieved text | injection scan (quarantine), relevance floor (refuse before the LLM when nothing relevant is found) |
| Limits | per-user rate limit (token bucket) and daily spend limit (reserved from a pre-call estimate, settled with the actual cost) |
| Resilience | circuit breakers: planner → rule-based plan, query embedding → BM25 only, generation → extractive answer |
| Output | every `[n]` must exist, every number must appear in a cited passage or be derivable from it (warn, not block) |
| Telemetry | JSONL traces (`data/traces`), OpenTelemetry spans to Phoenix when one listens at `PHOENIX_COLLECTOR_ENDPOINT` (e.g. `docker run -p 6006:6006 arizephoenix/phoenix`) plus `data/otel/spans.jsonl`, Prometheus metrics |
