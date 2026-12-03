# LedgerLens

Ask questions about public companies' SEC 10-K filings and get answers with citations you can click through to the source passages, plus checks that every number in the answer appears in the cited text.

> Status: early. The components are being migrated from the experiments in
> [rag-mastery](https://github.com/abhijeetkumar1/rag-mastery), where each design choice was measured on held-out golden sets.

## Architecture (target)

```
ingest:  EDGAR ─► parse ─► structure (tables + headers) ─► contextual chunks ─► embed ─► Qdrant + BM25
                                                                              └─► company relations (latest 10-K, LLM)
ask:     request ─► rate limit ─► input guardrails ─► cache ─► plan ─► ACL ─► route ─┬─► hybrid retrieve ─► rerank ─► answer [n]
                                                                                       └─► agent (tools, budgets, relation graph)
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
| `ledgerlens eval routing` | the router's decision for every dev question vs rag-mastery's recorded Hybrid run, and the relation graph re-extracted on the eval corpus vs the recorded one (offline), exact |
| `ledgerlens eval agent --pipeline hybrid\|agent` | golden + multi-hop dev questions: `--mode regrade` grades rag-mastery's recorded Phase 6 answers (the baseline), `--mode live` ours, with tolerances |
| `ledgerlens eval guardrails` | PII precision/recall and corpus false positives, injection detection on planted attacks and corpus false positives, output checks on the recorded answers plus a +7% tamper test, access pre-filter and post-check, cache scope isolation (no API calls), exact |

## Pipeline or agent

Most questions go to the fixed pipeline (plan → hybrid retrieval → one cited generation). Questions that need several
companies, arithmetic or relations go to a ReAct agent (LangGraph) with four tools: `search_filings`, `search_tables`,
`company_relations` (a relation graph extracted at ingest, with the source passage on every edge) and `calculate`.
The router reads the plan the pipeline already made (≥ 3 sub-questions, or aggregate wording such as "rank",
"which of", "combined"), so routing costs no LLM call.

| dev (60 answerable + 8 unanswerable), judge gpt-5.4-mini | correct | multi-hop | faithfulness* | $/question |
|---|---|---|---|---|
| agent on every question | 0.88 | 6/6 | 0.85 | 0.0013 |
| hybrid (router) | **0.90** | **6/6** | **0.96** | **0.0006** |

**Held-out test (test3, 46 answerable + 5 unanswerable, pre-registered as hybrid vs pipeline, run once):** hybrid 0.870
vs pipeline 0.804, paired difference +0.065 (95% CI [+0.000, +0.152], P(diff ≤ 0) = 0.049), all of it on multi-hop
questions (5/6 vs 2/6; single-fact slices identical), at 1.45× the cost per question
(`eval/test3_hybrid_vs_pipeline.json`, `scripts/compare_runs.py`). The remaining multi-hop miss read the right rows
from the wrong fiscal-year column, which the numeric check can't see (the numbers are in the passages).

\* on the passages the answer cites. The agent is enforced in code, not in the prompt: step, tool-call, token and
dollar budgets (checked before each call, with room for a final answer), a tool allowlist, loop detection, one
self-correction round when the answer has numbers its passages don't contain, and a finalize step that answers from
the evidence so far when a limit is hit. Its tools are scoped to the user's tickers.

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
