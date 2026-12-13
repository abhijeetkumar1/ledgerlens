# LedgerLens

Ask questions about public companies' SEC 10-K filings and get answers with citations you can click through to the source passages, plus checks that every number in the answer appears in the cited text.

> Built from the experiments in [rag-mastery](https://github.com/abhijeetkumar1/rag-mastery), where each design
> choice was measured on held-out golden sets; every component here is held to those measurements by regression
> gates in CI. Validated end to end with gpt-4o-mini on a pre-registered held-out set (see Pipeline or agent).

![Ask: a multi-company question routed to the agent, answered with citations, grounding check and source cards linking to SEC EDGAR](docs/ask.png)

| Follow-up rewritten into a standalone question | Operations dashboard |
|---|---|
| ![A follow-up ("And Tesla's?") rewritten and answered by the pipeline](docs/followup.png) | ![Operations: latency p50/p95, cost per request, cache hits, grounding pass rate, refusals, route mix, latency per stage](docs/operations.png) |

## Results

| What | Result |
|---|---|
| Held-out answer correctness (test3, pre-registered, run once) | **0.870** with the router vs 0.804 for the fixed pipeline; multi-hop 5/6 vs 2/6 |
| Router vs agent on every question (dev) | 0.90 vs 0.88 correct, faithfulness 0.96 vs 0.85, at **$0.0006** vs $0.0013 per question |
| Follow-up rewriting (held-out conversations) | **19/20** passed, 0 standalone questions changed |
| Grounding | every `[n]` and every number in an answer checked against the cited passages; a +7% tampered figure is caught in 51/51 recorded answers (dev + test2) |
| Regression | retrieval, routing, guardrail and answer-grading gates replayed exactly in CI, offline, on every push |

Answers are written by gpt-4o-mini and graded by gpt-5.4-mini; details and confidence intervals under
[Pipeline or agent](#pipeline-or-agent) and [Follow-up questions](#follow-up-questions).

## Design decisions

Each choice was measured in [rag-mastery](https://github.com/abhijeetkumar1/rag-mastery) before it was kept or dropped.

| Decision | Why |
|---|---|
| Contextual chunk headers on structure-aware chunks | Chunks that don't say whose filing or which year get lost: end-to-end correctness 0.76 → 0.90 on test2. Table-aware chunking *without* headers made retrieval worse (−0.08 nDCG@6) |
| Exact cache only, no semantic cache | Paraphrases (median cosine 0.968) and questions with different answers (0.950) overlap: at a 0.95 threshold, a third of the hits were wrong answers, even with an entity guard ("total" vs "automotive" gross margin scored 0.975) |
| Router instead of an agent everywhere | The agent only helps on multi-company and arithmetic questions; routing from the plan already made costs no LLM call and halves the cost per question |
| No CRAG | It only worked with a strong grader: gpt-4o-mini approved the same wrong line items it would have written; gpt-4.1 caught them at 36× the cost |
| No HyDE or multi-query | Multi-query only raised deep recall (hit@50 11 → 12/12; hit@5 unchanged); HyDE helped dense-only search (8 → 9/12) but not after reranking |
| Qdrant instead of Chroma | Payload-indexed filters for per-user ticker access and a real server; swapping it in through an adapter gave the same top-6 on 40/40 questions |

## Architecture

```
ingest:  EDGAR ─► parse ─► structure (tables + headers) ─► contextual chunks ─► embed ─► Qdrant + BM25
                                                                              └─► company relations (latest 10-K, LLM)
ask:     request ─► rate limit ─► input guardrails ─► follow-up rewrite ─► cache ─► plan ─► ACL ─► route ─┬─► hybrid retrieve ─► rerank ─► answer [n]
                                                                                       └─► agent (tools, budgets, relation graph)
         ─► output guardrails (citations, numeric grounding) ─► stream (SSE) ─► OTel/Phoenix + Prometheus
```

| Package | What it does |
|---|---|
| `ingest` | download, parse and index filings per ticker |
| `retrieval` | BM25 + dense, RRF, rerank, parent-child |
| `query` | follow-up rewriting, question planning and decomposition |
| `answer` | cited generation |
| `agent` | ReAct agent with budgets, and the router |
| `guardrails` | injection, PII, moderation, grounding checks |
| `platform` | cache, limits, access control, resilience, telemetry |
| `api` / `ui` | FastAPI + SSE; Streamlit chat and operations dashboard |

## Quick start

```bash
uv sync
cp .env.example .env    # fill in OPENAI_API_KEY and SEC_USER_AGENT (or LLM_PROVIDER=stub: no LLM calls)
uv run pytest
uv run ledgerlens ingest AAPL MSFT NVDA TSLA AMZN --years 2
uv run ledgerlens ask "Compare the total revenue growth of Microsoft and Amazon in their latest fiscal year."
uv run ledgerlens serve    # the API on :8000 (demo keys in users.example.json)
uv run ledgerlens ui       # the UI on :8501 (talks to the API at API_URL)
```

## UI

A Streamlit client of the API, with two pages:

- **Ask**: a chat. Follow-ups work ("And Microsoft's?", "What about 2023?"): the API rewrites them into a standalone
  question and the chat shows it ("Answering: …") above the answer (see Follow-up questions). The route, the agent's tool calls and the answer stream in as they happen; every `[n]` links to
  its source card (filing on SEC EDGAR, the passage on demand); badges show whether every number and citation was
  matched to the sources, computed figures, fallbacks and cache hits; thumbs up/down go to `/feedback`. The sidebar
  switches between the demo users (ticker access, rate limit, budget) and answer modes.
- **Operations**: from the traces, feedback and online-eval scores (`platform/dashboard.py`): latency and time to
  first token p50/p95, latency and spend per stage, outcomes, grounding-check pass rate, fallbacks, cache hits, route
  mix, drift of the best rerank score (PSI, recent window vs before), thumbs-down answers, low faithfulness scores.

## Docker

```bash
cp .env.example .env        # OPENAI_API_KEY, SEC_USER_AGENT (or LLM_PROVIDER=stub)
mkdir -p .cache data/raw secrets .streamlit   # first run on Linux: else Docker creates these mounts owned by root
docker compose up -d        # qdrant, phoenix, api, ui
docker compose run --rm api ledgerlens ingest AAPL MSFT NVDA TSLA AMZN GOOGL --years 2   # first run: fill Qdrant
docker compose restart api  # the API loads the index once, at startup
```

Until something is ingested the API container reports unhealthy and `/ready` says why; the UI starts anyway and shows
"API not ready". The container runs as uid 1000: on Linux, the mounted `./.cache` and `./data/raw` must be writable by it.

UI http://localhost:8501 · API http://localhost:8000 · Phoenix traces http://localhost:6006. One image (CPU-only
PyTorch) runs the API, the UI and the CLI. The vectors live in the Qdrant server; `./data` (filings, traces, feedback)
and `./.cache` (vectors and LLM outputs by content hash) are mounted, so re-ingesting reuses everything already
embedded or extracted. Keys stay in `.env`, never in the image. Rate limits, spend limits and the answer cache are
per process: fine for one API process; several replicas would move them to Redis.

### Deploying (one public host)

`docker-compose.prod.yml` puts Caddy in front (HTTPS from Let's Encrypt) and publishes nothing else: the UI at
`https://$DOMAIN`, the API under `https://$DOMAIN/api` (`/metrics` stays internal), Qdrant only on the compose network
with an API key, Phoenix on the host's localhost (`ssh -L 6006:127.0.0.1:6006 <host>`). Point the domain's DNS at
the host and open ports 80 and 443.

```bash
# .env: as above, plus
DOMAIN=ledgerlens.example.com
QDRANT_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
UI_API_KEY=...              # one of the keys in secrets/users.json: shared by every UI visitor, so give it tight limits

# secrets/users.json (git-ignored), mounted as a compose secret; keys of 24+ characters, e.g. secrets.token_urlsafe(32)
[{"api_key": "<ui key>", "id": "public-ui", "tickers": null, "rpm": 20, "daily_usd": 0.50},
 {"api_key": "<your key>", "id": "owner", "tickers": null, "rpm": 60, "daily_usd": 2.0}]

docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d
docker compose -f docker-compose.yml -f docker-compose.prod.yml run --rm api ledgerlens ingest AAPL MSFT --years 2
```

With `LEDGERLENS_ENV=production` (set by the override) the API and the UI refuse to start on demo settings: no or
example `USERS_FILE`, `demo-key-*` or short keys, a Qdrant server without a key, `GUARDRAIL_ON_FAIL` other than
`withhold`, a missing or demo `UI_API_KEY`; the UI never offers the demo keys. The override also sets
`GUARDRAIL_MODE=buffer`: an answer reaches the user only after the output checks, so the first token comes at the end
of generation. Still single-host: limits, cache and traces are per process and on local disk (see above), there are
no backups of the `qdrant` and `data` volumes, and nothing schedules `ledgerlens eval online` or alerts on it.

### Accounts (sign in with Google)

With `UI_AUTH=google`, visitors sign in with their Google account before they can ask anything. Each person gets an
account on first sign-in, with their own rate and spend limits, instead of everyone sharing the UI's key.

```
visitor ─► UI: Sign in with Google (Streamlit OIDC) ─► verified email
UI ─► API with UI_API_KEY ("role": "provisioner") + X-User-Email ─► the account (created on first sight) ─► its limits
```

- Accounts live in SQLite (`data/accounts.db`, on the API's volume). Traces and limits use a hash of the email
  (`acct-…`), never the address. New accounts get `ACCOUNT_RPM` and `ACCOUNT_DAILY_USD`.
- `DAILY_USD_TOTAL` caps all users together per day, so many sign-ups can't add up to a large bill. In production
  the API refuses to start with a provisioner key and no total cap.
- Only a provisioner key may send `X-User-Email`. It can act as anyone, so it stays a server-side secret of the UI.
- The Operations page shows every user's questions: with sign-in on, only `ADMIN_EMAILS` see it.
- The Account page shows the person's limits and today's usage (`GET /me`).
- Manage accounts: `ledgerlens accounts list`, `ledgerlens accounts set EMAIL --daily-usd 1 --rpm 20`,
  `ledgerlens accounts set EMAIL --status disabled` (in Docker: `docker compose ... run --rm api ledgerlens accounts list`).

Setup:
1. Google Cloud Console → APIs & Services → OAuth consent screen (External, publish it), then Credentials → Create
   OAuth client ID → Web application, with the redirect URI `https://$DOMAIN/oauth2callback` (and
   `http://localhost:8501/oauth2callback` to try it locally).
2. Copy `deploy/streamlit-secrets.example.toml` to `secrets/.streamlit/secrets.toml` (production) or
   `.streamlit/secrets.toml` (local) and fill in the client id, secret and a cookie secret.
3. In `secrets/users.json`, give the UI's key the provisioner role: `{"api_key": "<ui key>", "id": "ui",
   "role": "provisioner", "rpm": 600, "daily_usd": 0}` (its own limits only apply to requests without an email).
4. In `.env`: `UI_AUTH=google`, `DAILY_USD_TOTAL=2.0` (say), `ADMIN_EMAILS=you@gmail.com`, and optionally
   `ACCOUNT_RPM` / `ACCOUNT_DAILY_USD`.

Spend and rate limits are in memory per API process: a restart resets today's spend (see Docker above).

## CI

`.github/workflows/ci.yml`, on every push and pull request:

| Job | What |
|---|---|
| test | ruff, pytest (fakes: no data, no network); the follow-up rewrite gates, replayed from `eval/followup_cache` |
| gates | every offline regression gate above, exact, on Linux CPU: retrieval and probes (hf, openai), guardrails, routing and relations, answer replay and regrade (dev, test2), hybrid and agent regrade |
| docker | the image builds, imports, has no CUDA; the compose file is valid |

The gates need data git doesn't hold (cached vectors, LLM outputs and reranker scores, the 10 eval filings): a
release asset (`scripts/eval_bundle.py`), so CI calls neither OpenAI nor EDGAR and replays the reranker scores
recorded with the baselines (`RERANK_CACHE=strict`: a missing score fails the gate instead of being recomputed on
other hardware). They run on an arm64 runner: the baselines reproduce exactly on Linux arm64, while on x86 the dense
scores differ in the last bits and flip a near-tie in the RRF-only configurations.

## API

| Endpoint | |
|---|---|
| `POST /ask` | `{"question", "mode": "auto\|pipeline\|agent", "history"?: [{"question", "answer"}]}` → the answer, `standalone_question` (a follow-up as rewritten), numbered sources, checks, route, cost, trace id. Refusals carry their status (403 access, 422 input, 429 rate or spend limit) |
| `POST /ask/stream` | Server-Sent Events: `meta` → `rewrite`? → `route` → `step`* (agent progress) → `sources` → `token`* → `checks` → `done` \| `error` |
| `POST /feedback` | thumbs up/down and a comment on a `trace_id` |
| `GET /health`, `/ready` | liveness; readiness (503 while the index and models load, then breaker states) |
| `GET /metrics` | Prometheus |

Auth is an `X-API-Key` mapped to a user (ticker allowlist, requests/minute, $/day; `USERS_FILE`). Answers stream as
they are generated, then the grounding checks' verdict follows (`GUARDRAIL_MODE=post`); `buffer` holds the answer
until it is checked, and `GUARDRAIL_ON_FAIL=withhold` replaces one that fails. A client that disconnects cancels its
request: the OpenAI stream is closed, so nobody pays for tokens no one reads.

```bash
curl -N localhost:8000/ask/stream -H 'X-API-Key: demo-key-all' -H 'Content-Type: application/json' \
     -d '{"question": "What was Microsoft total revenue in fiscal 2026?"}'
```

Load test (`scripts/load_test.py`: the real server, stub LLM streaming at gpt-4o-mini's pace, golden dev questions;
`eval/load_test.json`):

| concurrency | req/s | p50 | p95 | time to first token p50 / p95 |
|---|---|---|---|---|
| 1 | 0.62 | 1.56 s | 2.18 s | 0.39 s / 0.48 s |
| 4 | 2.11 | 1.78 s | 2.42 s | 0.42 s / 0.73 s |
| 16 | 2.66 | 5.16 s | 7.30 s | 3.81 s / 6.22 s |
| 4, buffer mode | 2.08 | 1.78 s | 2.61 s | 1.78 s / 2.61 s |

Throughput levels off near 2.7 req/s: the cross-encoder runs one batch at a time (a lock: concurrent inference on
the Apple GPU crashed rag-mastery's server), so above ~4 concurrent requests the extra ones queue. Asking the same
questions again is served from the exact cache (17 of 20; the other 3 weren't clean answers, so weren't cached);
asking duplicates at the same moment gets no hits (a cache stampede). The real planner call (~0.5-4 s) and a real
model's first token (~0.3-0.7 s) come on top; moderation runs in parallel with planning and retrieval and in a real
request its wait was 0 ms.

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
| `ledgerlens eval online [--dry-run]` | not a gate: judges the faithfulness of the sampled production answers (`ONLINE_EVAL_RATE`), reference-free, as a batch |
| `ledgerlens eval followup [--split dev\|test]` | follow-up → standalone rewrites on hand-written conversations, checked in code (companies, years, metric kept, standalone questions untouched), replayed from the recorded rewrites, exact |
| `ledgerlens eval guardrails` | PII precision/recall and corpus false positives, injection detection on planted attacks and corpus false positives, output checks on the recorded answers plus a +7% tamper test, access pre-filter and post-check, cache scope isolation (no API calls), exact |

## Follow-up questions

Conversation memory is one step, before the cache: the client sends the last turns with the question (`history`; the
API stores no conversations), and a follow-up is rewritten into a standalone question (`query/followup.py`, one
structured gpt-4o-mini call). Everything after it (cache, planner, router, pipeline, agent, traces) sees only the
standalone question, as if the user had typed it. The answer is still written from passages retrieved for this
question alone, never from an earlier answer, so grounding works as before and the cache key stays self-contained.

- **When**: only with a conversation, and only when the question names no company or refers back ("it", "that",
  "and ...", "what about", "compared"). "What was Tesla's revenue in 2024?" costs nothing extra.
- **Checked in code**: a rewrite may not add a company or a year that neither the question nor the conversation
  states, nor drop a company the question names. One that does is replaced by a rule rewrite (the question plus the
  previous question as context). The same rule is the fallback when the LLM is down (`rewrite` circuit breaker) and
  with `LLM_PROVIDER=stub`.
- **Shown**: the chat shows "Answering: …" with the standalone question; the trace keeps both questions.

| `ledgerlens eval followup` (gpt-4o-mini) | passed | standalone questions changed | rejected by the checks |
|---|---|---|---|
| dev, 30 conversations (the prompt was tuned on these) | 30/30 | 0 | 1 (fell back to the rule) |
| **test, 20 held out** (written before tuning, run once) | **19/20** | 0 | 1 (fell back to the rule) |

The held-out miss: "How much did they grow compared to 2023?" after Amazon's 2024 net sales kept 2023 but dropped
2024. Cases cover switching company, year and metric, comparisons, pronouns, already-standalone questions and topic
changes (which must not inherit the previous company).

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

Every `ledgerlens ask` and every API request goes through `ledgerlens.service.Service`:

| Layer | Behaviour |
|---|---|
| Input | length limit, PII redaction (traces, cache and, with `PII_TO_LLM=redact`, the LLM never see it), OpenAI moderation (free; fails open) |
| Cache | exact match on the normalized question, keyed by access scope and a version (index, models, prompt); only clean answers are stored. No semantic cache: similar financial questions often have different answers |
| Access | per-user ticker allowlist, applied as a retrieval pre-filter and checked again after retrieval |
| Retrieved text | injection scan (quarantine), relevance floor (refuse before the LLM when nothing relevant is found) |
| Limits | per-user rate limit (token bucket) and daily spend limit (reserved from a pre-call estimate, settled with the actual cost) |
| Resilience | circuit breakers: follow-up rewrite → rule rewrite, planner → rule-based plan, query embedding → BM25 only, generation → extractive answer |
| Output | every `[n]` must exist, every number must appear in a cited passage or be derivable from it (warn, not block) |
| Feedback, online eval | thumbs up/down per trace; a sample of answers queued (PII-redacted) for the faithfulness judge, run as a batch |
| Retention | request logs (traces, the spans file, feedback, the online-eval queue) deleted after `TRACE_RETENTION_DAYS` (30): by the API at startup and daily, or `ledgerlens prune [--dry-run]`. Accounts and Phoenix's own copy are not covered |
| Telemetry | JSONL traces (`data/traces`), OpenTelemetry spans to Phoenix when one listens at `PHOENIX_COLLECTOR_ENDPOINT` (e.g. `docker run -p 6006:6006 arizephoenix/phoenix`) plus `data/otel/spans.jsonl`, Prometheus metrics |
