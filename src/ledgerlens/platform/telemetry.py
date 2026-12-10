"""OpenTelemetry export of finished traces (to Phoenix, or any OTLP backend) and Prometheus metrics.

TRACES: each finished platform.trace record becomes an OTel span tree with the original timings, so pipeline code
never touches the OTel API.
  root span   "rag.request": question (PII-redacted), user, route, cache, outcome, cost
  children    one per stage (plan, retrieve, injection_scan, relevance_floor, generate, output_checks, ...)
Attribute names follow two conventions so backends can render them:
  OTel GenAI semantic conventions   gen_ai.request.model, gen_ai.usage.input_tokens / output_tokens
  OpenInference (Phoenix)           openinference.span.kind = CHAIN | RETRIEVER | LLM | GUARDRAIL, plus the keys
                                    Phoenix's table columns read: input.value / output.value (root), llm.model_name and
                                    llm.token_count.* (LLM spans). Status is OK, or ERROR on an "error" attr/outcome.
Exporters: OTLP/HTTP to PHOENIX_COLLECTOR_ENDPOINT when it is listening at startup, and a JSONL file
(data/otel/spans.jsonl) so the export can be inspected without any backend.

METRICS: Prometheus counters and histograms (served at /metrics by the API). Traces answer "what happened in THIS
request", metrics "how is the system doing". Labels must have LOW cardinality (route, stage, outcome): never a user
id or a question, each distinct label set is a separate time series.
"""
import json
import socket
import threading
from datetime import datetime
from urllib.parse import urlparse

from prometheus_client import CollectorRegistry, Counter, Histogram

from ledgerlens import config
from ledgerlens.guardrails.pii import redact

SERVICE = "ledgerlens"
_tracer = None
_provider = None
_exporters: list[str] = []
_lock = threading.Lock()

SPAN_KIND = {"plan": "CHAIN", "retrieve": "RETRIEVER", "rerank": "RERANKER", "generate": "LLM",
             "input_checks": "GUARDRAIL", "injection_scan": "GUARDRAIL", "relevance_floor": "GUARDRAIL",
             "access_check": "GUARDRAIL", "access_violation": "GUARDRAIL", "output_checks": "GUARDRAIL",
             "spend_check": "GUARDRAIL", "moderation": "GUARDRAIL", "cache_lookup": "CHAIN", "route": "CHAIN", "agent": "AGENT",
             "agent_step": "LLM", "finalize": "LLM", "output_check": "GUARDRAIL", "tool_refused": "GUARDRAIL"}
# spans whose cost_usd is the total of their child spans (the agent run = its agent_step + finalize calls): not
# summed again
TOTAL_SPANS = {"agent"}
RENAME = {"input_tokens": "gen_ai.usage.input_tokens", "output_tokens": "gen_ai.usage.output_tokens",
          "model": "gen_ai.request.model"}


def reachable(url: str, timeout_s: float = 0.3) -> bool:
    u = urlparse(url)
    try:
        with socket.create_connection((u.hostname, u.port or 80), timeout=timeout_s):
            return True
    except OSError:
        return False


class _FileExporter:
    """Minimal SpanExporter: one JSON object per span, the same data an OTLP backend receives."""

    def __init__(self, path):
        self.path = path

    def export(self, spans):
        from opentelemetry.sdk.trace.export import SpanExportResult

        from ledgerlens.platform.retention import LOCK
        with LOCK:  # retention rewrites this file
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.writelines(json.dumps(json.loads(s.to_json())) + "\n" for s in spans)
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis: int = 30000):
        return True


def setup_otel(otlp: bool = True, file: bool = True) -> list[str]:
    """A private TracerProvider (not the global one). Idempotent. Returns the active exporters' names."""
    global _tracer, _provider
    with _lock:
        if _tracer is not None:
            return list(_exporters)
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        _provider = TracerProvider(resource=Resource.create({"service.name": SERVICE,
                                                             "openinference.project.name": SERVICE}))
        if otlp and reachable(config.PHOENIX_ENDPOINT):
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            _provider.add_span_processor(BatchSpanProcessor(
                OTLPSpanExporter(endpoint=f"{config.PHOENIX_ENDPOINT}/v1/traces")))
            _exporters.append(f"otlp:{config.PHOENIX_ENDPOINT}")
        if file:
            path = config.DATA_DIR / "otel" / "spans.jsonl"
            _provider.add_span_processor(BatchSpanProcessor(_FileExporter(path)))
            _exporters.append(f"file:{path}")
        _tracer = _provider.get_tracer("ledgerlens")
        return list(_exporters)


def _attrs(d: dict) -> dict:
    """OTel attribute values must be str/bool/int/float: everything else becomes JSON. Strings are redacted again:
    the exporter is the last place PII can be stopped before it leaves the process."""
    out = {}
    for k, v in d.items():
        if v is None:
            continue
        if not isinstance(v, (str, bool, int, float)):
            v = json.dumps(v, default=str)
        if isinstance(v, str):
            v = redact(v)[0][:4000]
        out[RENAME.get(k, k)] = v
    return out


# OpenInference names Phoenix reads for its Input / Output / Model / Tokens columns (copies; the originals stay)
OPENINFERENCE = {"question": "input.value", "answer": "output.value", "gen_ai.request.model": "llm.model_name",
                 "gen_ai.usage.input_tokens": "llm.token_count.prompt",
                 "gen_ai.usage.output_tokens": "llm.token_count.completion"}


def _oi(a: dict) -> dict:
    out = {**a, **{oi: a[k] for k, oi in OPENINFERENCE.items() if k in a}}
    if isinstance(a.get("gen_ai.usage.input_tokens"), int) and isinstance(a.get("gen_ai.usage.output_tokens"), int):
        out["llm.token_count.total"] = a["gen_ai.usage.input_tokens"] + a["gen_ai.usage.output_tokens"]
    return out


def _status(span, attrs: dict) -> None:
    from opentelemetry.trace import Status, StatusCode
    if "error" in attrs or attrs.get("outcome") == "error":
        span.set_status(Status(StatusCode.ERROR, str(attrs.get("error", "error"))[:200]))
    else:
        span.set_status(Status(StatusCode.OK))


def export_trace(record: dict) -> None:
    """One finished trace record -> an OTel span tree. No-op until setup_otel()."""
    if _tracer is None:
        return
    from opentelemetry import trace
    t0 = int(datetime.fromisoformat(record["started_at"]).timestamp() * 1e9)
    root = _tracer.start_span("rag.request", start_time=t0, attributes={
        "openinference.span.kind": "CHAIN", "rag.trace_id": record["trace_id"], "rag.name": record["name"],
        **_oi(_attrs(record["attrs"]))})
    _status(root, record["attrs"])
    # spans are recorded flat, appended when they END: a parent comes after its children and its interval contains
    # theirs. Timings are rounded to 0.1 ms, so a child must also START strictly after its parent.
    rec = record["spans"]
    iv = [(s["start_ms"], s["start_ms"] + s.get("duration_ms", 0)) for s in rec]
    parent_of = {}
    for i in range(len(rec)):
        cands = [j for j in range(i + 1, len(rec)) if iv[j][0] < iv[i][0] and iv[i][1] <= iv[j][1]]
        parent_of[i] = min(cands, key=lambda j: iv[j][1] - iv[j][0]) if cands else None
    otel = {}
    for i in sorted(range(len(rec)), key=lambda i: (iv[i][0], -(iv[i][1] - iv[i][0]))):  # parents first
        s = rec[i]
        parent = otel.get(parent_of[i], root) if parent_of[i] is not None else root
        child = _tracer.start_span(s["name"], context=trace.set_span_in_context(parent),
                                   start_time=t0 + int(s["start_ms"] * 1e6),
                                   attributes={"openinference.span.kind": "TOOL" if s["name"].startswith("tool:")
                                               else SPAN_KIND.get(s["name"], "CHAIN"),
                                               **_oi(_attrs(s["attrs"]))})
        _status(child, s["attrs"])
        otel[i] = child
    for i, child in otel.items():
        child.end(end_time=t0 + int(iv[i][1] * 1e6))
    root.end(end_time=t0 + int(record["duration_ms"] * 1e6))


def flush() -> None:
    if _provider is not None:
        _provider.force_flush()


# ---------------------------------------------------------------- Prometheus metrics
REGISTRY = CollectorRegistry()
REQUESTS = Counter("rag_requests_total", "Requests by outcome", ["route", "outcome"], registry=REGISTRY)
LATENCY = Histogram("rag_request_seconds", "End-to-end latency", ["route", "cached"], registry=REGISTRY,
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32))
STAGE = Histogram("rag_stage_seconds", "Latency per pipeline stage", ["stage"], registry=REGISTRY,
                  buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8))
COST = Counter("rag_cost_usd_total", "LLM spend in USD (list prices)", ["stage"], registry=REGISTRY)
TOKENS = Counter("rag_tokens_total", "LLM tokens", ["direction"], registry=REGISTRY)
CACHE = Counter("rag_cache_total", "Response cache lookups", ["result"], registry=REGISTRY)
GUARDRAIL = Counter("rag_guardrail_total", "Guardrail outcomes", ["check", "result"], registry=REGISTRY)
FEEDBACK = Counter("rag_feedback_total", "User feedback on answers", ["rating"], registry=REGISTRY)
DEGRADED = Counter("rag_degraded_total", "Requests served with a fallback", ["dependency"], registry=REGISTRY)


def record_metrics(record: dict) -> None:
    a = record["attrs"]
    route = a.get("route") or "pipeline"
    REQUESTS.labels(route, a.get("outcome", "answered")).inc()
    LATENCY.labels(route, str(a.get("cache") == "hit")).observe(record["duration_ms"] / 1000)
    CACHE.labels(a.get("cache") or "miss").inc()
    for s in record["spans"]:
        STAGE.labels(s["name"]).observe(s.get("duration_ms", 0) / 1000)
        if s["attrs"].get("cost_usd") and s["name"] not in TOTAL_SPANS:
            COST.labels(s["name"]).inc(s["attrs"]["cost_usd"])
        for k, d in (("input_tokens", "input"), ("output_tokens", "output")):
            if s["attrs"].get(k):
                TOKENS.labels(d).inc(s["attrs"][k])
    for dep in a.get("degraded") or []:
        DEGRADED.labels(dep).inc()
    for check, result in (a.get("guardrails") or {}).items():
        GUARDRAIL.labels(check, result).inc()
