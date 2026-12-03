"""OpenAI chat: plain completions (the answer) and structured JSON (planner, judges), with a disk cache for JSON.

LLM_PROVIDER=stub makes no calls at all: `LLM.stub` is True and the callers use their rule-based fallbacks
(query.planner.rule_plan, answer.generate.extractive_answer). It exists for CI, load tests and running without a key.

chat_json is cached by sha256(json([model, messages, schema])), the same key as rag-mastery's cache, so its
recorded planner and judge outputs replay here (scripts/seed_eval_from_rag_mastery.py copies them). Plain chat is
not cached: the answer is the thing being evaluated, and the cache would hide a changed generator.
"""
import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path

from ledgerlens import config

# USD per 1M tokens (input, output): list prices, verify at openai.com/api/pricing. Free-daily-usage tokens still
# count here: cost_per_q is a regression signal (did the prompt grow?), not the bill.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5.4-mini": (0.75, 4.50),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    if model not in PRICES:
        return None
    p_in, p_out = PRICES[model]
    return (input_tokens * p_in + output_tokens * p_out) / 1e6


def takes_temperature(model: str) -> bool:
    """Reasoning models (gpt-5*, o-series) reject temperature; they run at their fixed default."""
    return not model.startswith(("gpt-5", "o1", "o3", "o4"))


class Cancelled(BaseException):
    """The client went away mid-request. A BaseException (like GeneratorExit): not a dependency failure, so no
    `except Exception` (circuit breakers, fallbacks) mistakes it for one and answers anyway."""


class LLMCacheMiss(LookupError):
    """offline=True and the structured call isn't in the cache."""


@dataclass
class Usage:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False

    @property
    def cost_usd(self) -> float | None:
        return 0.0 if self.cached else cost_usd(self.model, self.input_tokens, self.output_tokens)


_clients: dict = {}
_lock = threading.Lock()


class MissingAPIKey(RuntimeError):
    """No OPENAI_API_KEY: an ordinary failure, so a circuit breaker can fall back (CLI commands report it and exit)."""


def openai_client():
    """One shared client per process (it pools connections). Retries with backoff honouring retry-after."""
    with _lock:
        if "openai" not in _clients:
            if not config.OPENAI_API_KEY:
                raise MissingAPIKey("OPENAI_API_KEY is not set (.env), or use LLM_PROVIDER=stub")
            from openai import OpenAI
            _clients["openai"] = OpenAI(api_key=config.OPENAI_API_KEY, max_retries=config.OPENAI_MAX_RETRIES,
                                        timeout=config.OPENAI_TIMEOUT_S)
        return _clients["openai"]


class LLM:
    def __init__(self, model: str = config.CHAT_MODEL, provider: str = config.LLM_PROVIDER, offline: bool = False,
                 cache_dir: Path | None = None, seed_from: Path | None = None, reasoning_effort: str | None = None):
        """seed_from: another chat_json cache directory (rag-mastery's), read on a miss and copied into ours: running
        a replay once with it copies exactly the entries the replay needs (scripts/seed_eval_from_rag_mastery.py)."""
        if provider not in ("openai", "stub"):
            raise ValueError(f"LLM_PROVIDER must be openai or stub, got {provider!r}")
        self.model, self.provider, self.offline, self.seed_from = model, provider, offline, seed_from
        # reasoning models only (gpt-5*): None = the model's default effort
        self.reasoning_effort = reasoning_effort if not takes_temperature(model) else None
        self.cache_dir = (cache_dir or config.CACHE_DIR) / "chat_json"

    @property
    def stub(self) -> bool:
        return self.provider == "stub"

    def _client(self):
        return openai_client()

    def _complete(self, messages: list[dict], **kw):
        if self.stub:
            raise RuntimeError("LLM_PROVIDER=stub makes no LLM calls: use the rule-based fallback")
        if self.offline:
            raise LLMCacheMiss(f"offline: {self.model} call not cached")
        if takes_temperature(self.model):
            kw["temperature"] = 0.0
        elif self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort
        return self._client().chat.completions.create(model=self.model, messages=messages, **kw)

    def chat(self, messages: list[dict], max_tokens: int | None = None) -> tuple[str, Usage]:
        """max_tokens bounds the output (and so the cost a spend limit must reserve). Reasoning models count their
        hidden reasoning in max_completion_tokens, so they get no bound here rather than a truncated answer."""
        kw = {"max_tokens": max_tokens} if max_tokens and takes_temperature(self.model) else {}
        resp = self._complete(messages, **kw)
        return resp.choices[0].message.content, Usage(self.model, resp.usage.prompt_tokens, resp.usage.completion_tokens)

    def chat_stream(self, messages: list[dict], on_token, max_tokens: int | None = None) -> tuple[str, Usage]:
        """chat(), streamed: on_token(text) per delta. on_token may raise (Cancelled: the client left); the OpenAI
        stream is closed either way, so nobody pays for tokens no one reads."""
        kw = {"max_tokens": max_tokens} if max_tokens and takes_temperature(self.model) else {}
        stream = self._complete(messages, stream=True, stream_options={"include_usage": True}, **kw)
        parts, usage = [], None
        try:
            for chunk in stream:
                if chunk.usage:
                    usage = chunk.usage
                if chunk.choices and (delta := chunk.choices[0].delta.content):
                    parts.append(delta)
                    on_token(delta)
        finally:
            stream.close()
        u = Usage(self.model, usage.prompt_tokens, usage.completion_tokens) if usage else Usage(self.model)
        return "".join(parts), u

    def cache_key(self, messages: list[dict], schema: dict) -> str:
        """rag-mastery's key; the reasoning effort joins it only when set (it changes the output)."""
        key = [self.model, messages, schema] + ([self.reasoning_effort] if self.reasoning_effort else [])
        return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()

    def chat_json(self, messages: list[dict], schema: dict, name: str = "result") -> tuple[dict, Usage]:
        """The model MUST return JSON matching `schema` (strict json_schema). Cached on disk: reruns are free and
        deterministic, and replaying a recorded run needs no API."""
        path = self.cache_dir / f"{self.cache_key(messages, schema)}.json"
        if not path.exists() and self.seed_from and (src := self.seed_from / path.name).exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(src.read_bytes())
        if path.exists():
            return json.loads(path.read_text()), Usage(self.model, cached=True)
        resp = self._complete(messages, response_format={
            "type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": True}})
        out = json.loads(resp.choices[0].message.content)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out))
        tmp.replace(path)
        return out, Usage(self.model, resp.usage.prompt_tokens, resp.usage.completion_tokens)
