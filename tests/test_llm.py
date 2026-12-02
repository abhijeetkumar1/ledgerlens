"""LLM wrapper: structured-output cache, offline replay, seeding from another cache, model quirks. No network."""
import json
from types import SimpleNamespace

import pytest

from ledgerlens import llm as llm_mod
from ledgerlens.llm import LLM, LLMCacheMiss, cost_usd, takes_temperature

SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": False}
MSGS = [{"role": "user", "content": "hi"}]


class FakeClient:
    def __init__(self, content='{"x": 1}'):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.content = content

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2))


@pytest.fixture
def client(monkeypatch):
    c = FakeClient()
    monkeypatch.setitem(llm_mod._clients, "openai", c)
    return c


def test_chat_json_calls_once_then_serves_the_cache(tmp_path, client):
    m = LLM("gpt-4o-mini", "openai", cache_dir=tmp_path)
    out1, u1 = m.chat_json(MSGS, SCHEMA)
    out2, u2 = m.chat_json(MSGS, SCHEMA)
    assert out1 == out2 == {"x": 1} and len(client.calls) == 1
    assert (u1.cached, u1.input_tokens, u2.cached, u2.cost_usd) == (False, 10, True, 0.0)
    assert client.calls[0]["response_format"]["json_schema"]["strict"] is True


def test_cache_key_is_per_model(tmp_path, client):
    LLM("gpt-4o-mini", "openai", cache_dir=tmp_path).chat_json(MSGS, SCHEMA)
    LLM("gpt-4.1-mini", "openai", cache_dir=tmp_path).chat_json(MSGS, SCHEMA)
    assert len(client.calls) == 2


def test_offline_miss_is_an_error_not_an_api_call(tmp_path, client):
    with pytest.raises(LLMCacheMiss):
        LLM("gpt-4o-mini", "openai", offline=True, cache_dir=tmp_path).chat_json(MSGS, SCHEMA)
    assert client.calls == []


def test_seed_from_copies_the_entry_it_reads(tmp_path, client):
    seed = tmp_path / "other"
    src = LLM("gpt-4o-mini", "openai", cache_dir=tmp_path / "unused")
    seed.mkdir()
    (seed / f"{src.cache_key(MSGS, SCHEMA)}.json").write_text(json.dumps({"x": 7}))
    m = LLM("gpt-4o-mini", "openai", offline=True, cache_dir=tmp_path / "ours", seed_from=seed)
    assert m.chat_json(MSGS, SCHEMA)[0] == {"x": 7}
    assert (tmp_path / "ours" / "chat_json" / f"{m.cache_key(MSGS, SCHEMA)}.json").exists() and client.calls == []


def test_reasoning_models_get_no_temperature(tmp_path, client):
    LLM("gpt-4o-mini", "openai", cache_dir=tmp_path).chat(MSGS)
    LLM("gpt-5-mini", "openai", cache_dir=tmp_path).chat(MSGS)
    assert client.calls[0]["temperature"] == 0.0 and "temperature" not in client.calls[1]
    assert takes_temperature("gpt-4.1-mini") and not takes_temperature("o4-mini")


def test_stub_makes_no_calls(tmp_path, client):
    m = LLM("gpt-4o-mini", "stub", cache_dir=tmp_path)
    assert m.stub
    with pytest.raises(RuntimeError, match="stub"):
        m.chat(MSGS)
    assert client.calls == []


def test_cost():
    assert cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert cost_usd("some-local-model", 10, 10) is None


def test_reasoning_effort_is_sent_and_keyed_only_for_reasoning_models(tmp_path, client):
    LLM("gpt-5.4-mini", "openai", cache_dir=tmp_path, reasoning_effort="low").chat(MSGS)
    assert client.calls[-1]["reasoning_effort"] == "low"
    plain = LLM("gpt-4o-mini", "openai", cache_dir=tmp_path, reasoning_effort="low")
    plain.chat(MSGS)
    assert "reasoning_effort" not in client.calls[-1]
    # rag-mastery's cache key is unchanged when no effort is set
    assert plain.cache_key(MSGS, SCHEMA) == LLM("gpt-4o-mini", "openai").cache_key(MSGS, SCHEMA)
    low = LLM("gpt-5-mini", "openai", reasoning_effort="low").cache_key(MSGS, SCHEMA)
    assert low != LLM("gpt-5-mini", "openai").cache_key(MSGS, SCHEMA)
