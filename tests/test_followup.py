"""Follow-up rewriting (query.followup): when it runs, what code refuses from the LLM, the rule fallback. No network."""
import json
from types import SimpleNamespace

import pytest

from ledgerlens import llm as llm_mod
from ledgerlens.llm import LLM
from ledgerlens.query.companies import Catalog, Company
from ledgerlens.query.followup import MAX_ANSWER_CHARS, MAX_TURNS, Rewriter, problems, skip_reason, turns

CATALOG = Catalog([Company("AAPL", "Apple", (2024, 2025), ("apple", "aapl", "iphone")),
                   Company("MSFT", "Microsoft", (2024, 2025), ("microsoft", "msft", "azure"))])
HISTORY = [{"question": "What was Apple's revenue in fiscal 2024?", "answer": "Apple's net sales were $391,035 "
                                                                               "million [1]."}]


class FakeOpenAI:
    """Structured calls return `standalone`; records every call."""
    def __init__(self, standalone: str):
        self.standalone, self.calls = standalone, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        content = json.dumps({"reason": "resolved the company", "standalone": self.standalone})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                               usage=SimpleNamespace(prompt_tokens=200, completion_tokens=20))


def rewriter(tmp_path, monkeypatch, standalone: str) -> tuple[Rewriter, FakeOpenAI]:
    client = FakeOpenAI(standalone)
    monkeypatch.setitem(llm_mod._clients, "openai", client)
    return Rewriter(CATALOG, LLM("gpt-4o-mini", "openai", cache_dir=tmp_path)), client


@pytest.mark.parametrize("question, skip", [
    ("And Microsoft's?", None),                                        # names a company, but "and ..." refers back
    ("What about 2023?", None),                                        # names no company
    ("How does that compare with Microsoft?", None),
    ("What was Microsoft's revenue in fiscal 2024?", "names a company"),  # standalone: no call
    ("What were Apple's risk factors last year?", "names a company"),  # relative time is the planner's job
])
def test_when_a_rewrite_is_needed(question, skip):
    got = skip_reason(question, turns(HISTORY), CATALOG)
    assert (got is None) if skip is None else skip in got
    assert skip_reason(question, [], CATALOG) == "no conversation"


def test_turns_keep_the_last_ones_trimmed_without_citations():
    h = [{"question": f"q{i}", "answer": "x" * 1000 + " [3]"} for i in range(5)] + [{"question": " ", "answer": "a"}]
    out = turns(h)
    assert [t["question"] for t in out] == ["q3", "q4"] and len(h[-MAX_TURNS:]) == MAX_TURNS  # the blank one dropped
    assert len(out[0]["answer"]) == MAX_ANSWER_CHARS + 1 and "[3]" not in out[0]["answer"]


def test_problems_catch_invented_and_lost_entities():
    h = turns(HISTORY)
    assert problems("What was Microsoft's revenue in fiscal 2024?", "And Microsoft's?", h, CATALOG) == []
    assert problems("What was Apple's revenue in 2021?", "What about 2021?", h, CATALOG) == []  # 2021: the user's
    assert problems("What was NVIDIA's revenue in 2019?", "And theirs?", h, CATALOG) == ["added years ['2019']"]
    assert problems("What was Apple's revenue?", "And Microsoft's?", h, CATALOG) == ["lost companies ['MSFT']"]
    assert problems("Microsoft revenue", "And theirs?", h, CATALOG) == ["added companies ['MSFT']"]


def test_llm_rewrite_is_used_and_cached(tmp_path, monkeypatch):
    rw, client = rewriter(tmp_path, monkeypatch, "What was Microsoft's revenue in fiscal 2024?")
    out = rw.rewrite("And Microsoft's?", HISTORY)
    assert out.by == "llm" and out.changed and out.question == "What was Microsoft's revenue in fiscal 2024?"
    sent = client.calls[0]["messages"][1]["content"]
    assert "User: What was Apple's revenue in fiscal 2024?" in sent and "[1]" not in sent
    assert rw.rewrite("And Microsoft's?", HISTORY).usage.cached and len(client.calls) == 1


def test_a_rewrite_that_invents_is_rejected(tmp_path, monkeypatch):
    rw, _ = rewriter(tmp_path, monkeypatch, "What was Microsoft's revenue in fiscal 2019?")
    out = rw.rewrite("And Microsoft's?", HISTORY)
    assert out.by == "rejected" and "added years" in out.reason
    assert out.question == "And Microsoft's? (follow-up to: What was Apple's revenue in fiscal 2024?)"  # the rule


def test_no_call_without_need_and_rules_without_llm(tmp_path, monkeypatch):
    rw, client = rewriter(tmp_path, monkeypatch, "unused")
    assert rw.rewrite("What was Microsoft's revenue?", HISTORY).by == "skipped" and not client.calls
    stub = Rewriter(CATALOG, LLM("gpt-4o-mini", "stub"))
    out = stub.rewrite("What about 2023?", HISTORY)
    assert out.by == "rules" and out.question == "What about 2023? (follow-up to: What was Apple's revenue in " \
                                                 "fiscal 2024?)"
