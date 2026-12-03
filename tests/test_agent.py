"""The agent's guards, tools and routing with a scripted fake LLM (no network): allowlist, loop detection, budgets,
finalize, self-correction, access-scoped tools, and its integration in the pipeline."""
import itertools
from datetime import date

import pytest
from conftest import retriever
from langchain_core.messages import AIMessage

from ledgerlens.agent.limits import AgentLimits, Budget
from ledgerlens.agent.router import route
from ledgerlens.agent.run import Agent, AgentResult
from ledgerlens.agent.tools import safe_eval
from ledgerlens.answer.pipeline import Pipeline
from ledgerlens.ingest.relations import latest_filings
from ledgerlens.llm import LLM, Usage
from ledgerlens.platform.access import User
from ledgerlens.platform.resilience import start_request
from ledgerlens.query.companies import Catalog
from ledgerlens.query.planner import Plan, Planner

_ids = itertools.count()


def call(name, **args):
    return {"name": name, "args": args, "id": f"c{next(_ids)}"}


def msg(content="", *calls, tokens=(1000, 50)):
    return AIMessage(content=content, tool_calls=list(calls),
                     usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1], "total_tokens": sum(tokens)})


class ScriptedLLM:
    """A LangChain-like chat model that replies from a script; the last reply repeats forever."""
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def bind_tools(self, tools):
        self.bound = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.prompts.append(messages)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def agent(ws, tmp_path, llm, **limits):
    return Agent(retriever(ws, tmp_path), Catalog.from_workspace(ws), llm, "gpt-4o-mini", AgentLimits(**limits))


def test_safe_eval_is_arithmetic_only():
    assert safe_eval("(716,924 / 637,959 - 1) * 100") == pytest.approx(12.377, abs=1e-3)
    for bad in ("__import__('os').system('ls')", "9**9**9", "True + 1", "[1] * 10", "x" * 400):
        with pytest.raises(ValueError):
            safe_eval(bad)


def test_router():
    one = Plan("answer", ["AAPL"], [], [{"question": "q", "ticker": "AAPL", "filing_years": []}])
    three = Plan("answer", [], [], [{"question": "q", "ticker": t, "filing_years": []} for t in ("A", "B", "C")])
    assert route("What was Apple's revenue?", one)[0] == "pipeline"
    assert route("Rank Apple by revenue", one) == ("agent", "aggregate wording: 'Rank'")
    assert route("Compare three", three) == ("agent", "3 sub-questions")
    assert route("x", one, "agent") == ("agent", "forced")
    assert route("Rank", Plan("investment_advice", [], [], []), "agent")[0] == "pipeline"


def test_answers_from_its_tools_and_cites_the_evidence(ws, tmp_path):
    llm = ScriptedLLM(msg("", call("search_tables", query="total revenue", company="WIDG")),
                      msg("WIDGETCO total revenue was 9,876 million [1]."))
    r = agent(ws, tmp_path, llm).ask("What was WIDG total revenue?")
    assert r.stop_reason is None and r.text.endswith("[1].") and r.budget["steps"] == 2
    assert r.hits and all(h["meta"]["ticker"] == "WIDG" and h["meta"]["kind"] == "table" for h in r.hits)
    assert set(llm.bound) == {"search_filings", "search_tables", "company_relations", "calculate"}
    assert r.cost_usd == pytest.approx(2 * (1000 * 0.15 + 50 * 0.60) / 1e6)


def test_a_tool_off_the_allowlist_is_never_executed(ws, tmp_path):
    llm = ScriptedLLM(msg("", call("calculate", expression="1+1"), call("delete_filings", ticker="WIDG")),
                      msg("I don't know based on the provided filings."))
    r = agent(ws, tmp_path, llm, allowed_tools=frozenset({"search_filings"})).ask("q")
    assert [b[0] for b in r.budget["blocked"]] == ["calculate", "delete_filings"] and r.budget["tool_calls"] == 0
    tool_results = [m.content for m in llm.prompts[1] if m.type == "tool"]
    assert all(c.startswith("Not executed: tool '") for c in tool_results)


def test_a_repeated_search_is_refused_then_the_loop_is_stopped(ws, tmp_path):
    same = lambda: msg("", call("search_filings", query="WIDG total revenue", company="WIDG"))
    llm = ScriptedLLM(same(), same(), same(), msg("WIDGETCO total revenue was 9,876 million [1]."))
    r = agent(ws, tmp_path, llm).ask("q")
    assert r.budget["tool_calls"] == 1 and r.budget["repeats"] == 2 and r.stop_reason == "loop"
    assert r.text.endswith("[1].")  # finalize answered from the evidence so far


def test_max_steps_routes_to_finalize(ws, tmp_path):
    words = iter(["revenue", "employees", "risks", "segments", "tables"])
    llm = ScriptedLLM(*[msg("", call("search_filings", query=next(words))) for _ in range(4)],
                      msg("I don't know based on the provided filings."))
    r = agent(ws, tmp_path, llm, max_steps=2).ask("q")
    assert r.stop_reason == "max_steps" and r.budget["steps"] == 3  # 2 agent steps + finalize
    assert "research limit (max_steps)" in llm.prompts[-1][-1].content


def test_cost_budget_stops_before_the_call_that_would_overshoot(ws, tmp_path):
    llm = ScriptedLLM(msg("", call("search_filings", query="revenue"), tokens=(100, 10)),
                      msg("", call("search_filings", query="employees")), msg("Answer [1]."))
    limit = 0.001
    r = agent(ws, tmp_path, llm, max_cost_usd=limit).ask("q")
    assert r.stop_reason == "max_cost" and r.budget["steps"] == 2  # one agent step, then finalize: no second step
    assert r.cost_usd < limit


def test_ungrounded_numbers_are_sent_back_once(ws, tmp_path):
    llm = ScriptedLLM(msg("", call("search_tables", query="total revenue", company="WIDG")),
                      msg("WIDGETCO total revenue was 12,345 million [1]."),
                      msg("WIDGETCO total revenue was 9,876 million [1]."))
    r = agent(ws, tmp_path, llm).ask("q")
    assert r.self_corrected and r.text.startswith("WIDGETCO total revenue was 9,876")
    assert "12345" in llm.prompts[2][-1].content  # the feedback names the ungrounded number


def test_tools_are_scoped_to_the_users_tickers(ws, tmp_path):
    key = latest_filings(ws)["WIDG"]["key"]
    chunk = ws.read_chunks("structctx350", key)[0]["id"]
    ws.write_relations(key, [{"subject": "WIDGETCO", "relation": "COMPETES_WITH", "object": "ACME", "evidence": "e",
                              "chunk": chunk, "raw": "ACME"}])
    llm = ScriptedLLM(msg("", call("search_filings", query="revenue", company="WIDG"), call("search_filings", query="revenue"),
                          call("company_relations")), msg("done"))
    a = agent(ws, tmp_path, llm)
    assert len(a.relations) == 1
    r = a.ask("q", allowed_tickers={"ACME"})
    results = [m.content for m in llm.prompts[1] if m.type == "tool"]
    assert "Input should be 'ACME'" in results[0]  # the schema itself only lists the user's tickers
    assert results[2].startswith("No matching relationships")  # the WIDG-sourced edge is invisible
    assert r.hits and {h["meta"]["ticker"] for h in r.hits} == {"ACME"}


class PlannerLLM:
    stub = False

    def __init__(self, subs):
        self.subs = subs

    def chat_json(self, messages, schema, name="result"):
        return {"reason": "r", "companies": [], "unsupported_companies": [], "route": "answer",
                "sub_questions": [{"question": q, "ticker": t, "filing_years": []} for q, t in self.subs]}, Usage("fake", cached=True)


def pipeline(ws, tmp_path, agent_llm, subs=(("total revenue", "WIDG"),), resilient=False, provider="openai"):
    catalog = Catalog.from_workspace(ws)
    planner = Planner(catalog, PlannerLLM(list(subs)), today=date(2026, 10, 1))
    llm = LLM("gpt-4o-mini", provider, cache_dir=tmp_path / "llm")
    ag = Agent(retriever(ws, tmp_path), catalog, agent_llm, "gpt-4o-mini")
    return Pipeline(retriever(ws, tmp_path), planner, llm, k=4, resilient=resilient, agent=ag)


def test_pipeline_routes_aggregate_questions_to_the_agent(ws, tmp_path):
    llm = ScriptedLLM(msg("", call("search_tables", query="total revenue", company="WIDG")),
                      msg("WIDGETCO total revenue was 9,876 million [1]."))
    reserved = []
    a = pipeline(ws, tmp_path, llm).ask("Which company had the highest total revenue?", reserve=reserved.append)
    assert a.route == "agent" and a.route_reason == "aggregate wording: 'highest'" and a.checks["passed"]
    assert reserved == [AgentLimits().max_cost_usd] and a.agent["steps"] == 2 and a.cost_usd == a.agent_cost_usd


def test_evidence_outside_the_users_scope_withholds_the_agent_answer(ws, tmp_path, monkeypatch):
    p = pipeline(ws, tmp_path, ScriptedLLM(msg("x")), subs=(("total revenue", "ACME"),))
    widg = {"id": "w1", "text": "secret", "meta": {"ticker": "WIDG"}}  # a tool bug let a WIDG passage through
    monkeypatch.setattr(p.agent, "ask", lambda *a, **k: AgentResult("WIDG says [1]", [widg], None, {"steps": 1}))
    a = p.ask("Rank them", user=User("acme", ("ACME",)), mode="agent")
    assert a.refused_by == "access_violation" and "can't be shown" in a.text


def test_agent_failure_falls_back_to_the_pipeline_when_resilient(ws, tmp_path, monkeypatch):
    p = pipeline(ws, tmp_path, ScriptedLLM(msg("x")), resilient=True)
    monkeypatch.setattr(p.agent, "ask", lambda *a, **k: 1 / 0)
    monkeypatch.setattr(p, "generate", lambda q, hits, tr, emit=None: ("WIDGETCO total revenue was 9,876 million [1].", None))
    start_request()
    a = p.ask("Rank WIDG by total revenue", mode="agent")
    assert a.route == "pipeline" and "agent failed (ZeroDivisionError)" in a.route_reason and a.degraded == ["agent"]


def test_stub_never_uses_the_agent(ws, tmp_path):
    start_request()
    a = pipeline(ws, tmp_path, ScriptedLLM(msg("x")), resilient=True, provider="stub").ask("Rank WIDG", mode="agent")
    assert a.route == "pipeline" and a.degraded == ["agent"]


def test_budget_estimate_needs_room_for_the_next_call_and_finalize():
    b = Budget(AgentLimits(max_cost_usd=0.001, max_output_tokens=100), "gpt-4o-mini")
    assert b.exceeded(1000) is None                 # 2 x (1000 x 0.15 + 100 x 0.6) / 1e6 = 0.00042
    assert b.exceeded(3000) == "max_cost"           # 2 x 0.00051 = 0.00102
