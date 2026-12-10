"""ReAct agent as an explicit LangGraph StateGraph.

ReAct = interleave reasoning and acting: the LLM picks the next tool call, sees the result, and repeats until it can
answer. With native tool calling the "reasoning" is the model's choice of calls; no free-text parsing.

    START ─► agent ──(tool calls, within budget)──► tools ──(within budget)──► agent ...
               │                                      │
               ├──(final answer)──► check ──(ok, or already retried)──► END
               │                      └──(ungrounded numbers, once)──► agent   (self-correction from a deterministic check)
               └──(limit reached)──► finalize ◄──(limit reached)┘──► END

  agent     the LLM with the allowed tools bound; one call = one step, charged to the Budget
  tools     OUR executor: allowlist, loop detection and the tool-call budget are checked BEFORE running anything
  check     the output check on the final answer; numbers not in the cited passages are sent back ONCE ("verify or
            remove"): the warn-only guardrail becomes a correction step (it fixed two invented figures in rag-mastery)
  finalize  limit reached: one last LLM call WITHOUT tools answers from the evidence so far, or refuses

Per-run objects (LLM, tools, Evidence, Budget, Trace) travel in config["configurable"]["run"], not in the state: the
state holds only what the graph routes on. The LLM is any LangChain chat model (ChatOpenAI in production, a scripted
fake in tests).
"""
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from ledgerlens.guardrails.output import check_answer
from ledgerlens.ingest.chunking import count_tokens

FINALIZE = """You have reached the research limit ({reason}). Do not call tools. Answer the question now using ONLY the
passages already retrieved above, citing them as [n]. If they do not contain the answer, reply exactly:
"I don't know based on the provided filings." """

CHECK = """Check before you finish: these numbers in your answer do not appear in the passages you cited: {nums}.
For each one, find it in a retrieved passage and cite that passage, compute it with calculate, or remove it.
Then write the whole final answer again, for the user: do not mention this check, a correction or your steps."""


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # reducer: node outputs are APPENDED
    stop_reason: str | None
    checked: bool  # the output check already sent its feedback once


def _run(config) -> dict:
    return config["configurable"]["run"]


def prompt_tokens(run: dict, messages: list) -> int:
    """The next call's prompt size: system prompt, every message and tool call, plus the tool schemas."""
    text = [run["system"]] + [str(m.content) for m in messages]
    text += [str(c["args"]) for m in messages for c in getattr(m, "tool_calls", None) or []]
    return sum(count_tokens(t) for t in text) + run.get("tool_schema_tokens", 0) + 4 * len(messages)


def _usage(resp) -> tuple[int, int]:
    u = resp.usage_metadata or {}
    return u.get("input_tokens", 0), u.get("output_tokens", 0)


def agent_node(state: AgentState, config) -> dict:
    run = _run(config)
    llm = run["llm"].bind_tools([run["tools"][n] for n in run["allowed"]])
    with run["trace"].span("agent_step", step=run["budget"].steps + 1) as sp:
        resp = llm.invoke([SystemMessage(run["system"])] + state["messages"])
        tin, tout = _usage(resp)
        run["budget"].charge(tin, tout)
        sp.update(input_tokens=tin, output_tokens=tout, cost_usd=run["budget"].last_cost,
                  tool_calls=[[c["name"], c["args"]] for c in resp.tool_calls])
    return {"messages": [resp]}


def tools_node(state: AgentState, config) -> dict:
    """Execute the last message's tool calls, each through the guard first."""
    run = _run(config)
    out, repeats = [], 0
    calls = state["messages"][-1].tool_calls
    for call in calls:
        refused = run["budget"].admit(call["name"], call["args"])
        repeats += bool(refused and refused.startswith("repeated"))
        if refused:
            with run["trace"].span("tool_refused", tool=call["name"], reason=refused):
                pass
            content = f"Not executed: {refused}."
        else:
            try:
                content = run["tools"][call["name"]].invoke(call["args"])
            except Exception as e:  # noqa: BLE001 -- a bad argument must not crash the run: the LLM sees the error
                content = f"Tool error: {str(e)[:300]}"
        out.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"]))
    run["budget"].end_step(len(calls), repeats)
    return {"messages": out}


def finalize_node(state: AgentState, config) -> dict:
    run = _run(config)
    reason = run.get("stop") or run["budget"].exceeded() or "limit"
    msgs = [SystemMessage(run["system"])] + state["messages"]
    if isinstance(msgs[-1], AIMessage) and msgs[-1].tool_calls:  # unanswered tool calls are invalid API input
        msgs[-1] = AIMessage(content=msgs[-1].content or "(stopped before running more tools)")
    with run["trace"].span("finalize", reason=reason) as sp:
        resp = run["llm"].invoke(msgs + [HumanMessage(FINALIZE.format(reason=reason))])
        tin, tout = _usage(resp)
        run["budget"].charge(tin, tout)
        sp.update(input_tokens=tin, output_tokens=tout, cost_usd=run["budget"].last_cost)
    return {"messages": [AIMessage(content=resp.content)], "stop_reason": reason}


def check_node(state: AgentState, config) -> dict:
    run = _run(config)
    with run["trace"].span("agent_check") as sp:
        report = check_answer(state["messages"][-1].content, [h["text"] for h in run["evidence"].hits],
                              computed=run["evidence"].calcs)
        sp.update(ungrounded=report["ungrounded_numbers"], invalid_citations=report["invalid_citations"])
    retry_ok = not run["budget"].exceeded(prompt_tokens(run, state["messages"]))
    if report["ungrounded_numbers"] and not state.get("checked") and retry_ok:
        return {"messages": [HumanMessage(CHECK.format(nums=", ".join(report["ungrounded_numbers"])))], "checked": True}
    return {"checked": True}


def after_check(state: AgentState) -> str:
    return "agent" if isinstance(state["messages"][-1], HumanMessage) else END


def _stop(run: dict, reason: str | None) -> str:
    """Route to finalize, recording WHY (the reason a router saw, including the pre-call estimate)."""
    run["stop"] = reason
    return "finalize"


def after_agent(state: AgentState, config) -> str:
    if not state["messages"][-1].tool_calls:
        return "check"
    run = _run(config)
    reason = run["budget"].exceeded()
    return _stop(run, reason) if reason else "tools"


def after_tools(state: AgentState, config) -> str:
    run = _run(config)
    b = run["budget"]
    if b.tool_calls >= b.limits.max_tool_calls:
        return _stop(run, "max_tool_calls")
    reason = b.exceeded(prompt_tokens(run, state["messages"]))
    return _stop(run, reason) if reason else "agent"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_node("finalize", finalize_node)
    g.add_node("check", check_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, {"tools": "tools", "finalize": "finalize", "check": "check"})
    g.add_conditional_edges("check", after_check, {"agent": "agent", END: END})
    g.add_conditional_edges("tools", after_tools, {"agent": "agent", "finalize": "finalize"})
    g.add_edge("finalize", END)
    return g.compile()
