"""Ask: a chat over the indexed 10-Ks. Streams the route, agent steps and answer from the API; every [n] links to its
source card (filing on SEC EDGAR + the passage); badges show the grounding checks, fallbacks and cache.

The conversation lives here (session state); each question goes with the last answered turns, and a follow-up the API
rewrote shows the question it actually answered."""
import json
import re

import httpx
import streamlit as st

from ledgerlens import config
from ledgerlens.query.followup import MAX_TURNS
from ledgerlens.ui import session
from ledgerlens.ui.client import APIError, Client

MODES = {"auto": "Auto (router decides)", "pipeline": "Pipeline", "agent": "Agent"}
CITE = re.compile(r"\[(\d+)\]")


def demo_users() -> dict[str, str]:
    """label -> api key, from users.example.json (public demo keys)."""
    path = config.ROOT / "users.example.json"
    if not path.exists():
        return {}
    out = {}
    for u in json.loads(path.read_text()):
        scope = ", ".join(u["tickers"]) if u.get("tickers") else "all tickers"
        out[f"{u['id']} ({scope}, {u.get('rpm', 30):g}/min)"] = u["api_key"]
    return out


def md(text: str, key: str) -> str:
    """Answer text as safe markdown: `$` isn't LaTeX, and [n] links to source card n."""
    text = text.replace("$", r"\$")
    return CITE.sub(lambda m: f"[[{m[1]}]](#src-{key}-{m[1]})", text)


def passage(text: str) -> str:
    lines = text.split("\n")
    return "\n".join(lines[1:] if lines and lines[0].startswith("[") else lines).strip()  # drop the context header


def tool_line(e: dict) -> str | None:
    if e.get("tool_calls"):
        calls = "; ".join(f"`{c['name']}`(" + ", ".join(f"{k}={v!r}" for k, v in c["args"].items() if v is not None)
                          + ")" for c in e["tool_calls"])
        return f"Step {e['step']}: {calls}"
    if e.get("node") == "finalize":
        return f"Stopped: {e.get('stop_reason')}"
    return None


def badges(r: dict) -> None:
    done, checks = r.get("done") or {}, r.get("checks") or {}
    out = []
    if checks:
        if checks.get("withheld"):
            out.append(":red-badge[:material/block: Withheld: failed the grounding checks]")
        elif checks.get("passed"):
            out.append(":green-badge[:material/check: Numbers and citations grounded]")
        else:
            why = [f"ungrounded numbers {', '.join(checks['ungrounded_numbers'])}" if checks.get("ungrounded_numbers")
                   else "", "invalid citations" if checks.get("invalid_citations") else "",
                   "no citations" if checks.get("uncited_answer") else ""]
            out.append(f":orange-badge[:material/warning: Check the sources: {'; '.join(w for w in why if w)}]")
        if checks.get("derived_numbers"):
            out.append(f":blue-badge[Computed: {', '.join(map(str, checks['derived_numbers']))}]")
    for d in done.get("degraded") or []:
        out.append(f":orange-badge[:material/healing: Fallback: {d}]")
    if done.get("cache") == "hit":
        out.append(":gray-badge[:material/bolt: From cache]")
    if done.get("refused_by"):
        out.append(f":gray-badge[Not answered: {done['refused_by']}]")
    if out:
        st.markdown(" ".join(out))


def sources(r: dict, key: str) -> None:
    """The cited passages as cards (header, EDGAR link, the passage on demand); the rest as one line."""
    cited = {int(n) for n in CITE.findall(r.get("answer", ""))}
    srcs = r.get("sources") or []
    if not srcs:
        return
    shown = [s for s in srcs if s["n"] in cited] or srcs
    rest = [s for s in srcs if s not in shown]
    with st.expander(f"Sources: {len(shown)} cited" + (f" of {len(srcs)} retrieved" if rest else ""), expanded=True):
        for s in shown:
            st.markdown(f'<div id="src-{key}-{s["n"]}"></div>', unsafe_allow_html=True)
            head, btn = st.columns([12, 2], vertical_alignment="center")
            title = f"**[{s['n']}]** {s['ticker']} 10-K FY{s['fiscal_year']} · {s['item']}"
            if s.get("section"):
                title += f" · {s['section'].capitalize() if s['section'].isupper() else s['section']}"
            head.markdown(title.replace("$", r"\$") + (f" · [Filing on SEC EDGAR]({s['url']})" if s.get("url") else ""))
            if s.get("text"):
                with btn.popover("Passage", icon=":material/article:", use_container_width=True):
                    st.text(passage(s["text"]))
        if rest:
            st.caption("Also retrieved, not cited: " + " · ".join(
                f"[{s['n']}] {s['ticker']} FY{s['fiscal_year']} {s['item']}" for s in rest))


def footer(r: dict, key: str, client: Client | None) -> None:
    d = r.get("done") or {}
    if not d:
        return
    bits = [f"route: {d.get('route') or '-'}" + (f" ({d['route_reason']})" if d.get("route_reason") else "")]
    if d.get("agent"):
        a = d["agent"]
        bits.append(f"{a.get('steps')} steps, {a.get('tool_calls')} tool calls")
    bits += [f"{d.get('latency_ms', 0) / 1000:.1f} s", f"${d.get('cost_usd', 0):.5f}", f"trace {d['trace_id']}"]
    left, right = st.columns([5, 1])
    left.caption(" · ".join(bits).replace("$", r"\$"))
    if client is not None and d.get("answer") and not d.get("refused_by"):
        with right:
            rating = st.feedback("thumbs", key=f"fb-{key}")
            sent = st.session_state.setdefault("feedback_sent", set())
            if rating is not None and key not in sent:
                try:
                    client.feedback(d["trace_id"], "up" if rating == 1 else "down")
                    sent.add(key)
                    st.toast("Thanks for the feedback")
                except (APIError, httpx.HTTPError) as e:
                    st.toast(f"Feedback not sent: {e}")


def history(msgs: list[dict]) -> list[dict]:
    """The turns sent with the next question: every one that completed, refusals included (an "I don't know" still
    says what the user is asking about); errors are left out. Each as it was answered (the standalone question of a
    follow-up), so a chain of follow-ups keeps resolving."""
    out = []
    for m in msgs:
        d = m["result"].get("done") or {}
        if d and not m["result"].get("error"):
            out.append({"question": d.get("standalone_question") or m["question"], "answer": d.get("answer") or ""})
    return out[-MAX_TURNS:]


def answering(question: str) -> None:
    st.caption(f":material/edit: Answering: *{question.replace('$', r'\$').replace('*', r'\*')}*")


def render(r: dict, key: str, client: Client | None, live: bool = False) -> None:
    """live: just streamed, its status box (with the agent's steps) is still on the page."""
    if (q := (r.get("done") or {}).get("standalone_question") or r.get("standalone")) and not live:
        answering(q)
    if r.get("steps") and not live:
        with st.expander(f"Agent: {len(r['steps'])} steps", icon=":material/account_tree:"):
            st.markdown("\n".join(f"- {s}" for s in r["steps"]))
    if r.get("error"):
        st.error(r["error"], icon=":material/error:")
        return
    st.markdown(md(r.get("answer", ""), key))
    badges(r)
    sources(r, key)
    footer(r, key, client)


def ask(client: Client, question: str, mode: str, key: str, turns: list[dict] | None = None) -> dict:
    """Stream one answer into the page; returns what `render` needs to redraw it."""
    r: dict = {"steps": [], "answer": ""}
    rewritten = st.empty()
    status = st.status("Planning…", expanded=False)
    answer = st.empty()
    try:
        for ev in client.stream(question, mode, turns):
            k, d = ev["event"], ev["data"]
            if k == "rewrite":
                r["standalone"] = d["question"]
                with rewritten.container():
                    answering(d["question"])
            elif k == "route":
                status.update(label="Agent working…" if d["target"] == "agent" else "Retrieving passages…")
                status.write(f"Route: **{d['target']}** ({d['reason']})")
            elif k == "step" and (line := tool_line(d)):
                r["steps"].append(line)
                status.write(line)
            elif k == "sources":
                r["sources"] = d["sources"]
                status.update(label=f"Writing the answer from {len(d['sources'])} passages…")
            elif k == "token":
                r["answer"] += d["text"]
                answer.markdown(md(r["answer"], key) + " ▌")
            elif k == "reset":
                r["answer"] = ""
            elif k == "checks":
                r["checks"] = d
            elif k == "done":
                r["done"], r["answer"], r["sources"] = d, d["answer"], d["sources"]
            elif k == "error":
                r["error"] = d["message"] + (f" ({d['code']})" if d.get("code") else "")
    except APIError as e:
        r["error"] = {401: "Invalid API key.", 403: e.message,
                      503: "The API is still loading the index; try again in a few seconds.",
                      429: f"{e.message}. Retry in {e.retry_after or 'a few'} s."}.get(e.status, f"{e.status}: {e.message}")
    except httpx.ConnectError:
        r["error"] = f"The API isn't reachable at {config.API_URL}: start it with `uv run ledgerlens serve`."
    except httpx.HTTPError as e:
        r["error"] = f"Connection lost: {type(e).__name__}"
    status.update(label="Failed" if r.get("error") else "Done", state="error" if r.get("error") else "complete")
    answer.empty()
    return r


def page() -> None:
    st.title("LedgerLens")
    st.caption("Questions about SEC 10-K filings, answered from the filings, with every number checked against the "
               "cited passage.")
    with st.sidebar:
        users = {} if config.ENV == "production" else demo_users()  # never offer demo keys in production
        email = session.signed_in()
        if session.auth_on():  # the UI's own key, acting for the signed-in account (its limits apply)
            api_key = config.UI_API_KEY
            st.caption(f"Signed in as {email}")
        elif config.UI_API_KEY:
            api_key = config.UI_API_KEY
        elif users:
            api_key = users[st.selectbox("User (demo keys)", list(users), help="Each key has its own ticker access, "
                                                                                "rate limit and daily budget")]
        else:
            api_key = st.text_input("API key", type="password")
        mode = st.radio("Answer with", list(MODES), format_func=MODES.get, help="Auto sends multi-company, "
                        "ranking and relation questions to the agent and everything else to the fixed pipeline")
        client = Client(api_key, email=email)
        info = client.ready()
        if info:
            st.caption(f"API ready · {len(info['tickers'])} companies: {', '.join(info['tickers'])} · "
                       f"{info['chunks']:,} passages")
        else:
            st.warning(f"API not ready at {config.API_URL}", icon=":material/cloud_off:")
        if st.button("New chat", icon=":material/refresh:"):
            st.session_state.messages = []
    msgs = st.session_state.setdefault("messages", [])
    for i, m in enumerate(msgs):
        st.chat_message("user").markdown(m["question"].replace("$", r"\$"))
        with st.chat_message("assistant"):
            render(m["result"], str(i), client)
    if q := st.chat_input("Ask about revenue, risks, segments, suppliers…"):
        st.chat_message("user").markdown(q.replace("$", r"\$"))
        with st.chat_message("assistant"):
            key = str(len(msgs))
            r = ask(client, q, mode, key, history(msgs))
            render(r, key, client, live=True)
        msgs.append({"question": q, "result": r})


page()
