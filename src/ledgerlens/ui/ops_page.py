"""Operations: the service's health from its traces, feedback and online-eval scores (ledgerlens.platform.dashboard).
Reads DATA_DIR directly (in docker compose, the volume the API writes)."""
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from ledgerlens.platform import dashboard

# the reference palette's categorical slots 1-2 (validated pair), stepped per theme
SERIES = {"light": ("#257de0", "#f47230"), "dark": ("#338ced", "#e76624")}


def colors() -> tuple[str, str]:
    return SERIES["dark" if getattr(st.context.theme, "type", None) == "dark" else "light"]


def fmt(x, spec: str, none: str = "–") -> str:
    return none if x is None else format(x, spec)


def bars(df: pd.DataFrame, cat: str, val: str, title: str, unit: str, tip_fmt: str = ",.0f") -> None:
    """Horizontal bars, one hue (one series: the title names it, no legend), largest first, hover for the value."""
    if df.empty:
        st.caption(f"{title}: no data")
        return
    chart = alt.Chart(df).mark_bar(color=colors()[0], cornerRadiusEnd=4).encode(
        x=alt.X(f"{val}:Q", title=unit, axis=alt.Axis(grid=True, tickCount=4)),
        y=alt.Y(f"{cat}:N", sort="-x", title=None, scale=alt.Scale(paddingInner=0.35),
                axis=alt.Axis(labelLimit=180)),
        tooltip=[alt.Tooltip(f"{cat}:N"), alt.Tooltip(f"{val}:Q", format=tip_fmt, title=unit)],
    ).properties(title=title, height=alt.Step(26))
    st.altair_chart(chart, use_container_width=True)
    with st.expander("Table", icon=":material/table:"):
        st.dataframe(df, hide_index=True, use_container_width=True)


def drift_chart(base: list[float], recent: list[float], since: str) -> None:
    if not base or not recent:
        st.caption("Drift needs 20+ answered requests both before and inside the recent window.")
        return
    df = pd.concat([pd.DataFrame({"score": base, "window": f"before {since}"}),
                    pd.DataFrame({"score": recent, "window": f"since {since}"})])
    c1, c2 = colors()
    chart = alt.Chart(df).transform_bin("bin", "score", bin=alt.Bin(maxbins=20)).transform_joinaggregate(
        total="count()", groupby=["window"]).transform_calculate(share="1 / datum.total").mark_bar(
        cornerRadiusEnd=4, opacity=0.75, binSpacing=2).encode(
        x=alt.X("bin:Q", bin="binned", title="best rerank score of the request"),
        x2="bin_end:Q",
        y=alt.Y("sum(share):Q", stack=None, title="share of requests", axis=alt.Axis(format="%")),
        color=alt.Color("window:N", scale=alt.Scale(range=[c1, c2]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["window:N", alt.Tooltip("sum(share):Q", format=".0%", title="share")],
    ).properties(height=220)
    st.altair_chart(chart, use_container_width=True)


def page() -> None:
    st.title("Operations")
    all_tags = dashboard.tags()
    if not all_tags:
        st.info("No traces yet: ask something on the Ask page (or `uv run ledgerlens ask ...`).")
        return
    with st.sidebar:
        span = st.date_input("Days", value=(), help="Empty = every day with traces")
        excluded = st.multiselect("Exclude tags", [t for t in all_tags if t != "-"],
                                  help="Eval and load-test runs are tagged (TRACE_TAG); real traffic has no tag")
        recent = st.slider("Drift: recent window (days)", 1, 30, 7)
    since, until = (span[0], span[-1]) if span else (None, None)
    data = dashboard.load(since, until, set(excluded))
    m = dashboard.compute(data["traces"], data["feedback"], data["scores"], recent)
    if not m["n"]:
        st.info("No traces match the filters.")
        return
    st.caption(f"{m['n']:,} requests · {m['days'][0]} → {m['days'][-1]}")

    row = st.columns(5)
    row[0].metric("Latency p50 / p95", f"{fmt(m['latency_p50'], '.1f')} / {fmt(m['latency_p95'], '.1f')} s")
    row[1].metric("First token p50 / p95 (streamed)", f"{fmt(m['ttft_p50'], '.1f')} / {fmt(m['ttft_p95'], '.1f')} s",
                  help="Streamed requests only: what users feel as latency")
    row[2].metric("Cost per request", f"${fmt(m['cost_per_request'], '.5f')}", help="List prices")
    row[3].metric("Cache hits", fmt(m["cache_hit_rate"], ".0%"))
    row[4].metric("Grounding checks passed", fmt(m["checks_pass_rate"], ".0%"), help="Fresh answers only")
    row = st.columns(5)
    row[0].metric("Refused", fmt(m["refusal_rate"], ".0%"), help="A spike means a broken router or retriever")
    row[1].metric("Errors", fmt(m["error_rate"], ".1%"))
    row[2].metric("Degraded (fallbacks)", fmt(m["degraded_rate"], ".0%"),
                  help="Fallbacks hide outages from users: " + (", ".join(f"{k} {v}" for k, v in m["degraded"].items())
                                                               or "none"))
    row[3].metric("Routed to the agent", fmt(m["routes"].get("agent", 0) / m["n"], ".0%"))
    row[4].metric("Total spend", f"${m['cost_total']:.4f}")

    left, right = st.columns(2)
    with left:
        stages = pd.DataFrame([{"stage": k, "p50 ms": v["p50_ms"], "p95 ms": v["p95_ms"], "requests": v["n"]}
                               for k, v in m["stages"].items() if (v["p50_ms"] or 0) >= 1])
        bars(stages, "stage", "p50 ms", "Latency per stage (p50)", "ms")
    with right:
        bars(pd.DataFrame([{"outcome": k, "requests": v} for k, v in m["outcomes"].items()]), "outcome", "requests",
             "Outcomes", "requests")
    left, right = st.columns(2)
    with left:
        bars(pd.DataFrame([{"stage": k, "USD": v} for k, v in m["stage_cost"].items()]), "stage", "USD",
             "Spend per stage", "USD", ",.5f")
    with right:
        st.markdown("**Score drift**")
        d = m["drift"]
        st.metric("PSI of the best rerank score", fmt(d["psi"], ".3f"),
                  help="< 0.1 stable · 0.1-0.25 moderate shift · > 0.25 large: traffic or retrieval changed")
        drift_chart(d["baseline"], d["recent"], d["since"])

    st.subheader("Feedback")
    fb = m["feedback"]
    st.caption(f"👍 {fb.get('up', 0)} · 👎 {fb.get('down', 0)} — thumbs-down answers are golden-set candidates")
    if m["thumbs_down"]:
        st.dataframe(pd.DataFrame(m["thumbs_down"])[["at", "trace_id", "question", "answer", "comment"]],
                     hide_index=True, use_container_width=True)
    st.subheader("Online eval")
    on = m["online"]
    st.caption(f"{on['n']} sampled answers judged (`ledgerlens eval online`) · mean faithfulness "
               f"{fmt(on['faithfulness'], '.2f')}")
    if on["low"]:
        st.dataframe(pd.DataFrame(on["low"])[["trace_id", "route", "faithfulness", "unsupported"]], hide_index=True,
                     use_container_width=True)
    st.caption(f"Data: {date.today().isoformat()} · traces, feedback and scores under DATA_DIR")


page()
