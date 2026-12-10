"""The agent's tools (LangChain StructuredTools over our retrieval code).

A tool = a function + a name + a description + a typed argument schema. The LLM never runs code: it emits a
structured call, OUR code validates and executes it, and the result goes back as a ToolMessage. The description and
the schema ARE the prompt for when and how to use a tool.

Every passage a tool returns is registered in one Evidence list and numbered once ([1], [2], ...) for the whole run,
so the final answer can cite passages found by different calls, and the output checks work on it unchanged.

  search_filings     hybrid + rerank over the index, optional company / fiscal-year filter
  search_tables      the same, restricted to table chunks (financial statements, segment tables)
  company_relations  the relation graph (ingest.relations): competitors, suppliers, partners..., with sources
  calculate          arithmetic on numbers from the passages, so the LLM doesn't do it

Access control: every search is pre-filtered to the user's tickers, and relation edges whose source chunk the user
may not see are removed before the agent can list them (they're read by id, not through a search).
Ticker and company names in the schemas come from the catalog: whatever is indexed.
"""
import ast
import operator
from typing import Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, create_model

from ledgerlens.platform.trace import Trace
from ledgerlens.query.companies import Catalog
from ledgerlens.retrieval.retriever import Retriever

K = 5  # passages per search: NOT an argument. Exposed as a knob, gpt-4o-mini chose k=1 on every call, got the wrong
#        table and then fed invented numbers to calculate.
RELATIONS = ["COMPETES_WITH", "SUPPLIED_BY", "CUSTOMER_IS", "PARTNERS_WITH", "ACQUIRED_OR_INVESTED_IN"]


class Evidence:
    """All passages the agent has seen in one run, numbered in order of first appearance."""

    def __init__(self):
        self.hits: list[dict] = []
        self._num: dict[str, int] = {}
        self.calcs: list[tuple[str, float]] = []  # calculate's (expression, result): checked against the passages

    def add(self, hit: dict) -> int:
        if hit["id"] not in self._num:
            self.hits.append(hit)
            self._num[hit["id"]] = len(self.hits)
        return self._num[hit["id"]]

    def render(self, hits: list[dict], max_chars: int = 1800) -> str:
        if not hits:
            return "No passages found. Try other words, another filing year, or search_tables / search_filings."
        out = []
        for h in hits:
            n = self.add(h)
            m = h["meta"]
            out.append(f"[{n}] {m['ticker']} 10-K FY{m['fiscal_year']}, {m['item']} ({h['id']})\n{h['text'][:max_chars]}")
        return "\n\n".join(out)


class CalcArgs(BaseModel):
    expression: str = Field(description="Arithmetic only: numbers, + - * / ** ( ), e.g. '(716924 / 637959 - 1) * 100'")


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr: str) -> float:
    """Arithmetic by walking the AST: never eval(), which would run any Python the LLM (or an injected passage) wrote."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:  # 9**9**9 would hang the process: a DoS via the LLM
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"not allowed: {type(node).__name__}")
    if len(expr) > 300:
        raise ValueError("expression too long")
    return ev(ast.parse(expr.replace(",", ""), mode="eval").body)


def make_tools(R: Retriever, catalog: Catalog, relations: list[dict], evidence: Evidence, trace: Trace,
               allowed_tickers: set[str] | None = None) -> dict[str, StructuredTool]:
    """Tools bound to one retriever, one run's Evidence and Trace, and (access control) the user's tickers."""
    tickers = [t for t in catalog.tickers if allowed_tickers is None or t in allowed_tickers] or catalog.tickers
    Ticker = Literal[tuple(tickers)]
    names = sorted({e["subject"] for e in relations}) or [c.name for c in catalog.companies]
    by_id = R.by_id
    if allowed_tickers is not None:
        relations = [e for e in relations if e["chunk"] in by_id and by_id[e["chunk"]]["ticker"] in allowed_tickers]

    SearchArgs = create_model(
        "SearchArgs",
        query=(str, Field(description="What to look for, in the words a 10-K would use (e.g. 'total net sales', "
                                      "'purchases of property and equipment', 'employees')")),
        company=(Ticker | None, Field(None, description="Restrict to one company's filings")),
        fiscal_years=(list[int] | None, Field(None, description="Restrict to these FILING fiscal years. Each 10-K also "
                                              "reports the 1-2 prior years, so FY2024 data is in the FY2024 and FY2025 "
                                              "filings")))
    RelationArgs = create_model(
        "RelationArgs",
        company=(Literal[tuple(names)] | None, Field(None, description="The filer whose relationships to list; omit "
                                                                       "for all")),
        relation=(Literal[tuple(RELATIONS)] | None, None),
        other=(str | None, Field(None, description="Only edges whose other party matches this name (e.g. 'OpenAI', "
                                                   "'TSMC')")))

    def _search(query: str, company=None, fiscal_years=None, tables_only: bool = False) -> str:
        sub = {"ticker": company, "filing_years": fiscal_years or []}
        f = Retriever.plan_filter(sub, allowed_tickers) or {}
        if f.get("ticker") == []:
            return "No passages found: that company's filings are not available."
        if tables_only:
            f["kind"] = ["table"]
        name = "search_tables" if tables_only else "search_filings"
        with trace.span(f"tool:{name}", query=query, filters=f) as sp:
            hits = R.retrieve(query, k=K, filters=f or None)
            sp.update(ids=[h["id"] for h in hits], top_score=round(hits[0]["score"], 2) if hits else None)
            return evidence.render(hits)

    def search_filings(query: str, company=None, fiscal_years=None) -> str:
        return _search(query, company, fiscal_years)

    def search_tables(query: str, company=None, fiscal_years=None) -> str:
        return _search(query, company, fiscal_years, tables_only=True)

    def company_relations(company=None, relation=None, other=None) -> str:
        with trace.span("tool:company_relations", company=company, relation=relation, other=other) as sp:
            found = [e for e in relations if (not company or e["subject"] == company)
                     and (not relation or e["relation"] == relation)
                     and (not other or other.lower() in (e["object"] + " " + e["raw"]).lower())]
            sp["n_edges"] = len(found)
            if not found:
                return "No matching relationships (the graph covers Item 1 / 1A of each company's latest 10-K only)."
            lines = []
            for e in found[:25]:
                row = by_id[e["chunk"]]
                n = evidence.add({"id": e["chunk"], "text": row["text"], "meta": R._meta(row), "score": 0.0})
                lines.append(f"{e['subject']} {e['relation']} {e['object']}   source [{n}]: \"{e['evidence']}\"")
            more = f"\n(+{len(found) - 25} more; filter by company or relation)" if len(found) > 25 else ""
            return "Relationships stated in the filings (each with its source passage):\n" + "\n".join(lines) + more

    def calculate(expression: str) -> str:
        with trace.span("tool:calculate", expression=expression) as sp:
            try:
                v = safe_eval(expression)
                sp["result"] = v
                evidence.calcs.append((expression, float(v)))
                return f"{expression} = {v:,.4f}".rstrip("0").rstrip(".")
            except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as e:
                sp["error"] = str(e)
                return f"Error: {e}. Use plain arithmetic on numbers."

    covered = ", ".join(c.name for c in catalog.companies if c.ticker in tickers)
    return {
        "search_filings": StructuredTool.from_function(
            search_filings, name="search_filings", args_schema=SearchArgs,
            description=f"Search the 10-K filings ({covered}) for passages and tables. Returns numbered passages [n] "
                        "to cite. Use one company per call."),
        "search_tables": StructuredTool.from_function(
            search_tables, name="search_tables", args_schema=SearchArgs,
            description="Like search_filings but returns TABLES only (income statements, balance sheets, cash flows, "
                        "segment tables). Use it for exact reported figures, e.g. when prose only gives a rounded or "
                        "differently defined number (net vs gross, segment vs total)."),
        "company_relations": StructuredTool.from_function(
            company_relations, name="company_relations", args_schema=RelationArgs,
            description="Look up relationships the filings name between the covered companies and other organizations "
                        "(competitors, suppliers, customers, partners, investments), across ALL filings at once. "
                        "Use it for 'which companies ...' questions; every edge comes with its source passage [n]."),
        "calculate": StructuredTool.from_function(
            calculate, name="calculate", args_schema=CalcArgs,
            description="Compute arithmetic exactly (growth %, differences, ratios). Always use it instead of doing "
                        "math yourself."),
    }
