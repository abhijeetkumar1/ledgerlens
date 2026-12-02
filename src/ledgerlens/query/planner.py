"""Question -> retrieval plan: route, companies, and one sub-question per company and fact, each with its filings.

    question ─► analyze (ONE structured LLM call: route + self-query + decomposition) ─► policy (code) ─► Plan

The LLM proposes, code enforces what shouldn't be a judgment call (rag-mastery Phase 3-4, each rule measured):
  1. a covered company is named -> never refuse as out_of_scope / unsupported_company
  2. every named company gets a sub-question (the model sometimes drops one)
  3. explicit years -> filings computed in code: year X is in the FY X filing AND in FY X+1's comparative column
  4. deterministic vocabulary expansion per company ("revenue" -> + "net sales" for Amazon)

LLM_PROVIDER=stub: rule_plan() (aliases + the same year and vocabulary rules, no LLM).
The prompt text below is rag-mastery's v3 prompt verbatim: its recorded outputs replay from the cache only if every
byte matches (with the same date, catalog and model).
"""
import copy
import re
from dataclasses import dataclass, field
from datetime import date

from ledgerlens.llm import LLM, Usage
from ledgerlens.query.companies import Catalog

PROMPT_VERSION = "v3"
ROUTES = ["answer", "unsupported_company", "investment_advice", "out_of_scope"]

# Domain vocabulary: how 10-K filings phrase what users ask casually.
VOCAB = """10-K vocabulary hints:
- revenue: Amazon and Apple say "net sales" / "total net sales"; Microsoft and NVIDIA say "revenue"; Tesla says "total revenues"
- buybacks: "repurchased shares", "share repurchase program"
- workforce / headcount / staff: "employees", "full-time and part-time employees"
- profit: "operating income", "net income"; margin: "gross margin"
- capex: "purchases of property and equipment", "capital expenditures"
- growth: "increased X% compared to prior year", "year-over-year percentage growth" """

RULES = """
Scope: 10-K filings cover business and products, strategy, competition, risks (including dependence on key people
such as the CEO), acquisitions, legal proceedings, employees, and financial results. Questions on ANY of these for a
listed company are "answer". Use "out_of_scope" only for questions unrelated to company filings (general knowledge,
product support or how-to, creative writing).
Sub-question wording: translate the user's casual terms into the hints' 10-K terms for THAT company (workforce ->
employees; Amazon revenue -> net sales), but never change WHICH metric is asked: deliveries stay deliveries."""

# Per-company vocabulary, APPENDED to sub-questions so the original words stay searchable too
TICKER_TERMS = {
    "AMZN": [(r"\brevenues?\b", "net sales")],
    "AAPL": [(r"\brevenues?\b", "net sales")],
    "TSLA": [(r"\brevenues?\b", "total revenues")],
}
GENERIC_TERMS = [
    (r"\b(workforce|headcount|staff)\b", "employees"),
    (r"\bbuybacks?\b", "share repurchases"),
    (r"\b(capex|capital expenditures?)\b", "purchases of property and equipment"),
]
ADVICE = re.compile(r"\b(should i|is it a good (time|idea) to)\s+(buy|sell|invest|hold)|\bprice target\b|"
                    r"\b(buy|sell) (the )?stock\b|\bgood investment\b", re.IGNORECASE)


def expand_terms(text: str, ticker: str | None) -> str:
    extra = [term for pat, term in GENERIC_TERMS + TICKER_TERMS.get(ticker or "", [])
             if re.search(pat, text, re.IGNORECASE) and term.lower() not in text.lower()]
    return f"{text} ({', '.join(extra)})" if extra else text


@dataclass
class Plan:
    route: str
    companies: list[str]
    unsupported_companies: list[str]
    sub_questions: list[dict]  # {"question", "ticker" (None = any), "filing_years" ([] = any)}
    reason: str = ""
    overrides: list[str] = field(default_factory=list)  # every policy rule that fired
    usage: Usage | None = None
    planner: str = "llm"  # llm | rules


def schema(catalog: Catalog) -> dict:
    """Field order matters: the model writes reason -> companies -> route, so the route can use the reasoning
    (generation is left to right: a decision can't use reasoning written after it)."""
    tickers = catalog.tickers
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "companies": {"type": "array", "items": {"type": "string", "enum": tickers}},
            "unsupported_companies": {"type": "array", "items": {"type": "string"}},
            "route": {"type": "string", "enum": ROUTES},
            "sub_questions": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "ticker": {"type": ["string", "null"], "enum": [*tickers, None]},
                    "filing_years": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["question", "ticker", "filing_years"], "additionalProperties": False}},
        },
        "required": ["route", "reason", "companies", "unsupported_companies", "sub_questions"],
        "additionalProperties": False,
    }


def system_prompt(catalog: Catalog, today: date) -> str:
    # "latest" is computed here, not left to the model: a prompt change once flipped MSFT's latest to FY2025
    coverage = "\n".join(f"- {c.ticker} ({c.name}): 10-K filings for fiscal years {list(c.years)} "
                         f"(latest: FY{c.years[-1]})" for c in catalog.companies)
    # Today's date grounds relative time ("last year", "latest"): the model can't know it otherwise
    return f"""You plan retrieval for a question-answering system over SEC 10-K filings. Today is {today:%Y-%m-%d}.
Indexed filings (nothing else is available):
{coverage}

Return:
- route:
  "answer" if the question can be answered from these filings;
  "unsupported_company" ONLY if it asks about a company NOT in the list (put its name in unsupported_companies).
    A listed company with a year that has no filing of its own is still "answer": use the next filing, which reports it;
  "investment_advice" if it asks for a recommendation (buy/sell/hold, price targets, "should I invest");
  "out_of_scope" if it is not about these companies' filings at all.
- companies: tickers of the listed companies the question is about. Resolve descriptions ("the iPhone maker" = AAPL).
- sub_questions (only when route is "answer"): ONE per company and per distinct fact needed. Each is a standalone
  search query naming the company, in THAT company's 10-K vocabulary (see hints: Amazon "net sales", Microsoft
  "revenue"). Keep the period the user asked about in the question text (e.g. "fiscal 2023"), even when you search
  a later filing. ticker = that company.
  filing_years = which filings to search: a 10-K for fiscal year X reports figures for X, X-1 and X-2, so a question
  about fiscal year X is best answered by the FY X filing, or by FY X+1 if FY X is not indexed. "Latest fiscal year"
  = that company's newest filing. "Last year" = the most recent fiscal year that has ended, per company.
  Use [] when the question doesn't depend on a year.
{RULES}
{VOCAB}"""


class Planner:
    def __init__(self, catalog: Catalog, llm: LLM, today: date | None = None):
        """today: pin the date in the prompt (replaying a recorded run); None = the actual date at each call."""
        if not catalog.companies:
            raise SystemExit("nothing is indexed: run `ledgerlens ingest TICKER ...` first")
        self.catalog, self.llm, self.today = catalog, llm, today

    def analyze(self, question: str) -> tuple[dict, Usage]:
        messages = [{"role": "system", "content": system_prompt(self.catalog, self.today or date.today())},
                    {"role": "user", "content": question}]
        return self.llm.chat_json(messages, schema(self.catalog), name="analyze")

    def plan(self, question: str) -> Plan:
        if self.llm.stub:
            return rule_plan(question, self.catalog)
        a, usage = self.analyze(question)
        a = copy.deepcopy(a)  # never mutate a cached object
        overrides = []
        companies = list(dict.fromkeys(a["companies"] + self.catalog.mentioned(question)))

        # 1. a covered company is named -> never refuse. ("...Activision Blizzard's senior notes, as referenced in
        #    Microsoft's 10-K" was refused as an uncovered company, although it asks about Microsoft's filing.)
        if companies and a["route"] in ("out_of_scope", "unsupported_company"):
            overrides.append(f"route {a['route']} -> answer: covered company named ({', '.join(companies)})")
            a["route"] = "answer"
        subs = a["sub_questions"]
        if a["route"] == "answer":
            # 2. every named company gets a sub-question
            have = {s["ticker"] for s in subs}
            for t in companies:
                if t not in have:
                    subs.append({"question": question, "ticker": t, "filing_years": []})
                    overrides.append(f"added sub-question for {t}")
            if not subs:
                subs.append({"question": question, "ticker": None, "filing_years": []})
            # 3. explicit years -> filings, in code (the LLM sent "fiscal year 2024" to the FY2025 filing only, missing
            #    facts stated only in the FY2024 10-K). The LLM's choice stays when no such filing is indexed.
            for s in subs:
                want = self.catalog.filing_years(s["ticker"], s["question"])
                if want and want != sorted(s["filing_years"]):
                    overrides.append(f"filings {s['ticker']}: {s['filing_years']} -> {want}")
                    s["filing_years"] = want
            # 4. vocabulary expansion
            for s in subs:
                new = expand_terms(s["question"], s["ticker"])
                if new != s["question"]:
                    overrides.append(f"vocab: {s['ticker']}: + {new[len(s['question']):].strip()}")
                    s["question"] = new
        return Plan(a["route"], companies, a["unsupported_companies"], subs, a["reason"], overrides, usage)


def rule_plan(question: str, catalog: Catalog) -> Plan:
    """No-LLM planner: one sub-question per named company with the same year and vocabulary rules. It never routes
    out_of_scope or unsupported_company (it can't tell): those reach retrieval and the generator."""
    if ADVICE.search(question):
        return Plan("investment_advice", [], [], [], "rule: investment advice", ["rule_plan"], planner="rules")
    tickers = catalog.mentioned(question)
    subs = [{"question": expand_terms(f"{catalog.by_ticker[t].name}: {question}" if len(tickers) > 1 else question, t),
             "ticker": t, "filing_years": catalog.filing_years(t, question)} for t in tickers]
    subs = subs or [{"question": question, "ticker": None, "filing_years": []}]
    return Plan("answer", tickers, [], subs, "rule: named companies", ["rule_plan"], planner="rules")
