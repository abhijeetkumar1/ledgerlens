"""Catalog and planner: company resolution, the year->filings rule, and every policy override. Fake LLM, no network."""
import copy
from datetime import date

import pytest

from ledgerlens.llm import Usage
from ledgerlens.query.companies import Catalog, short_name
from ledgerlens.query.planner import Planner, expand_terms, rule_plan, schema, system_prompt
from ledgerlens.workspace import Workspace


@pytest.fixture
def catalog(tmp_path):
    ws = Workspace(tmp_path)
    reg = {}
    for i, (t, fy, name) in enumerate([("GOOGL", 2025, "Alphabet Inc."), ("AMZN", 2025, "AMAZON COM INC"),
                                       ("AMZN", 2024, "AMAZON COM INC"), ("MSFT", 2026, "MICROSOFT CORP"),
                                       ("MSFT", 2025, "MICROSOFT CORP")]):
        reg[str(i)] = {"ticker": t, "fiscal_year": fy, "company": name}
    ws.save_registry(reg)
    return Catalog.from_workspace(ws)


class FakeLLM:
    stub = False

    def __init__(self, out: dict):
        self.out, self.calls = out, []

    def chat_json(self, messages, schema, name="result"):
        self.calls.append(messages)
        return self.out, Usage("fake", cached=True)


def analysis(route="answer", companies=(), subs=()):
    return {"reason": "r", "companies": list(companies), "unsupported_companies": [], "route": route,
            "sub_questions": [{"question": q, "ticker": t, "filing_years": ys} for q, t, ys in subs]}


def test_short_names():
    assert short_name("Alphabet Inc.", "GOOGL") == "Alphabet"
    assert short_name("MICROSOFT CORP", "MSFT") == "Microsoft"
    assert short_name("Amazon.com, Inc.", "AMZN") == "Amazon"
    assert short_name("", "XYZ") == "XYZ"


def test_edgar_state_suffixes_are_dropped():
    assert short_name("Costco Wholesale Corp /New", "COST") == "Costco Wholesale"
    assert short_name("QUALCOMM INC/DE", "QCOM") == "Qualcomm"


def test_tickers_that_are_words_match_only_in_capitals(tmp_path):
    ws = Workspace(tmp_path)
    ws.save_registry({str(i): {"ticker": t, "fiscal_year": 2025, "company": n} for i, (t, n) in enumerate(
        [("COST", "Costco Wholesale Corp /New"), ("CAT", "CATERPILLAR INC"), ("F", "Ford Motor Co"),
         ("MCD", "MCDONALDS CORP")])})
    cat = Catalog.from_workspace(ws)
    assert cat.mentioned("Why did Apple's cost of sales rise? The cat sat on Form F-1.") == []
    assert cat.mentioned("Compare COST and CAT margins") == ["CAT", "COST"]
    assert cat.mentioned("What were Ford's and McDonald's revenues? And Costco's?") == ["COST", "F", "MCD"]


def test_catalog_order_names_and_years(catalog):
    # the rag-mastery companies first, in their prompt order; others after, alphabetically
    assert catalog.tickers == ["MSFT", "AMZN", "GOOGL"]
    assert catalog.names() == "Microsoft, Amazon, Alphabet"
    assert catalog.by_ticker["AMZN"].years == (2024, 2025)


def test_mentioned_uses_aliases_and_ticker(catalog):
    assert catalog.mentioned("Compare AWS and Azure growth") == ["MSFT", "AMZN"]
    assert catalog.mentioned("What did googl say about Alphabet's capex?") == ["GOOGL"]
    assert catalog.mentioned("awsome results") == []  # whole words only


def test_year_x_is_in_the_fy_x_and_fy_x_plus_1_filings(catalog):
    assert catalog.filing_years("AMZN", "net sales in 2024") == [2024, 2025]
    assert catalog.filing_years("AMZN", "net sales in 2025") == [2025]  # FY2026 not indexed
    assert catalog.filing_years("AMZN", "net sales in 2019") == []
    assert catalog.filing_years(None, "in 2024") == []


def test_prompt_and_schema_come_from_the_catalog(catalog):
    p = system_prompt(catalog, date(2026, 10, 1))
    assert "Today is 2026-10-01." in p
    assert "- AMZN (Amazon): 10-K filings for fiscal years [2024, 2025] (latest: FY2025)" in p
    s = schema(catalog)
    assert s["properties"]["companies"]["items"]["enum"] == ["MSFT", "AMZN", "GOOGL"]
    assert list(s["properties"])[:4] == ["reason", "companies", "unsupported_companies", "route"]


def test_named_company_is_never_refused(catalog):
    llm = FakeLLM(analysis("out_of_scope"))
    p = Planner(catalog, llm, today=date(2026, 10, 1)).plan("What does Amazon say about weather?")
    assert p.route == "answer" and p.companies == ["AMZN"]
    assert p.sub_questions[0]["ticker"] == "AMZN"
    assert any("route out_of_scope -> answer" in o for o in p.overrides)


def test_dropped_company_gets_a_sub_question_and_years_and_vocab_are_enforced(catalog):
    out = analysis(companies=["MSFT"], subs=[("Microsoft revenue in fiscal 2025", "MSFT", [2026])])
    p = Planner(catalog, FakeLLM(out)).plan("Microsoft vs Amazon revenue in fiscal 2025")
    assert [s["ticker"] for s in p.sub_questions] == ["MSFT", "AMZN"]
    assert p.sub_questions[0]["filing_years"] == [2025, 2026]
    assert p.sub_questions[1]["filing_years"] == [2025]
    assert p.sub_questions[1]["question"].endswith("(net sales)")  # Amazon says "net sales"
    assert "added sub-question for AMZN" in p.overrides


def test_cached_analysis_is_not_mutated(catalog):
    out = analysis(companies=["AMZN"], subs=[("Amazon revenue", "AMZN", [])])
    frozen = copy.deepcopy(out)
    Planner(catalog, FakeLLM(out)).plan("Amazon revenue")
    assert out == frozen


def test_unsupported_company_without_a_covered_one_is_refused(catalog):
    p = Planner(catalog, FakeLLM({**analysis("unsupported_company"), "unsupported_companies": ["Netflix"]})).plan(
        "What was Netflix's revenue?")
    assert p.route == "unsupported_company" and p.unsupported_companies == ["Netflix"]


def test_expand_terms_appends_not_replaces():
    assert expand_terms("Amazon revenue", "AMZN") == "Amazon revenue (net sales)"
    assert expand_terms("Amazon net sales and revenue", "AMZN") == "Amazon net sales and revenue"
    assert expand_terms("Apple headcount", "AAPL") == "Apple headcount (employees)"


def test_rule_plan(catalog):
    assert rule_plan("Should I buy Amazon stock?", catalog).route == "investment_advice"
    p = rule_plan("Microsoft and Amazon revenue in 2025", catalog)
    assert [(s["ticker"], s["filing_years"]) for s in p.sub_questions] == [("MSFT", [2025, 2026]), ("AMZN", [2025])]
    assert p.sub_questions[0]["question"].startswith("Microsoft: ") and p.planner == "rules"
    assert rule_plan("What is a 10-K?", catalog).sub_questions == [
        {"question": "What is a 10-K?", "ticker": None, "filing_years": []}]


def test_the_stub_planner_is_rule_based(catalog):
    class Stub(FakeLLM):
        stub = True
    p = Planner(catalog, Stub({})).plan("Amazon revenue")
    assert p.planner == "rules" and p.companies == ["AMZN"]
