"""Contextual chunk headers: every chunk says WHERE it comes from, inside the text that is embedded, BM25-indexed
and shown to the LLM. "Total gross margin | 18.0 | 17.9 | 18.2" is ambiguous alone: whose margin? which filing?
Metadata helps filtering, but metadata is not in the vector and not in the prompt.

Deterministic (built from metadata): free, instant, can't hallucinate. In rag-mastery it was the single biggest
retrieval gain (nDCG@6 +0.16 without the planner) and beat an LLM-written context per chunk.
"""
from datetime import date

# Display names for the five companies of the rag-mastery evaluation. The header is embedded, so changing these
# changes every vector of those filings (and the eval baseline). Other tickers use the filer's name from EDGAR.
KNOWN_NAMES = {"AAPL": "Apple Inc.", "MSFT": "Microsoft Corporation", "NVDA": "NVIDIA Corporation",
               "TSLA": "Tesla, Inc.", "AMZN": "Amazon.com, Inc."}
# Standard 10-K item names (Form 10-K General Instructions). Filers' own titles vary in case and wording.
ITEM_NAMES = {
    "Cover": "Cover page", "Item 1": "Business", "Item 1A": "Risk Factors", "Item 1B": "Unresolved Staff Comments",
    "Item 1C": "Cybersecurity", "Item 2": "Properties", "Item 3": "Legal Proceedings", "Item 4": "Mine Safety Disclosures",
    "Item 5": "Market for Common Equity and Stockholder Matters", "Item 6": "Reserved",
    "Item 7": "Management's Discussion and Analysis (MD&A)", "Item 7A": "Market Risk Disclosures",
    "Item 8": "Financial Statements and Supplementary Data", "Item 9": "Changes in and Disagreements with Accountants",
    "Item 9A": "Controls and Procedures", "Item 9B": "Other Information", "Item 9C": "Foreign Jurisdiction Disclosure",
    "Item 10": "Directors, Executive Officers and Corporate Governance", "Item 11": "Executive Compensation",
    "Item 12": "Security Ownership", "Item 13": "Certain Relationships and Related Transactions",
    "Item 14": "Principal Accountant Fees and Services", "Item 15": "Exhibits and Financial Statement Schedules",
    "Item 16": "Form 10-K Summary",
}


def company_name(ticker: str, edgar_name: str = "") -> str:
    return KNOWN_NAMES.get(ticker) or edgar_name or ticker


def context_header(company: str, ticker: str, fiscal_year: int, period_end: str, item: str, caption: str = "") -> str:
    """e.g. "[Tesla, Inc. (TSLA) | Form 10-K, fiscal year 2025, ended December 31, 2025 | Item 7: Management's
    Discussion and Analysis (MD&A)]"."""
    end = date.fromisoformat(period_end)
    parts = [f"{company} ({ticker})",
             f"Form 10-K, fiscal year {fiscal_year}, ended {end:%B} {end.day}, {end.year}",
             f"{item}: {ITEM_NAMES.get(item, item)}" if item != "Cover" else "Cover page"]
    if caption:
        parts.append(f"Table: {caption[:150]}")
    return "[" + " | ".join(parts) + "]"
