"""Relevance labels for a chunk set, derived from the golden items (the golden sets were labelled on rag-mastery's
Phase 1 chunk ids, which mean nothing in another chunking). Applied to each chunk's BODY (the filing text, without
the contextual header):
  answerable  grade 2: the evidence quote is in the chunk, in the source filing; grade 1: in the other year's filing,
              or (numeric answers) the chunk contains all of the answer's distinctive figures
  comparison  the hand-verified regex per company (eval/comparisons.json)
A question whose evidence quote is split across two chunks gets only number-based labels, or none: the eval reports
how many, because a chunking that "loses" labels would otherwise look worse (or better).
"""
import json
import re
from functools import cache

from ledgerlens import config

# a number not glued to letters or hyphens (skips "FY2025", "10-K", "E-4471"); optional $, thousands commas, decimals, %
NUM_RE = re.compile(r"(?<![\w.\-])\$?\d[\d,]*(?:\.\d+)?%?(?![\w\-])")


def norm_number(num: str) -> str:
    """'$416,161' -> '416161', '6.40%' -> '6.4'."""
    s = num.lstrip("$").rstrip("%").replace(",", "")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def extract_numbers(text: str, skip_trivial: bool = True) -> set[str]:
    """skip_trivial drops years and bare single digits (for ANSWERS; sources keep every number)."""
    out = set()
    for m in NUM_RE.finditer(text):
        raw = m.group().rstrip(",")
        n = norm_number(raw)
        is_year = len(n) == 4 and n.isdigit() and 1900 <= int(n) <= 2100 and "," not in raw
        is_tiny = n.isdigit() and len(n) == 1 and not raw.endswith("%")
        if n and not (skip_trivial and (is_year or is_tiny)):
            out.add(n)
    return out


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def distinctive(numbers: set[str]) -> set[str]:
    """Figures specific enough to identify a fact: ≥ 4 significant digits (416161; 5.1 is too generic)."""
    return {n for n in numbers if len(n.replace(".", "").lstrip("0")) >= 4}


def relevant_for(rows: list[dict], ticker: str, pattern: str, source_fy: int | None, literal: bool) -> dict[str, int]:
    rel = {}
    for r in rows:
        if r["ticker"] != ticker:
            continue
        hit = (pattern in norm_ws(r["body"])) if literal else re.search(pattern, r["body"], re.IGNORECASE)
        if hit:
            rel[r["id"]] = 2 if source_fy is None or r["fiscal_year"] == source_fy else 1
    return rel


def answer_bearing(rows: list[dict], ticker: str, numbers: set[str]) -> set[str]:
    if not numbers:
        return set()
    return {r["id"] for r in rows if r["ticker"] == ticker and numbers <= extract_numbers(r["body"], skip_trivial=False)}


@cache
def comparison_patterns() -> dict[str, dict[str, dict]]:
    return json.loads((config.EVAL_DIR / "comparisons.json").read_text())


def relabel(item: dict, rows: list[dict]) -> dict[str, int]:
    if item["type"] == "comparison":
        rel = {}
        for t, p in comparison_patterns()[item["question"]].items():
            rel.update({k: v for k, v in relevant_for(rows, t, p["pattern"], None, literal=False).items()
                        if k.startswith(p["prefix"])})
        return rel
    if item["expected"] != "answer":
        return {}
    ticker = item["tickers"][0]
    source_fy = int(re.search(r"_FY(\d{4})_", item["source_chunk"]).group(1))
    rel = {}
    if item["type"] == "numeric":
        nums = distinctive(extract_numbers(item["answer"]))
        rel.update({i: 1 for i in answer_bearing(rows, ticker, nums)})
    rel.update(relevant_for(rows, ticker, norm_ws(item["evidence"]), source_fy, literal=True))
    return rel


def relabel_by_ticker(item: dict, rows: list[dict]) -> dict[str, list[str]]:
    """Comparison questions: relevant chunk ids per company (for entity coverage)."""
    return {t: [k for k in relevant_for(rows, t, p["pattern"], None, literal=False) if k.startswith(p["prefix"])]
            for t, p in comparison_patterns()[item["question"]].items()}
