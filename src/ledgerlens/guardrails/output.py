"""Output guardrails: cheap, deterministic checks on a generated answer before it reaches the user.

  check_citations          every [n] must point at a passage that was actually in the prompt
  check_numeric_grounding  every number in the answer must appear in a cited passage
                           (for financial Q&A, a hallucinated number is the most damaging failure)
  explain_derived          tolerant mode: a number DERIVED from cited figures (unit conversion, growth %, difference)
                           is reported as derived instead of ungrounded
  explain_computed         tolerant mode: a number the agent's calculate tool returned, from operands that all appear
                           in the cited passages, is reported as derived too

Rule-based on purpose: no LLM call, milliseconds, fully explainable. Their limit is precision (a correctly derived
number the rules can't reconstruct is still flagged), so the policy is "warn", not "block".
"""
import re

from ledgerlens.answer.prompt import is_refusal

CITE_RE = re.compile(r"\[(\d+)\]")
# a number not glued to letters or hyphens (skips "FY2025", "10-K", "E-4471"); optional $, thousands commas, decimals, %
NUM_RE = re.compile(r"(?<![\w.\-])\$?\d[\d,]*(?:\.\d+)?%?(?![\w\-])")
LIST_MARKER_RE = re.compile(r"(?m)^[ \t]*\d+[.)](?=[ \t])")  # "10. Broadcom": a list position, not a figure
CALC_CONSTANTS = {"1", "100", "1000", "1000000"}  # in "(a / b - 1) * 100" or "/ 1000": not figures to look up


def _norm(num: str) -> str:
    """'$416,161' -> '416161', '6.40%' -> '6.4'. Comparable across answer and passages."""
    s = num.lstrip("$").rstrip("%").replace(",", "")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def extract_numbers(text: str, skip_trivial: bool = True) -> set[str]:
    """skip_trivial drops years and bare single digits. Use it on ANSWERS only: sources must keep every number,
    e.g. the table cell "| 6 |" is the evidence for an answer's "6%"."""
    out = set()
    for m in NUM_RE.finditer(text):
        raw = m.group().rstrip(",")
        n = _norm(raw)
        is_year = len(n) == 4 and n.isdigit() and 1900 <= int(n) <= 2100 and "," not in raw
        is_tiny = n.isdigit() and len(n) == 1 and not raw.endswith("%")  # "1", "2" are rarely facts
        if n and not (skip_trivial and (is_year or is_tiny)):
            out.add(n)
    return out


def check_citations(answer: str, k: int) -> dict:
    cited = sorted({int(n) for n in CITE_RE.findall(answer)})
    return {
        "cited": cited,
        "invalid_citations": [n for n in cited if not 1 <= n <= k],  # e.g. [7] when only 6 passages
        "uncited_answer": not cited and not is_refusal(answer),       # made claims, cited nothing
    }


def check_numeric_grounding(answer: str, passages: list[str]) -> list[str]:
    """Numbers in the answer (citations stripped) that appear in none of the given passages."""
    in_answer = extract_numbers(LIST_MARKER_RE.sub(" ", CITE_RE.sub(" ", answer)))
    in_sources = set().union(*(extract_numbers(p, skip_trivial=False) for p in passages)) if passages else set()
    return sorted(in_answer - in_sources, key=lambda x: (len(x), x))


def explain_derived(answer: str, numbers: list[str], passages: list[str], rel_tol: float = 0.002) -> dict[str, str]:
    """For numbers not found verbatim: can they be DERIVED from the passage numbers?
      "716.9 billion"  ≈ 716,924 (millions) / 1000                   unit conversion, needs "billion" in the answer
      "12.4%"          ≈ (716,924 / 637,959 − 1) · 100               growth, needs "%", both numbers on ONE line
      "50.1 billion"   ≈ (331,839 − 281,724) / 1000                  difference, needs "billion", ONE line
    A bare number with no unit must match verbatim. Returns {number: how it was derived}.

    Why so strict: a first version allowed any unit and any pair of source numbers (~10,000 pairs), and a tamper
    test showed it accepted WRONG numbers (15.3% and $736.9B passed). Requiring the unit AND a single table row
    (where growth is actually computed) removes most coincidences."""
    units = {}
    for m in re.finditer(r"(\$?\d[\d,]*(?:\.\d+)?)\s*(%|percent|billion|million)?", CITE_RE.sub(" ", answer), re.IGNORECASE):
        units.setdefault(_norm(m.group(1)), (m.group(2) or "").lower())
    lines = [[float(n) for n in extract_numbers(line, skip_trivial=False) if float(n)]
             for p in passages for line in p.split("\n")]
    everything = sorted({y for line in lines for y in line})
    out = {}
    for raw in numbers:
        x, unit = float(raw), units.get(raw, "")
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tol = max(rel_tol * abs(x), 0.5 * 10 ** -decimals)  # tolerate the answer's own rounding
        if unit == "billion":
            y = next((y for y in everything if abs(y / 1000 - x) <= tol), None)
            if y is not None:
                out[raw] = f"{y:g} million = {x:g} billion"
                continue
        for line in lines:
            pairs = [(a, b) for a in line for b in line if a != b]
            if unit in ("%", "percent"):
                hit = next(((a, b) for a, b in pairs if abs((a / b - 1) * 100 - x) <= tol), None)
                how = hit and f"growth ({hit[0]:g} / {hit[1]:g} − 1) · 100"
            elif unit == "billion":
                hit = next(((a, b) for a, b in pairs if a > b and abs((a - b) / 1000 - x) <= tol), None)
                how = hit and f"difference ({hit[0]:g} − {hit[1]:g}) / 1000"
            else:
                hit = how = None
            if hit:
                out[raw] = how
                break
    return out


def explain_computed(answer: str, numbers: list[str], sources: list[str],
                     computed: list[tuple[str, float]]) -> dict[str, str]:
    """For numbers still not found: did the agent's calculate tool return them (exactly, or rounded, or in billions
    when the answer says "billion")? Only from a calculation whose operands ALL appear in the cited passages, so a
    number computed from invented inputs, or a tampered result, stays ungrounded. Returns {number: how}."""
    in_sources = set().union(*(extract_numbers(p, skip_trivial=False) for p in sources)) if sources else set()
    grounded = [(expr, v) for expr, v in computed
                if extract_numbers(expr, skip_trivial=False) - CALC_CONSTANTS <= in_sources]
    units = {}
    for m in re.finditer(r"(\$?\d[\d,]*(?:\.\d+)?)\s*(billion)?", CITE_RE.sub(" ", answer), re.IGNORECASE):
        units.setdefault(_norm(m.group(1)), (m.group(2) or "").lower())
    out = {}
    for raw in numbers:
        x = float(raw)
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tol = 0.5 * 10 ** -decimals  # the answer's own rounding of the tool's result
        for expr, v in grounded:
            if abs(v - x) <= tol or (units.get(raw) == "billion" and abs(v / 1000 - x) <= tol):
                out[raw] = f"calculate: {expr} = {v:g}"
                break
    return out


def check_answer(answer: str, passages: list[str], tolerant: bool = True,
                 computed: list[tuple[str, float]] | None = None) -> dict:
    """All output checks. `passages`: the texts in the prompt, in order. Numbers are verified against what the
    answer CITED; if it cited nothing, against everything retrieved. `computed`: the agent's calculate calls,
    (expression, result)."""
    report = {"refused": is_refusal(answer), **check_citations(answer, len(passages))}
    valid = [n for n in report["cited"] if 1 <= n <= len(passages)]
    sources = [passages[n - 1] for n in valid] or passages
    report["ungrounded_numbers"] = [] if report["refused"] else check_numeric_grounding(answer, sources)
    if tolerant and report["ungrounded_numbers"]:
        report["derived_numbers"] = explain_derived(answer, report["ungrounded_numbers"], sources)
        report["ungrounded_numbers"] = [n for n in report["ungrounded_numbers"] if n not in report["derived_numbers"]]
        if computed and report["ungrounded_numbers"]:
            report["derived_numbers"].update(explain_computed(answer, report["ungrounded_numbers"], sources, computed))
            report["ungrounded_numbers"] = [n for n in report["ungrounded_numbers"]
                                            if n not in report["derived_numbers"]]
    report["passed"] = not (report["invalid_citations"] or report["uncited_answer"] or report["ungrounded_numbers"])
    return report
