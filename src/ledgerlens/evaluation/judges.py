"""LLM judges for end-to-end answers, plus a deterministic number check. Prompts are rag-mastery's verbatim (its
recorded gpt-4.1 verdicts replay from the cache only if every byte matches).

  judge_correctness     answer vs the golden reference: correct | partially_correct | incorrect | refused
  judge_faithfulness    claim by claim against the passages the generator saw. The judge EXTRACTS per-attribute
                        booleans (value, entity, metric, period, unit) and CODE decides the verdict: a v1 judge once
                        explained a metric mismatch and still returned "supported"; a rubric of booleans can't be argued away.
"""
import re

from ledgerlens.evaluation.labels import norm_number
from ledgerlens.guardrails.output import CITE_RE
from ledgerlens.llm import LLM, Usage


def source_line(h: dict) -> str:
    """A passage as the faithfulness judge sees it: with the source line the generator saw."""
    m = h["meta"]
    return f"{m['ticker']} 10-K FY{m['fiscal_year']}, {m['item']}: {m['section']}\n{h['text']}"


def cited_passages(text: str, hits: list[dict]) -> list[str]:
    """The passages an answer cites (all of them if it cites none), for the faithfulness judge."""
    cited = sorted({int(n) for n in CITE_RE.findall(text) if 1 <= int(n) <= len(hits)})
    return [source_line(h) for h in ([hits[n - 1] for n in cited] or hits)]


def number_matches(ref: str, answer: str) -> bool:
    """Does the answer state the reference number, allowing millions→billions and rounding?
    ref "416,161" (millions) matches "416,161", "$416.2 billion"; ref "18.0" (%) matches "18%"."""
    r = float(norm_number(ref))
    for m in re.finditer(r"(\$?\d[\d,]*(?:\.\d+)?)\s*(billion|million|%)?", CITE_RE.sub(" ", answer), re.IGNORECASE):
        raw, unit = norm_number(m.group(1)), (m.group(2) or "").lower()
        x = float(raw)
        dec = len(raw.split(".")[1]) if "." in raw else 0
        tol = 0.5 * 10 ** -dec
        if abs(x - r) <= max(tol, 1e-9) or (unit == "billion" and abs(x - r / 1000) <= tol + 1e-9):
            return True
    return False


CORRECTNESS_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "verdict": {"type": "string", "enum": ["correct", "partially_correct", "incorrect", "refused"]},
    },
    "required": ["reasoning", "verdict"], "additionalProperties": False,
}
CORRECTNESS_SYSTEM = """You grade answers from a question-answering system over SEC 10-K filings against a reference answer.
- "correct": states the same facts as the reference (same numbers up to rounding/unit conversion, same entity,
  same period, same metric). Extra correct detail is fine.
- "partially_correct": part of the reference is right and part is missing or wrong (e.g. one of two companies).
- "incorrect": contradicts the reference, or gives a number for a different metric, entity or period
  (e.g. a segment's figure instead of the company total, guidance instead of actuals, a net figure instead of gross).
- "refused": says it doesn't know / can't answer.
Think step by step in "reasoning", then give the verdict."""


def judge_correctness(llm: LLM, question: str, reference: str, answer: str) -> tuple[dict, Usage]:
    """Reasoning is generated BEFORE the verdict (schema order)."""
    user = f"Question: {question}\n\nReference answer: {reference}\n\nAnswer to grade: {answer}"
    return llm.chat_json([{"role": "system", "content": CORRECTNESS_SYSTEM}, {"role": "user", "content": user}],
                         CORRECTNESS_SCHEMA, name="correctness")


ATTRS = ["value_matches", "entity_matches", "metric_matches", "period_matches", "unit_matches"]
FAITHFULNESS_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "claim": {"type": "string"},
                "quote": {"type": "string"},
                **{a: {"type": "boolean"} for a in ATTRS},
                "contradicted": {"type": "boolean"},
            },
            "required": ["claim", "quote", *ATTRS, "contradicted"], "additionalProperties": False}},
    },
    "required": ["claims"], "additionalProperties": False,
}
FAITHFULNESS_SYSTEM = """You check an answer against numbered source passages from SEC 10-K filings.
Split the answer into atomic factual claims. For each claim copy the most relevant passage text into "quote"
(exact words; "" if nothing relevant), then answer each question strictly FROM THE PASSAGES ALONE:
- value_matches: the passage states this value (a correct unit conversion or arithmetic from passage numbers counts)
- entity_matches: the passage's figure is for the same entity (the company, not a segment or product line,
  unless the claim names that segment)
- metric_matches: the same metric, with every qualifier ("net of ...", "non-GAAP", "segment", guidance vs actual)
- period_matches: the passage itself shows the value belongs to the claimed period (a column header, a date, or
  "fiscal year X" in the passage). If the passage doesn't show which period a number belongs to: false.
- unit_matches: same unit and scale (millions vs billions, % vs points)
- contradicted: a passage states something incompatible with the claim
For a qualitative claim, judge the attributes that apply and set the others to true."""
# v3 (judges other than the recorded gpt-4.1): the mini judges read period_matches literally and failed statements
# whose period only the source line shows ("Ernst & Young audited the FY2025 statements", from the FY2025 10-K).
# The source line was added to the judge's input in rag-mastery Phase 5 precisely so the period can be checked.
FAITHFULNESS_RULE_V3 = """
Each passage starts with its source line ("AMZN 10-K FY2025, Item 8: ..."): what a 10-K states holds for that filing's
fiscal year unless the passage dates it otherwise, so the source line shows the period for period_matches."""
FAITHFULNESS_PROMPTS = {"v2": FAITHFULNESS_SYSTEM, "v3": FAITHFULNESS_SYSTEM + FAITHFULNESS_RULE_V3}


def judge_faithfulness(llm: LLM, answer: str, passages: list[str], prompt: str = "v3") -> tuple[dict, Usage]:
    """prompt "v2" = rag-mastery's (its recorded gpt-4.1 verdicts replay with it), "v3" = + the source-line rule."""
    ctx = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    out, usage = llm.chat_json([{"role": "system", "content": FAITHFULNESS_PROMPTS[prompt]},
                                {"role": "user", "content": f"Passages:\n\n{ctx}\n\nAnswer to check:\n{answer}"}],
                               FAITHFULNESS_SCHEMA, name="faithfulness_v2")
    claims = []
    for c in out["claims"]:  # the verdict is computed, not generated
        failed = [a for a in ATTRS if not c[a]]
        verdict = "contradicted" if c["contradicted"] else ("unsupported" if failed else "supported")
        claims.append({**c, "verdict": verdict, "failed": failed})
    return {"claims": claims}, usage


def faithfulness_score(result: dict) -> float:
    claims = result["claims"]
    return sum(c["verdict"] == "supported" for c in claims) / len(claims) if claims else 1.0
