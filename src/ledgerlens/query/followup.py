"""Follow-up questions -> standalone questions, before anything else sees them.

    question + last turns ─► needs a rewrite? ──no──► the question as asked (no LLM call)
                                   └─yes─► rewrite (ONE structured LLM call) ─► validate (code) ─► standalone question

Conversation memory is ONLY this step. The cache, planner, router, pipeline and agent all work on the standalone
question, as if the user had typed it: the answer is still written from passages retrieved for this question alone,
never from an earlier answer, and the exact cache stays keyed on a self-contained question. The client owns the
conversation and sends the last turns with each request (the API stores none).

The LLM resolves references; code decides what it may not do (a rewrite that fails a check is replaced by the rule
rewrite below: coarse, but it can't invent anything):
  1. no new company: every company in the rewrite is named in the follow-up or in the conversation
  2. no new year: likewise for every 20XX year
  3. no lost company: every company the follow-up names is still in the rewrite

Skipped (free) when there is no conversation, or when the question names a company and has no reference words
("it", "they", "same", "what about", "compared"...). LLM_PROVIDER=stub, or the LLM failing: rule_rewrite, which
appends the previous question as context ("<question> (follow-up to: <previous question>)").
"""
import re
from dataclasses import dataclass

from ledgerlens.llm import LLM, Usage
from ledgerlens.query.companies import Catalog

PROMPT_VERSION = "v2"
MAX_TURNS = 3            # the turns sent to the rewriter: almost every follow-up refers to the last one or two
MAX_ANSWER_CHARS = 600   # of each earlier answer: enough to resolve "that" or "it", without the whole answer

REFERENCE = re.compile(
    r"\b(it|its|it's|they|them|their|theirs|this|that|these|those|same|other|former|latter|above|previous|prior|"
    r"both|either|too|also|instead|else|compared?|versus|vs)\b|^\s*(and|but|so|what about|how about|why)\b",
    re.IGNORECASE)
CITATION = re.compile(r"\s*\[\d+\]")
YEAR = re.compile(r"\b(20\d\d)\b")

SYSTEM = """You rewrite the last question of a chat about companies' SEC 10-K filings into a standalone question: one
that a search system can answer WITHOUT the conversation.

A standalone question names its company or companies, its metric or topic, and its period. When the last question
leaves one of them implicit ("it", "they", "that", "those", "and Microsoft?", "what about 2023?", "same for X"), take
it from the conversation. What the last question states itself replaces the earlier value: a new company replaces
the old one, a new year replaces the old year, a new metric replaces the old metric; everything it doesn't restate
carries over from the most recent turn (usually the period too).
Rules:
- Comparing ("compare", "compared to", "vs", "higher than", "more than", "both", "which of the two"): name every
  company compared and keep the period.
- "Change from 2023", "growth since 2023": name both years, the earlier one and the one from the conversation.
- Never compute a year: "the year before" stays relative to the year stated ("the fiscal year before fiscal 2025").
  Keep "last year" or "latest" as written.
- Never add a company, metric, year or detail that neither the last question nor the conversation states.
- Already standalone (it names its company, or needs no company) or a new topic (a definition, a general
  question): return it exactly as written.
- One question, in the user's words wherever they work. Do not answer it.

Examples (fictional companies):
Conversation: User: What was Contoso's revenue in fiscal 2024? / Assistant: $12,345 million.
  "And Fabrikam's?" -> "What was Fabrikam's revenue in fiscal 2024?"
  "What about 2023?" -> "What was Contoso's revenue in fiscal 2023?"
  "And its net income?" -> "What was Contoso's net income in fiscal 2024?"
  "How does that compare to Fabrikam?" -> "How does Contoso's revenue in fiscal 2024 compare to Fabrikam's?"
  "What does gross margin mean?" -> unchanged: "What does gross margin mean?"
"""

SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "standalone": {"type": "string"}},
    "required": ["reason", "standalone"],
    "additionalProperties": False,
}


@dataclass
class Rewrite:
    question: str   # what to answer: the standalone question, or the original
    original: str
    by: str         # skipped | llm | rules | rejected
    reason: str = ""
    usage: Usage | None = None

    @property
    def changed(self) -> bool:
        return self.question != self.original


def turns(history: list[dict] | None) -> list[dict]:
    """The last MAX_TURNS {"question", "answer"} pairs, answers trimmed and without citation markers."""
    out = []
    for t in (history or [])[-MAX_TURNS:]:
        q, a = str(t.get("question") or "").strip(), CITATION.sub("", str(t.get("answer") or "")).strip()
        if q:
            out.append({"question": q, "answer": a[:MAX_ANSWER_CHARS] + ("…" if len(a) > MAX_ANSWER_CHARS else "")})
    return out


def skip_reason(question: str, history: list[dict], catalog: Catalog) -> str | None:
    """Why no rewrite is needed, or None: rewrite."""
    if not history:
        return "no conversation"
    if catalog.mentioned(question) and not REFERENCE.search(question):
        return "names a company, no reference to earlier turns"
    return None


def messages(question: str, history: list[dict]) -> list[dict]:
    convo = "\n".join(f"User: {t['question']}\nAssistant: {t['answer']}" for t in history)
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Conversation:\n{convo}\n\nQuestion: {question}"}]


def problems(standalone: str, question: str, history: list[dict], catalog: Catalog) -> list[str]:
    """What the rewrite added or lost (module docstring: checks 1-3). [] = accepted."""
    context = question + "\n" + "\n".join(f"{t['question']}\n{t['answer']}" for t in history)
    out = []
    if added := set(catalog.mentioned(standalone)) - set(catalog.mentioned(context)):
        out.append(f"added companies {sorted(added)}")
    if years := set(YEAR.findall(standalone)) - set(YEAR.findall(context)):
        out.append(f"added years {sorted(years)}")
    if lost := set(catalog.mentioned(question)) - set(catalog.mentioned(standalone)):
        out.append(f"lost companies {sorted(lost)}")
    if not standalone.strip():
        out.append("empty")
    return out


def rule_rewrite(question: str, history: list[dict]) -> str:
    """No LLM: the previous question rides along as context, so its company and metric reach the planner and
    retrieval. Coarse (a topic change keeps the old context too): only for stub runs and LLM outages."""
    return f"{question} (follow-up to: {history[-1]['question']})"


class Rewriter:
    def __init__(self, catalog: Catalog, llm: LLM):
        self.catalog, self.llm = catalog, llm

    def needed(self, question: str, history: list[dict] | None) -> tuple[list[dict], str | None]:
        h = turns(history)
        return h, skip_reason(question, h, self.catalog)

    def llm_rewrite(self, question: str, history: list[dict]) -> Rewrite:
        out, usage = self.llm.chat_json(messages(question, history), SCHEMA, name="standalone_question")
        standalone = " ".join(out["standalone"].split())
        if bad := problems(standalone, question, history, self.catalog):
            return Rewrite(rule_rewrite(question, history), question, "rejected", f"{'; '.join(bad)}: {standalone!r}",
                           usage)
        return Rewrite(standalone, question, "llm", out["reason"], usage)

    def rules(self, question: str, history: list[dict]) -> Rewrite:
        return Rewrite(rule_rewrite(question, history), question, "rules", "rule: previous question as context")

    def rewrite(self, question: str, history: list[dict] | None) -> Rewrite:
        """Without the service's fallbacks (evaluation): an LLM failure raises."""
        h, skip = self.needed(question, history)
        if skip:
            return Rewrite(question, question, "skipped", skip)
        return self.rules(question, h) if self.llm.stub else self.llm_rewrite(question, h)
