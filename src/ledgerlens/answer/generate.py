"""Passages -> answer: the LLM with the cited prompt, or (LLM_PROVIDER=stub) an extractive answer."""
import re

from ledgerlens.answer import prompt
from ledgerlens.llm import LLM, Usage

_STOP = {"what", "was", "were", "the", "and", "did", "does", "how", "much", "many", "its", "for", "in", "of", "their",
         "which", "with", "from", "that", "this", "year", "fiscal", "company", "compare"}


def generate(llm: LLM, question: str, hits: list[dict], max_tokens: int | None = None) -> tuple[str, Usage | None]:
    if llm.stub:
        return extractive_answer(question, hits), None
    return llm.chat(prompt.messages(question, hits), max_tokens)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in _STOP}


def extractive_answer(question: str, hits: list[dict], max_lines: int = 3) -> str:
    """The best passage's lines sharing the most words with the question, quoted and cited. Never invents a number
    (everything is copied) and never synthesizes across passages."""
    if not hits:
        return prompt.REFUSAL
    qw = _words(question)
    h = max(hits, key=lambda x: x.get("rerank_score", x.get("score", 0)))
    n = hits.index(h) + 1
    lines = [ln.strip() for ln in h["text"].split("\n") if ln.strip() and not ln.startswith("[")]  # skip ctx header
    lines = [ln for ln in lines if not re.match(r"^\(\d+\)|^\*", ln)]  # footnotes
    if " | " in (lines[0] if lines else ""):  # a table: its header row, then the best-matching rows
        rows = sorted(lines[1:], key=lambda ln: -len(qw & _words(ln)))[: max_lines - 1]
        best = [lines[0]] + [ln for ln in lines[1:] if ln in rows]
    else:
        sents = [s for ln in lines for s in re.split(r"(?<=[.;])\s+(?=[A-Z])", ln)]
        top = sorted(sents, key=lambda s: -(len(qw & _words(s)) + 0.5 * bool(re.search(r"\d", s))))[: max_lines - 1]
        best = [s for s in sents if s in top]  # document order
    quote = "\n".join(f"> {ln}" for ln in best)
    return (f"(Generated answer unavailable: showing the most relevant passage from {prompt.source(h['meta'])}.)"
            f"\n\n{quote}\n\n[{n}]")
