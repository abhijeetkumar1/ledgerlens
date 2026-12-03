"""Input guardrails, before any work: length, PII redaction, moderation.

PII policy (guardrails.pii): the question is redacted for traces, logs and the cache ALWAYS; what the LLM sees is
configurable (PII_TO_LLM=redact|allow). A question never needs a user's SSN to be answered from 10-Ks.
"""
from dataclasses import dataclass, field

from ledgerlens.guardrails import Refusal
from ledgerlens.guardrails.moderation import moderate
from ledgerlens.guardrails.pii import redact

MAX_QUESTION_CHARS = 1000


@dataclass
class CheckedInput:
    original: str
    redacted: str
    pii: list[str] = field(default_factory=list)  # PII types found (never their values)
    moderation: dict | None = None

    def for_llm(self, pii_to_llm: str) -> str:
        return self.original if pii_to_llm == "allow" else self.redacted


def check_input(question: str, moderation: bool = True) -> CheckedInput:
    """Raises Refusal (too_long 422, empty 422, moderation 200). Moderation sees the REDACTED text."""
    if not question.strip():
        raise Refusal("empty", "Please ask a question.", 422)
    if len(question) > MAX_QUESTION_CHARS:
        raise Refusal("too_long", f"Questions are limited to {MAX_QUESTION_CHARS} characters.", 422)
    redacted, pii = redact(question)
    out = CheckedInput(question, redacted, pii)
    if moderation:
        out.moderation = moderate(redacted)
        if out.moderation["flagged"]:
            raise Refusal("moderation", "This request can't be processed.")
    return out
