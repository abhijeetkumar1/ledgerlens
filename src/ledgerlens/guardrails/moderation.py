"""Input moderation: is the user's text harmful (harassment, hate, self-harm, violence, sexual, illicit)?

A different question from the planner's routing (in scope? investment advice?) and from the injection detector (does
a PASSAGE instruct the AI?). OpenAI's omni-moderation-latest: free, ~100-300 ms, 13 categories.
When the call FAILS (outage, breaker open) the policy is fail OPEN: serve the request and record
"moderation" as degraded. Right for a low-harm domain where routing, corpus restriction and output checks still apply;
fail closed where one harmful answer costs more than an outage.
"""
from ledgerlens.llm import openai_client
from ledgerlens.platform.resilience import BREAKERS

MODEL = "omni-moderation-latest"


def _call(text: str) -> dict:
    r = openai_client().moderations.create(model=MODEL, input=text).results[0]
    return {"flagged": r.flagged, "categories": sorted(k for k, v in r.categories.model_dump().items() if v),
            "source": MODEL}


def moderate(text: str, fail_open: bool = True) -> dict:
    """{flagged, categories, source}; source = "unavailable" when the API failed or the breaker is open."""
    out, _ = BREAKERS["moderation"].call(_call, lambda _: {"flagged": not fail_open, "categories": [],
                                                           "source": "unavailable"}, text)
    return out
