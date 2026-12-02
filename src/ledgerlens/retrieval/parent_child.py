"""Parent-child retrieval ("small-to-big"): SEARCH small chunks, READ big ones.

A small chunk has a sharp embedding and matches precisely, but gives the LLM too little context; a big chunk gives
context but its embedding averages several topics. So: index children (~200 tokens), then replace each retrieved
child by its parent (~800 tokens). Several children of one parent collapse into one passage.

    children ranked by retrieval:  P7.c1  P3.c0  P7.c2  P9.c4  P3.c1  P2.c0 ...
    expand + dedupe, keep k=3:     P7 (via c1, c2)   P3 (via c0, c1)   P9 (via c4)
"""


def expand_to_parents(hits: list[dict], children: dict[str, dict], parents: dict[str, dict], k: int) -> list[dict]:
    """Child hits (best first) -> up to k parent hits, deduplicated, in the order of their best child.
    Each parent hit keeps the best child's scores and lists all its retrieved children ("via")."""
    out: dict[str, dict] = {}
    for h in hits:
        pid = children[h["id"]]["parent_id"]
        if pid in out:
            out[pid]["via"].append(h["id"])
            continue
        if len(out) == k:
            continue  # keep scanning: later children of already-chosen parents are still recorded in "via"
        p = parents[pid]
        out[pid] = {**h, "id": pid, "text": p["text"], "via": [h["id"]], "child_text": h["text"]}
    return list(out.values())
