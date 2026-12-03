"""Company relations: typed edges ("Microsoft COMPETES_WITH Google") extracted from each company's latest 10-K, with
the source chunk and the exact words kept on every edge (provenance = citations for answers built from the graph).

    Item 1 / 1A chunks of the latest filing ─► LLM (structured, one call per chunk) ─► filter in code ─► resolve names
    ─► <workspace>/relations/<filing key>.json

Why a graph at all: "which companies name each other as competitors?" needs every filing at once, which top-k chunk
retrieval can't aggregate; in rag-mastery's comparison, vector RAG answered such a question by inventing a relation
the filing never states. The agent's company_relations tool reads these edges.

Extract attributes, decide in code: the schema makes the LLM classify each object (company? part of the filer?) and
code drops the rest. Without it the graph filled with "competitors", "Windows", "Taiwan", and "Microsoft COMPETES_WITH
LinkedIn" (its own subsidiary). The prompt is rag-mastery's verbatim, so its cached outputs replay on the eval corpus.
Once per filing, cached on disk (PLANNER_MODEL, ~35 calls a filing); skipped with LLM_PROVIDER=stub.
"""
import json
import re
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from ledgerlens.llm import LLM
from ledgerlens.query.companies import KNOWN, short_name
from ledgerlens.workspace import Workspace

RELATIONS_VERSION = "v1"
RELATIONS = ["COMPETES_WITH", "SUPPLIED_BY", "CUSTOMER_IS", "PARTNERS_WITH", "ACQUIRED_OR_INVESTED_IN"]
ITEMS = ("Item 1", "Item 1A")  # business and risk factors: where competitors, suppliers and partners are named
OBJECT_TYPES = ["company", "product_or_service", "country_or_region", "generic_group", "government_or_regulator", "other"]
SCHEMA = {"type": "object", "properties": {"triples": {"type": "array", "items": {
    "type": "object", "properties": {"object": {"type": "string"}, "object_type": {"type": "string", "enum": OBJECT_TYPES},
                                     "part_of_filer": {"type": "boolean"},
                                     "relation": {"type": "string", "enum": RELATIONS}, "evidence": {"type": "string"}},
    "required": ["object", "object_type", "part_of_filer", "relation", "evidence"], "additionalProperties": False}}},
    "required": ["triples"], "additionalProperties": False}
SYSTEM = """You extract business relationships from a passage of a company's 10-K filing. The filer is the subject of
every relationship. Return the OTHER companies or organizations the passage explicitly names, with one relation each:
  COMPETES_WITH            the filer names it as a competitor
  SUPPLIED_BY              the filer buys from / depends on it (manufacturer, supplier, foundry)
  CUSTOMER_IS              it buys from the filer
  PARTNERS_WITH            a named partnership, collaboration or strategic agreement
  ACQUIRED_OR_INVESTED_IN  the filer acquired it or invested in it
object_type: what the object is ("company" only for a named business, e.g. not "hyperscalers", "Windows" or "Taiwan").
part_of_filer: true if the object is the filer's own subsidiary, segment, brand or product (e.g. LinkedIn for Microsoft).
evidence: the exact words that state the relationship (max 25 words). If none, return an empty list."""

# Entity resolution: the same organization under different names. Rules first (strip legal suffixes), then aliases.
ALIASES = {"alphabet": "Google", "google": "Google", "google cloud": "Google", "amazon web services": "Amazon",
           "aws": "Amazon", "amazon": "Amazon", "microsoft": "Microsoft", "azure": "Microsoft", "apple": "Apple",
           "nvidia": "NVIDIA", "tesla": "Tesla", "taiwan semiconductor manufacturing company": "TSMC",
           "taiwan semiconductor manufacturing": "TSMC", "tsmc": "TSMC",
           "meta platforms": "Meta", "meta": "Meta", "facebook": "Meta", "advanced micro devices": "AMD", "amd": "AMD",
           "intel": "Intel", "openai": "OpenAI", "samsung": "Samsung", "samsung electronics": "Samsung",
           "huawei": "Huawei", "byd": "BYD", "hon hai precision industry": "Foxconn", "foxconn": "Foxconn",
           "contemporary amperex technology": "CATL", "space exploration technologies": "SpaceX", "xai": "xAI",
           "salesforce": "Salesforce", "oracle": "Oracle", "ibm": "IBM"}


def resolve(name: str) -> str:
    n = re.sub(r"\s*\([^)]*\)", "", re.sub(r"[.,]", "", name)).strip()  # "Contemporary Amperex ... (CATL)" -> no parens
    while True:  # "Samsung Electronics Co Ltd": strip legal suffixes repeatedly
        m = re.sub(r"\s+(inc|incorporated|corp|corporation|company|co|ltd|llc|plc|limited|holdings)$", "", n, flags=re.IGNORECASE)
        if m == n:
            break
        n = m
    return ALIASES.get(n.lower(), n)


def filer_name(ticker: str, edgar_name: str = "") -> str:
    """The subject's name as the prompt and the edges use it ("Microsoft", not "MICROSOFT CORP")."""
    return KNOWN[ticker][0] if ticker in KNOWN else short_name(edgar_name, ticker)


def extract(rows: list[dict], filer: str, llm: LLM, workers: int = 3) -> tuple[list[dict], dict]:
    """Edges from the given chunk rows (one filer). Returns (edges, stats)."""
    def one(r):
        return llm.chat_json([{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": f"Filer: {filer}\n\n{r['body']}"}], SCHEMA, name="triples")

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, rows))
    edges, dropped = [], defaultdict(int)
    for r, (out, _) in zip(rows, results):
        for t in out["triples"]:
            if t["object_type"] == "company" and t["object"][:1].islower():  # "contract manufacturers" typed as company
                t["object_type"] = "generic_group"
            if t["object_type"] != "company" or t["part_of_filer"]:
                dropped[t["object_type"] if t["object_type"] != "company" else "part_of_filer"] += 1
                continue
            obj = resolve(t["object"])
            if obj != filer:  # a company "competing with itself" (segment names) is noise
                edges.append({"subject": filer, "relation": t["relation"], "object": obj, "evidence": t["evidence"],
                              "chunk": r["id"], "raw": t["object"]})
    usage = [u for _, u in results]
    return edges, {"calls": len(rows), "cached": sum(u.cached for u in usage),
                   "cost_usd": sum(u.cost_usd or 0.0 for u in usage), "dropped": dict(dropped)}


def latest_filings(ws: Workspace) -> dict[str, dict]:
    """ticker -> registry entry of its latest indexed 10-K."""
    out: dict[str, dict] = {}
    for e in ws.registry().values():
        if e.get("chunked") and (e["ticker"] not in out or e["fiscal_year"] > out[e["ticker"]]["fiscal_year"]):
            out[e["ticker"]] = e
    return out


def extract_relations(ws: Workspace, llm: LLM, log: Callable[[str], None] = print) -> dict[str, int]:
    """Extract the edges of every ticker's latest filing that doesn't have current ones yet. Idempotent.
    Returns {filing key: number of edges} for the filings processed now."""
    if llm.stub:
        log("relations: skipped (LLM_PROVIDER=stub)")
        return {}
    done = {}
    for ticker, entry in sorted(latest_filings(ws).items()):
        if entry.get("relations") == RELATIONS_VERSION and ws.relations_path(entry["key"]).exists():
            continue
        rows = [r for r in ws.read_chunks("structctx350", entry["key"]) if r["item"] in ITEMS]
        edges, stats = extract(rows, filer_name(ticker, entry.get("company", "")), llm)
        ws.write_relations(entry["key"], edges)
        reg = ws.registry()
        reg[entry["accession"]]["relations"] = RELATIONS_VERSION
        ws.save_registry(reg)
        done[entry["key"]] = len(edges)
        log(f"relations {entry['key']}: {len(edges)} edges from {stats['calls']} chunks "
            f"({stats['cached']} cached, ${stats['cost_usd']:.4f})")
    return done


def load_relations(ws: Workspace) -> list[dict]:
    """The edges of every ticker's latest filing (older filings' edges, if any, are not used)."""
    out = []
    for _, entry in sorted(latest_filings(ws).items()):
        p = ws.relations_path(entry["key"])
        if p.exists():
            out += json.loads(p.read_text())
    return out
