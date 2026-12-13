"""What is indexed (the catalog), and which companies a question names.

The catalog is read from the workspace registry, so any ingested ticker is known to the planner. The five companies
of the rag-mastery evaluation keep their short names, aliases and order: they appear verbatim in the planner's
prompt and schema, and the recorded planner outputs only replay if the prompt is byte-identical.
"""
import re
from dataclasses import dataclass

from ledgerlens.workspace import Workspace

KNOWN = {  # ticker: (short name, aliases): the order is part of the planner prompt
    "AAPL": ("Apple", ["apple", "aapl", "iphone"]),
    "MSFT": ("Microsoft", ["microsoft", "msft", "azure"]),
    "NVDA": ("NVIDIA", ["nvidia", "nvda"]),
    "TSLA": ("Tesla", ["tesla", "tsla"]),
    "AMZN": ("Amazon", ["amazon", "amzn", "aws"]),
}
# Other companies: the short name, its first word when that is distinctive ("Ford Motor" -> "ford"), these brand names,
# and the ticker written in capitals ("COST", never the word "cost"; one-letter tickers like F are not matched alone).
BRANDS = {"DIS": ["disney"], "GOOGL": ["google"], "MCD": ["mcdonald", "mcdonald's"], "KO": ["coca-cola"],
          "PG": ["p&g"], "JNJ": ["j&j"]}
GENERIC_FIRST = {"advanced", "american", "first", "general", "home", "international", "national", "united", "walt"}
_SUFFIX = re.compile(r"[,\s]+(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|sa|nv|ag)"
                     r"\.?$", re.IGNORECASE)


def short_name(edgar_name: str, ticker: str) -> str:
    """'Alphabet Inc.' -> 'Alphabet', 'MICROSOFT CORP' -> 'Microsoft'."""
    name = re.sub(r"\s*/[a-z]{2,3}$", "", edgar_name.strip(), flags=re.IGNORECASE) or ticker  # EDGAR's "/DE", "/NEW"
    while (stripped := _SUFFIX.sub("", name)) != name:
        name = stripped
    name = re.sub(r"\.com$", "", name, flags=re.IGNORECASE).strip(" ,")
    return name.title() if name.isupper() and len(name) > 4 else name


def _aliases(ticker: str, name: str) -> list[str]:
    words = name.lower().split()
    first = [words[0]] if len(words) > 1 and len(words[0]) >= 4 and words[0] not in GENERIC_FIRST else []
    return [name.lower(), *first, *BRANDS.get(ticker, [])]


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    years: tuple[int, ...]  # fiscal years with an indexed 10-K, ascending
    aliases: tuple[str, ...]


class Catalog:
    def __init__(self, companies: list[Company]):
        known = [c for t in KNOWN for c in companies if c.ticker == t]
        self.companies = known + sorted((c for c in companies if c.ticker not in KNOWN), key=lambda c: c.ticker)
        self.by_ticker = {c.ticker: c for c in self.companies}

    @classmethod
    def from_workspace(cls, ws: Workspace) -> "Catalog":
        years: dict[str, set[int]] = {}
        names: dict[str, str] = {}
        for e in ws.registry().values():
            years.setdefault(e["ticker"], set()).add(int(e["fiscal_year"]))
            names[e["ticker"]] = e.get("company", "")
        out = []
        for t, ys in years.items():
            name, aliases = KNOWN.get(t) or (short_name(names[t], t), _aliases(t, short_name(names[t], t)))
            out.append(Company(t, name, tuple(sorted(ys)), tuple(dict.fromkeys(aliases))))
        return cls(out)

    @property
    def tickers(self) -> list[str]:
        return [c.ticker for c in self.companies]

    def names(self) -> str:
        return ", ".join(c.name for c in self.companies)

    def mentioned(self, question: str) -> list[str]:
        """Tickers whose name, ticker or alias appears as a word in the question, in catalog order."""
        q = question.lower()
        return [c.ticker for c in self.companies
                if any(re.search(rf"\b{re.escape(a)}\b", q) for a in c.aliases)
                or (c.ticker not in KNOWN and len(c.ticker) > 1 and re.search(rf"\b{re.escape(c.ticker)}\b", question))]

    def filing_years(self, ticker: str | None, question: str) -> list[int]:
        """A 10-K for fiscal year X also reports X-1 (comparative column): year X is answered by the FY X and FY X+1
        filings, whichever are indexed. Years are the bare 20XX numbers in the (sub-)question."""
        years = {int(y) for y in re.findall(r"\b(20\d\d)\b", question)}
        have = set(self.by_ticker[ticker].years) if ticker in self.by_ticker else set()
        return sorted({y for x in years for y in (x, x + 1)} & have)
