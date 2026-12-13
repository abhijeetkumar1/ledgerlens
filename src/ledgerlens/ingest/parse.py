"""10-K HTML -> clean text -> SEC "Item" sections -> structured blocks (paragraphs and tables).

Most RAG quality problems start here, not in the vector DB. What we fight in these files:
  - <ix:header>: hidden inline-XBRL facts (thousands of machine tags nobody should retrieve)
  - display:none blocks
  - headings split across <span>s ("ITEM 1. B" + "USINESS") -> join inline text, break only on blocks
  - a table of contents + running page headers that LOOK like section headings
  - financial tables -> each row flattened to "cell | cell | cell" so numbers stay next to their labels, and each
    table wrapped in TABLE_START / TABLE_END lines so the structure parser knows where its header rows are
"""
import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from ledgerlens.ingest.structure import TABLE_END, TABLE_START, parse_blocks

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

BLOCK_TAGS = ["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"]
# "Item 7." / "ITEM 7A. MANAGEMENT'S..." at line start, followed by a title
ITEM_RE = re.compile(r"^item\s+(\d{1,2}[a-c]?)\s*[.:\-–—]?\s*(.*)$", re.IGNORECASE)
# Page furniture repeated on every page: page numbers, "Table of Contents" back-links, bare running headers
# ("PART II", "Item 8"), separator rules, and page footers like "Apple Inc. | 2025 Form 10-K | 48".
NOISE_RE = re.compile(
    r"\d{1,3}|table of contents|part\s+i{1,3}v?|item\s+\d{1,2}[a-c]?|[_\-=]{3,}"
    r"|[^|]{2,60}\|\s*\d{4}\s+form\s+10-k\s*\|\s*\d{1,3}",
    re.IGNORECASE,
)


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for t in soup.find_all(["ix:header", "script", "style"]):
        t.decompose()
    for t in soup.select('[style*="display:none"], [style*="display: none"]'):
        t.decompose()

    for t in soup.find_all("table"):
        t.insert_before(f"\n\n{TABLE_START}\n")
        t.insert_after(f"\n{TABLE_END}\n\n")
    for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c and c not in {"$", "%", ")"}]  # drop split-off currency/paren cells
        tr.replace_with(soup.new_string(" | ".join(cells) + "\n" if cells else ""))
    for t in soup.find_all(BLOCK_TAGS):
        t.insert_before("\n\n")
        t.insert_after("\n\n")
    for br in soup.find_all("br"):
        br.replace_with("\n")

    text = soup.get_text("").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = "\n".join(ln for ln in text.split("\n") if not NOISE_RE.fullmatch(ln.strip()))
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"^([•●▪])\n+", r"\1 ", text, flags=re.MULTILINE)  # re-attach bullets split from their text
    return text.strip()


# The fallback's headings by title (see split_sections): a short line that is exactly one of these section titles,
# optionally after "Item N." ("Report of Independent Registered Public Accounting Firm" opens the statements).
TITLE_HEADINGS = [
    (re.compile(r"(item\s*1a\W*)?risk factors\W*", re.IGNORECASE), "Item 1A", "Risk Factors"),
    (re.compile(r"(item\s*7\W*)?management\W?s discussion and analysis( of financial condition and results of "
                r"operations)?\W*", re.IGNORECASE), "Item 7",
     "Management’s Discussion and Analysis of Financial Condition and Results of Operations"),
    (re.compile(r"(item\s*7a\W*)?quantitative and qualitative disclosures? about market risks?\W*", re.IGNORECASE),
     "Item 7A", "Quantitative and Qualitative Disclosures About Market Risk"),
    (re.compile(r"(item\s*8\W*)?(financial statements and supplementary data"
                r"|reports? of independent registered public accounting firms?( on [\w ,]+)?)\W*", re.IGNORECASE),
     "Item 8", "Financial Statements and Supplementary Data"),
]
# Sections that can hold the body of a 10-K. When any other (the cover, "Item 14. Principal Accountant Fees",
# "Item 16. Form 10-K Summary") holds more than MISPLACED_SHARE of the text, the Item headings missed where the content
# is. Measured 2026-12-10: at most 4% in the 10 eval filings, 29-100% in the 14 broken training filings.
CONTENT_ITEMS = {"Item 1", "Item 1A", "Item 7", "Item 8", "Item 15"}
MISPLACED_SHARE = 0.2


def _walk(text: str, by_title: bool) -> list[dict]:
    sections = [{"item": "Cover", "title": "Cover page", "lines": []}]
    for line in text.split("\n"):
        cells = [c.strip() for c in line.split("|")]
        is_toc_row = len(cells) > 1 and cells[-1].isdigit()
        m = None if is_toc_row or len(cells) > 2 else ITEM_RE.match(" ".join(cells))
        title = m.group(2).strip() if m else ""
        if m and len(line) < 200 and len(title) >= 4 and not title[0].islower():
            sections.append({"item": f"Item {m.group(1).upper()}", "title": title, "lines": []})
            continue
        if by_title and len(cells) == 1 and len(line) < 140:
            hit = next(((item, t) for rx, item, t in TITLE_HEADINGS if rx.fullmatch(line.strip())), None)
            if hit and hit[0] != sections[-1]["item"]:
                sections.append({"item": hit[0], "title": hit[1], "lines": []})
                continue
        sections[-1]["lines"].append(line)
    out = []
    for s in sections:
        body = "\n".join(s["lines"]).strip()
        if len(body) > 200:  # skip empty headings, e.g. "Item 6. [Reserved]"
            out.append({"item": s["item"], "title": s["title"], "text": body})
    return out


def split_sections(text: str) -> list[dict]:
    """Walk lines; a heading is a short line 'Item N. Title'.

    Some filers (AMZN) lay headings out as a table row 'Item 1. | Business'. The table of contents looks identical
    except for a trailing page number: 'Item 1. | Business | 3'.

    Fallback, only when a section that can't be the body holds much of the text (CONTENT_ITEMS): the standard section titles are
    headings too (TITLE_HEADINGS). Filers whose Items 7/8 say "see the Financial Section" put MD&A and the statements
    at the back, after Item 14 or 16 (CVX, DIS, NFLX, QCOM, F), and "cross-reference" 10-Ks have Item headings only in
    an index at the end (INTC, MCD). A filing whose statements follow "Item 15" (NVDA, ORCL) keeps that label.
    """
    sections = _walk(text, by_title=False)
    total = sum(len(s["text"]) for s in sections)
    misplaced: dict[str, int] = {}
    for s in sections:
        if s["item"] not in CONTENT_ITEMS:
            misplaced[s["item"]] = misplaced.get(s["item"], 0) + len(s["text"])
    if total and max(misplaced.values(), default=0) > MISPLACED_SHARE * total:
        return _walk(text, by_title=True)
    return sections


def structure_filing(html: str) -> list[dict]:
    """HTML -> [{"item", "title", "blocks"}], one per Item section."""
    return [{"item": s["item"], "title": s["title"], "blocks": parse_blocks(s["text"])}
            for s in split_sections(html_to_text(html))]
