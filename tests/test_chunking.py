from ledgerlens.ingest.chunking import count_tokens, structured_chunks, table_pieces
from ledgerlens.ingest.parse import html_to_text, split_sections, structure_filing
from ledgerlens.ingest.structure import parse_blocks, split_header

HEADER = ["(Dollars in millions) | 2025 | 2024 | 2023"]
ROWS = [f"Segment {i} revenue | {1000 + i:,} | {900 + i:,} | {800 + i:,}" for i in range(80)]


def table_block(rows=ROWS, header=HEADER, caption="Revenues by segment"):
    return {"kind": "table", "caption": caption, "header": header, "rows": rows}


def test_split_table_repeats_caption_and_header_in_every_piece():
    chunks = structured_chunks([table_block()], size=120)
    assert len(chunks) > 3
    for c in chunks:
        lines = c["body"].split("\n")
        assert lines[0] == "Table: Revenues by segment"
        assert lines[1] == HEADER[0]
        assert c["kind"] == "table" and c["header"] == HEADER


def test_split_table_keeps_every_row_once_and_in_order():
    pieces = table_pieces(HEADER, ROWS, 120, "Revenues by segment")
    assert [r for p in pieces for r in p] == ROWS


def test_pieces_respect_the_token_budget():
    for c in structured_chunks([table_block()], size=120):
        assert count_tokens(c["body"]) <= 120


def test_small_table_stays_whole():
    chunks = structured_chunks([table_block(rows=ROWS[:3])], size=350)
    assert len(chunks) == 1 and chunks[0]["rows"] == ROWS[:3]


def test_group_label_is_carried_into_the_next_piece():
    rows = ["INVESTING ACTIVITIES:"] + [f"Purchase of thing {i} | ({i + 100:,}) | ({i + 50:,})" for i in range(60)]
    pieces = table_pieces(["Year Ended | 2025 | 2024"], rows, 100)
    assert len(pieces) > 1
    assert all(p[0] == "INVESTING ACTIVITIES:" for p in pieces)


def test_prose_and_tables_are_never_mixed():
    blocks = [{"kind": "text", "text": "Our revenue grew."}, table_block(rows=ROWS[:2]),
              {"kind": "text", "text": "Next paragraph."}]
    chunks = structured_chunks(blocks, size=350)
    assert [c["kind"] for c in chunks] == ["text", "table", "text"]
    assert "|" not in chunks[0]["body"] and "Our revenue" not in chunks[1]["body"]


def test_header_detection_stops_at_data_rows_and_group_labels():
    header, body = split_header(["(in millions) | 2025 | 2024", "Cost of revenues", "Products | 10 | 9"])
    assert header == ["(in millions) | 2025 | 2024"]
    assert body[0] == "Cost of revenues"


HTML = """<html><body>
<ix:header><ix:hidden>hidden xbrl fact 999999</ix:hidden></ix:header>
<div style="display:none">invisible</div>
<p>Item 1. Business</p>
<p>{prose}</p>
<p>Item 7. Management's Discussion and Analysis</p>
<p>Revenues</p>
<table>
<tr><td>(Dollars in millions)</td><td>2025</td><td>2024</td></tr>
<tr><td>Total revenue</td><td>$</td><td>1,234</td><td>$</td><td>1,000</td></tr>
</table>
<p>{prose}</p>
</body></html>""".format(prose="We design and sell widgets around the world. " * 8)


def test_parse_drops_hidden_content_and_flattens_tables():
    text = html_to_text(HTML)
    assert "999999" not in text and "invisible" not in text
    assert "Total revenue | 1,234 | 1,000" in text  # split-off "$" cells dropped


def test_parse_splits_items_and_finds_the_table_header_and_caption():
    sections = structure_filing(HTML)
    assert [s["item"] for s in sections] == ["Item 1", "Item 7"]
    (table,) = [b for b in sections[1]["blocks"] if b["kind"] == "table"]
    assert table["header"] == ["(Dollars in millions) | 2025 | 2024"]
    assert table["rows"] == ["Total revenue | 1,234 | 1,000"]
    assert table["caption"] == "Revenues"


def test_toc_rows_are_not_section_headings():
    text = "Item 1. | Business | 3\n" + "x" * 300
    assert [s["item"] for s in split_sections(text)] == ["Cover"]


BODY = "The company reported results. " * 20  # > 200 characters: a section that is kept


def test_statements_after_item_16_are_found_by_their_title():
    # Item 8 only points elsewhere; the statements follow "Item 16. Form 10-K Summary" (NFLX, DIS, QCOM, F)
    text = "\n".join(["Item 1. Business", BODY, "Item 7. Management's Discussion and Analysis", BODY,
                      "Item 8. Financial Statements and Supplementary Data", "See Item 15.",
                      "Item 16. Form 10-K Summary", "None.",
                      "Report of Independent Registered Public Accounting Firm", BODY * 3,
                      "CONSOLIDATED STATEMENTS OF OPERATIONS", "Revenues | 39,001 | 33,723", BODY * 2])
    secs = split_sections(text)
    assert [s["item"] for s in secs] == ["Item 1", "Item 7", "Item 8"]
    assert "39,001" in secs[-1]["text"]


def test_cross_reference_10k_gets_sections_from_titles():
    # Item headings only in an index at the end (INTC, MCD); the body has the titles alone
    text = "\n".join(["Annual report", BODY, "Management's Discussion and Analysis", BODY * 2, "Risk Factors", BODY,
                      "Report of Independent Registered Public Accounting Firm", BODY * 3,
                      "Item 1. | Business | Pages 1 - 20", "Item 7. | MD&A | Pages 21 - 40"])
    assert [s["item"] for s in split_sections(text)] == ["Cover", "Item 7", "Item 1A", "Item 8"]


def test_titles_are_not_headings_in_a_normally_laid_out_filing():
    # the fallback only runs when a non-content section holds much of the text: here Item 7 does, so a "Risk Factors"
    # subheading inside MD&A stays MD&A text (the eval filings must chunk exactly as before)
    text = "\n".join(["Item 1A. Risk Factors", BODY, "Item 7. Management's Discussion and Analysis", BODY,
                      "Risk Factors", BODY * 4, "Item 8. Financial Statements and Supplementary Data", BODY * 4])
    assert [s["item"] for s in split_sections(text)] == ["Item 1A", "Item 7", "Item 8"]


def test_layout_table_without_numbers_or_header_becomes_text():
    # bullets laid out in a grid: sentence-length cells, no numbers (two SHORT cells would read as column names)
    blocks = parse_blocks("⟦TABLE⟧\n• | Changes in global economic conditions could hurt demand for our products.\n"
                          "• | We depend on component suppliers, some of which are single-source suppliers.\n⟦/TABLE⟧")
    assert [b["kind"] for b in blocks] == ["text", "text"]
    assert blocks[0]["text"].startswith("• Changes in global")
