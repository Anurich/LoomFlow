"""Loader and chunker behaviour added in 0.25: source offsets, tables
and code blocks kept whole, spacing-preserving sentence chunks, word-
safe token chunks, more tokenizers, code and semantic chunking; the
pdfminer PDF backend, richer DOCX / Excel / HTML / CSV loading, new
formats, folder / URL / async loading; re-indexing without duplicates.
"""

from __future__ import annotations

import http.server
import json
import threading
import warnings
from pathlib import Path
from typing import Any

import pytest

from loomflow import HashEmbedder
from loomflow.loader import (
    SUPPORTED_EXTENSIONS,
    Document,
    MarkdownChunker,
    RecursiveChunker,
    SemanticChunker,
    SentenceChunker,
    TokenChunker,
    aload,
    chunk,
    chunk_document,
    iter_dir,
    load,
    load_csv,
    load_dir,
    load_docx,
    load_excel,
    load_html,
    load_pdf,
    load_pptx,
    load_url,
    token_counter,
)
from loomflow.vectorstore import (
    InMemoryVectorStore,
    index_chunks,
    index_directory,
    index_document,
)

# ---------------------------------------------------------------------------
# Chunkers: where a chunk came from
# ---------------------------------------------------------------------------

_PROSE = (
    "The first paragraph talks about looms. It has two sentences.\n\n"
    "The second paragraph is about thread, warp and weft, and it runs a "
    "little longer so that the chunker has to cut somewhere inside it.\n\n"
    "A third one closes the text. Short. Done."
)


@pytest.mark.parametrize(
    "chunker",
    [RecursiveChunker(80, 20), SentenceChunker(80, 20), MarkdownChunker(80, 20)],
    ids=["recursive", "sentence", "markdown"],
)
def test_chunks_are_slices_of_the_source(chunker: Any) -> None:
    chunks = chunker.split(_PROSE)
    assert len(chunks) > 2
    for piece in chunks:
        start, end = piece.metadata["start_index"], piece.metadata["end_index"]
        assert _PROSE[start:end] == piece.content
        assert len(piece.content) <= 80


def test_sentence_chunker_keeps_what_stood_between_sentences() -> None:
    text = "One sentence here.\n\nA new paragraph starts. It goes on."
    (only,) = SentenceChunker(200, 0).split(text)
    assert only.content == text  # the paragraph break is not a space now

    cjk = "这是第一句话。这是第二句话！这是第三句话？"
    (only,) = SentenceChunker(200, 0).split(cjk)
    assert only.content == cjk  # and no spaces appear in Chinese


def test_recursive_keep_separator_start_and_validation() -> None:
    text = "intro\n## A\nalpha\n## B\nbeta"
    chunks = RecursiveChunker(14, 0, ["\n## ", ""], keep_separator="start").split(text)
    assert [c.content for c in chunks] == ["intro", "## A\nalpha", "## B\nbeta"]
    with pytest.raises(ValueError, match="keep_separator"):
        RecursiveChunker(keep_separator="middle")


def test_for_language_cuts_before_definitions() -> None:
    code = "\n".join(
        f"def function_{i}(x):\n    y = x + {i}\n    return y * {i}\n" for i in range(12)
    )
    chunks = RecursiveChunker.for_language("py", 120, 0).split(code)
    assert len(chunks) > 3
    assert all(c.content.startswith("def function_") for c in chunks)
    assert chunk(code, strategy="code", language="python", chunk_size=120, chunk_overlap=0)
    with pytest.raises(ValueError, match="unknown language"):
        RecursiveChunker.for_language("cobol")
    with pytest.raises(ValueError, match="language="):
        chunk(code, strategy="code")


# ---------------------------------------------------------------------------
# MarkdownChunker: code blocks, tables, underlined headings
# ---------------------------------------------------------------------------


def test_long_code_block_is_split_with_its_fence_on_every_piece() -> None:
    body = "\n".join(f"value_{i} = compute({i})  # step {i}" for i in range(60))
    text = f"# Guide\n\n## Example\n\n```python\n{body}\n```\n\nAfter the code.\n"
    chunks = MarkdownChunker(400, 50).split(text)
    code = [c for c in chunks if c.metadata.get("block") == "code"]
    assert len(code) > 3
    for piece in code:
        assert piece.content.count("```") == 2
        assert "```python\n" in piece.content and piece.content.endswith("```")
        assert len(piece.content) <= 400
    # every line of the block is in exactly one piece
    lines = [ln for c in code for ln in c.content.split("\n") if ln.startswith("value_")]
    assert lines == body.split("\n")
    # the bare headings ride on the first piece instead of standing alone
    assert code[0].content.startswith("# Guide\n\n## Example\n\n```python\n")
    assert all(c.metadata["headers"] == ["Guide", "Example"] for c in chunks)


def test_long_table_repeats_its_header_on_every_piece() -> None:
    rows = "\n".join(f"| {i} | item number {i} | {i * 3.5} |" for i in range(60))
    text = f"# Stock\n\n| id | name | value |\n|---|---|---|\n{rows}\n"
    chunks = MarkdownChunker(400, 50).split(text)
    assert len(chunks) > 3
    for piece in chunks:
        assert "| id | name | value |\n|---|---|---|" in piece.content
        assert piece.metadata["block"] == "table"
        assert len(piece.content) <= 400
    seen = [ln for c in chunks for ln in c.content.split("\n") if ln.startswith("| ") and "item" in ln]
    assert seen == rows.split("\n")


def test_small_code_and_table_stay_whole_inside_a_long_section() -> None:
    filler = " ".join(f"Sentence number {i} fills the section." for i in range(30))
    text = (
        f"# Doc\n\n{filler}\n\n```bash\n# not a heading\npip install x\n```\n\n"
        f"| a | b |\n|---|---|\n| 1 | 2 |\n\n{filler}\n"
    )
    chunks = MarkdownChunker(300, 0).split(text)
    assert all(c.content.count("```") % 2 == 0 for c in chunks)
    assert any("```bash\n# not a heading\npip install x\n```" in c.content for c in chunks)
    assert any("| a | b |\n|---|---|\n| 1 | 2 |" in c.content for c in chunks)
    assert all(c.metadata["headers"] == ["Doc"] for c in chunks)


def test_underlined_headings_are_headings() -> None:
    text = "Title\n=====\n\nIntro.\n\nPart\n----\n\nBody.\n\n---\n\nAfter a rule.\n"
    chunks = MarkdownChunker().split(text)
    assert [c.metadata["headers"] for c in chunks] == [["Title"], ["Title", "Part"]]
    assert "After a rule." in chunks[1].content  # a lone --- is a rule, not a heading


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------


class _WordTokenizer:
    """Stands in for a Hugging Face ``tokenizers.Tokenizer``: a word
    is cut into tokens of up to three characters, the first carrying
    the space before it (as GPT-style tokenizers do)."""

    class _Encoding:
        def __init__(self, offsets: list[tuple[int, int]]) -> None:
            self.offsets = offsets

    def encode(self, text: str, add_special_tokens: bool = True) -> Any:
        import re

        return self._Encoding([m.span() for m in re.finditer(r"\s*\S{1,3}", text)])


def test_token_chunker_never_cuts_inside_a_word() -> None:
    text = " ".join(["internationalization", "heterogeneous", "infrastructure"] * 30)
    chunks = TokenChunker(20, 4, tokenizer=_WordTokenizer()).split(text)
    assert len(chunks) > 5
    for piece in chunks:
        start, end = piece.metadata["start_index"], piece.metadata["end_index"]
        assert text[start:end] == piece.content
        assert piece.metadata["token_count"] <= 20
        assert start == 0 or not (text[start - 1].isalnum() and text[start].isalnum())
        assert end == len(text) or not (text[end - 1].isalnum() and text[end].isalnum())


def test_token_chunker_exact_windows_when_asked() -> None:
    text = "x" * 300
    chunks = TokenChunker(10, 0, tokenizer=_WordTokenizer(), respect_words=False).split(text)
    assert [c.metadata["token_count"] for c in chunks] == [10] * 10


def test_token_chunker_rejects_an_unknown_tokenizer() -> None:
    with pytest.raises(TypeError, match="unsupported tokenizer"):
        TokenChunker(tokenizer=object()).split("some text")


def test_length_function_sizes_chunks_in_tokens() -> None:
    pytest.importorskip("tiktoken")
    import tiktoken

    count = token_counter()
    enc = tiktoken.get_encoding("cl100k_base")
    text = " ".join(f"Sentence {i} is about weaving and looms." for i in range(200))
    for chunker in (
        RecursiveChunker(50, 5, length_function=count),
        SentenceChunker(50, 5, length_function=count),
        MarkdownChunker(50, 5, length_function=count),
    ):
        chunks = chunker.split(text)
        assert len(chunks) > 10
        assert max(len(enc.encode(c.content)) for c in chunks) <= 50
    # a run with no separator at all is still cut to size
    chunks = RecursiveChunker(20, 0, length_function=count).split("ab" * 400)
    assert max(len(enc.encode(c.content)) for c in chunks) <= 20
    assert "".join(c.content for c in chunks) == "ab" * 400


# ---------------------------------------------------------------------------
# SemanticChunker
# ---------------------------------------------------------------------------


class _TopicEmbedder:
    name = "topic"
    dimensions = 2

    async def embed(self, text: str) -> list[float]:
        return (await self.embed_batch([text]))[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        # "cat" sentences point one way, "tax" sentences the other
        return [[float(t.count("cat")), float(t.count("tax"))] for t in texts]


@pytest.mark.anyio
async def test_semantic_chunker_breaks_where_the_topic_changes() -> None:
    cats = " ".join(f"The cat number {i} sleeps." for i in range(5))
    taxes = " ".join(f"The tax form {i} is due." for i in range(5))
    text = f"{cats} {taxes}"
    chunker = SemanticChunker(_TopicEmbedder(), 2000, window=0)
    chunks = await chunker.asplit(text)
    assert [c.content for c in chunks] == [cats, taxes]
    assert chunks[1].metadata["start_index"] == len(cats) + 1
    # the size bound holds even where the topic doesn't change
    small = await SemanticChunker(_TopicEmbedder(), 60, window=0).asplit(text)
    assert max(len(c.content) for c in small) <= 60
    with pytest.raises(RuntimeError, match="asplit"):
        chunker.split(text)


def test_semantic_chunker_split_outside_a_loop() -> None:
    chunks = SemanticChunker(_TopicEmbedder(), 500).split("The cat sleeps. The tax is due.")
    assert "".join(c.content for c in chunks).startswith("The cat")


# ---------------------------------------------------------------------------
# chunk_document
# ---------------------------------------------------------------------------


def test_chunk_document_carries_metadata_and_pages() -> None:
    page_one = "# Report\n\n" + "First page sentence. " * 20
    page_two = "Second page sentence. " * 20
    doc = Document(
        content=page_one + page_two,
        metadata={"source": "r.pdf", "format": "pdf", "title": "Report", "page_offsets": [10, len(page_one)]},
    )
    chunks = chunk_document(doc, RecursiveChunker(200, 0))
    assert all(c.metadata["source"] == "r.pdf" and c.metadata["title"] == "Report" for c in chunks)
    assert "page_offsets" not in chunks[0].metadata
    assert chunks[0].metadata["page"] == 1 and chunks[-1].metadata["page"] == 2
    straddling = [c for c in chunks if "page_end" in c.metadata]
    assert all(c.metadata["page_end"] == 2 and c.metadata["page"] == 1 for c in straddling)
    assert chunk_document(doc)[0].metadata["strategy"].startswith("markdown")


# ---------------------------------------------------------------------------
# Text, CSV
# ---------------------------------------------------------------------------


def test_csv_delimiter_is_detected(tmp_path: Path) -> None:
    f = tmp_path / "semi.csv"
    f.write_text('name;city;note\nAna;Lisboa;"multi\nline"\nBo;Paris;x;extra\n')
    doc = load_csv(f)
    assert doc.metadata["delimiter"] == ";"
    assert "| name | city | note |  |" in doc.content  # widened for the long row
    assert "| Ana | Lisboa | multi line |  |" in doc.content
    assert "| Bo | Paris | x | extra |" in doc.content
    tabs = tmp_path / "tabs.csv"
    tabs.write_text("a\tb\n1\t2\n")
    assert load_csv(tabs).metadata["delimiter"] == "\t"
    assert load_csv(tabs, delimiter=",").metadata["column_count"] == 1


def test_encoding_auto(tmp_path: Path) -> None:
    f = tmp_path / "latin.txt"
    f.write_bytes("Café déjà vu — naïve".encode("cp1252"))
    with pytest.raises(UnicodeDecodeError, match="encoding='auto'"):
        load(f)
    with pytest.warns(UserWarning, match="cp1252"):
        doc = load(f, encoding="auto")
    assert "Café déjà vu — naïve" in doc.content
    utf16 = tmp_path / "u16.txt"
    utf16.write_text("héllo", encoding="utf-16")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "héllo" in load(utf16, encoding="auto").content


# ---------------------------------------------------------------------------
# DOCX, Excel, PowerPoint
# ---------------------------------------------------------------------------


def test_docx_links_lists_merged_cells_and_heading_levels(tmp_path: Path) -> None:
    docx = pytest.importorskip("docx")
    from docx.oxml.shared import OxmlElement, qn

    d = docx.Document()
    d.add_heading("Quarterly Report", 0)
    d.add_heading("Summary", 1)
    para = d.add_paragraph("See ")
    rel = d.part.relate_to(
        "https://example.com/report",
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), rel)
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "the full report"
    run.append(text)
    link.append(run)
    para._p.append(link)
    d.add_paragraph("First step", style="List Number")
    d.add_paragraph("Second step", style="List Number")
    d.add_paragraph("Bullet", style="List Bullet")
    d.add_paragraph("Nested", style="List Bullet 2")
    table = d.add_table(rows=2, cols=3)
    for j, value in enumerate(["Region", "Q1", "Q2"]):
        table.cell(0, j).text = value
    table.cell(1, 0).text = "APAC total"
    table.cell(1, 2).text = "30"
    table.cell(1, 0).merge(table.cell(1, 1))
    f = tmp_path / "r.docx"
    d.save(str(f))

    content = load_docx(f).content
    assert content.startswith("# Quarterly Report\n\n## Summary\n\n")
    assert "See [the full report](https://example.com/report)" in content
    assert "1. First step\n2. Second step\n- Bullet\n  - Nested" in content
    assert "| APAC total |  | 30 |" in content  # merged cell written once


def test_excel_hidden_sheets_formulas_and_dates(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    import datetime

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Region", "Date", "Amount", "Total"])
    ws.append(["EMEA", datetime.date(2026, 1, 5), 0.1 + 0.2, "=C2*2"])
    hidden = wb.create_sheet("Secret")
    hidden.sheet_state = "hidden"
    hidden.append(["do not", "read"])
    f = tmp_path / "t.xlsx"
    wb.save(f)

    with pytest.warns(UserWarning, match="1 formula cell"):
        doc = load_excel(f)
    assert "| EMEA | 2026-01-05 | 0.3 | =C2*2 |" in doc.content
    assert "Secret" not in doc.content
    assert doc.metadata["hidden_sheets"] == ["Secret"]
    assert doc.metadata["sheet_names"] == ["Sales"]
    with pytest.warns(UserWarning):
        assert "## Secret" in load_excel(f, include_hidden=True).content


def test_pptx_slides_notes_and_tables(tmp_path: Path) -> None:
    pptx = pytest.importorskip("pptx")
    from pptx.util import Inches

    deck = pptx.Presentation()
    first = deck.slides.add_slide(deck.slide_layouts[1])
    first.shapes.title.text = "Roadmap"
    body = first.placeholders[1].text_frame
    body.text = "Ship the loader"
    nested = body.add_paragraph()
    nested.text = "PDF first"
    nested.level = 1
    first.notes_slide.notes_text_frame.text = "Mention the deadline."
    second = deck.slides.add_slide(deck.slide_layouts[5])
    second.shapes.title.text = "Numbers"
    grid = second.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
    for (r, c), value in {(0, 0): "Plan", (0, 1): "Price", (1, 0): "Pro", (1, 1): "$20"}.items():
        grid.cell(r, c).text = value
    f = tmp_path / "deck.pptx"
    deck.save(str(f))

    doc = load_pptx(f)
    assert "## Slide 1: Roadmap\n\n- Ship the loader\n  - PDF first\n\nNotes: Mention the deadline." in doc.content
    assert "## Slide 2: Numbers\n\n| Plan | Price |\n| --- | --- |\n| Pro | $20 |" in doc.content
    assert doc.metadata["slide_count"] == 2
    assert "Notes:" not in load_pptx(f, notes=False).content
    pages = {c.metadata["page"] for c in chunk_document(load(f))}
    assert pages == {1, 2}


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_PAGE = """<!doctype html><html><head><title>Pricing</title></head><body>
<nav><a href="/">Home</a> <a href="/docs">Docs</a></nav>
<div class="cookie-banner">We use cookies. Accept all</div>
<main><h1>Pricing</h1>
<p>Our <a href="https://example.com/pro">Pro plan</a> costs <b>$20</b>/month.</p>
<pre><code class="language-python">def f(x):


    return x + 1
</code></pre><img src="chart.png" alt="Revenue chart"><p>Line one<br>line two</p></main>
<aside>Related: ads</aside><footer>(c) Example Corp</footer></body></html>"""


def test_html_reads_the_main_content_with_links_and_code(tmp_path: Path) -> None:
    pytest.importorskip("bs4")
    f = tmp_path / "p.html"
    f.write_text(_PAGE)
    content = load_html(f).content
    for furniture in ("Home", "cookies", "Related", "Example Corp"):
        assert furniture not in content
    assert "Our [Pro plan](https://example.com/pro) costs $20/month." in content
    assert "```python\ndef f(x):\n\n\n    return x + 1\n```" in content  # blank lines kept
    assert "![Revenue chart](chart.png)" in content
    assert "Line one\nline two" in content

    everything = load(f, main_content=False).content
    assert "Home" in everything and "Example Corp" in everything


def test_html_without_landmarks_still_drops_menus(tmp_path: Path) -> None:
    pytest.importorskip("bs4")
    f = tmp_path / "p.html"
    f.write_text("<body><nav>Menu</nav><div><p>Real content.</p></div><footer>Foot</footer></body>")
    content = load_html(f).content
    assert "Real content." in content and "Menu" not in content and "Foot" not in content
    only_nav = tmp_path / "n.html"
    only_nav.write_text("<body><nav>Just a menu</nav></body>")
    assert "Just a menu" in load_html(only_nav).content  # never an empty page


# ---------------------------------------------------------------------------
# PDF (pdfminer backend)
# ---------------------------------------------------------------------------


def _report_pdf(path: Path, *, scanned_page: bool = False) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import (
        BaseDocTemplate,
        Frame,
        Image,
        NextPageTemplate,
        PageBreak,
        PageTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
    )

    width, height = A4
    styles = getSampleStyleSheet()

    def furniture(canvas: Any, doc: Any) -> None:
        canvas.setFont("Helvetica", 8)
        canvas.drawString(40, height - 30, "ACME Annual Report 2026 - CONFIDENTIAL")
        canvas.drawRightString(width - 40, 25, f"Page {doc.page} of 3")

    half = (width - 100) / 2
    one = PageTemplate("one", [Frame(40, 50, width - 80, height - 100)], onPage=furniture)
    two = PageTemplate(
        "two",
        [Frame(40, 50, half, height - 100), Frame(60 + half, 50, half, height - 100)],
        onPage=furniture,
    )
    doc = BaseDocTemplate(str(path), pagesize=A4, pageTemplates=[one, two], title="ACME Annual Report")
    left = " ".join(f"LEFT{i:02d} the left column talks about Europe." for i in range(1, 41))
    right = " ".join(f"RIGHT{i:02d} the right column talks about Asia." for i in range(1, 41))
    rows = [["Region", "Q1", "Q2", "Total"], ["EMEA", "4.1", "4.6", "8.7"], ["APAC", "2.2", "2.9", "5.1"]]
    table = Table(rows)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey)]))
    story: list[Any] = [
        Paragraph("ACME Annual Report", styles["Title"]),
        Paragraph("1. Executive Summary", styles["Heading1"]),
        Paragraph("Revenue reached 48.2 million dollars in fiscal 2026.", styles["BodyText"]),
        Paragraph("1.1 Highlights", styles["Heading2"]),
        Paragraph("• Opened the Lisbon office", styles["BodyText"]),
        Paragraph("• Reduced churn to 3.1 percent", styles["BodyText"]),
        NextPageTemplate("two"),
        PageBreak(),
        Paragraph("2. Market Overview", styles["Heading1"]),
        Paragraph(left, styles["BodyText"]),
        Spacer(1, 6),
        Paragraph(right, styles["BodyText"]),
        NextPageTemplate("one"),
        PageBreak(),
        Paragraph("3. Financial Results", styles["Heading1"]),
        table,
        Spacer(1, 10),
        Paragraph("Note: figures are unaudited.", styles["BodyText"]),
    ]
    if scanned_page:
        from PIL import Image as PILImage

        picture = path.with_suffix(".png")
        PILImage.new("RGB", (500, 600), "white").save(picture)
        story += [PageBreak(), Image(str(picture), width=450, height=540)]
    doc.build(story)


def test_pdfminer_backend_structure(tmp_path: Path) -> None:
    pytest.importorskip("pdfminer")
    pytest.importorskip("reportlab")
    import re

    f = tmp_path / "report.pdf"
    _report_pdf(f)
    doc = load_pdf(f)
    content = doc.content

    assert doc.metadata["backend"] == "pdfminer" and doc.metadata["page_count"] == 3
    assert content.startswith("# ACME Annual Report\n")
    # headings, with the smaller one a level down
    assert "\n## 1. Executive Summary\n" in content
    assert "\n### 1.1 Highlights\n" in content
    assert "\n## 3. Financial Results\n" in content
    # bullets are one list
    assert "- Opened the Lisbon office\n- Reduced churn to 3.1 percent" in content
    # the two columns read left, then right
    markers = re.findall(r"(?:LEFT|RIGHT)\d\d", content)
    assert markers == [f"LEFT{i:02d}" for i in range(1, 41)] + [f"RIGHT{i:02d}" for i in range(1, 41)]
    # the table is a table
    assert (
        "| Region | Q1 | Q2 | Total |\n| --- | --- | --- | --- |\n"
        "| EMEA | 4.1 | 4.6 | 8.7 |\n| APAC | 2.2 | 2.9 | 5.1 |"
    ) in content
    # running header and footer are gone ...
    assert "CONFIDENTIAL" not in content and "of 3" not in content
    # ... unless asked for
    kept = load_pdf(f, strip_repeated=False).content
    assert kept.count("CONFIDENTIAL") == 3

    # chunks know their page
    pages = [c.metadata["page"] for c in chunk_document(doc)]
    assert pages == sorted(pages) and set(pages) == {1, 2, 3}
    table_chunk = next(c for c in chunk_document(doc) if "| EMEA |" in c.content)
    assert table_chunk.metadata["page"] == 3
    assert table_chunk.metadata["headers"] == ["ACME Annual Report", "3. Financial Results"]


def test_pdfminer_warns_about_a_scanned_page(tmp_path: Path) -> None:
    pytest.importorskip("pdfminer")
    pytest.importorskip("reportlab")
    pytest.importorskip("PIL")
    f = tmp_path / "scan.pdf"
    _report_pdf(f, scanned_page=True)
    with pytest.warns(RuntimeWarning, match=r"page\(s\) 4 have no text layer"):
        doc = load_pdf(f, strip_repeated=False)
    assert doc.metadata["pages_without_text"] == [4]


def test_narrow_text_columns_are_not_a_table(tmp_path: Path) -> None:
    pytest.importorskip("pdfminer")
    pytest.importorskip("reportlab")
    import re

    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph

    width, height = A4
    column = (width - 80 - 28) / 3
    frames = [Frame(40 + i * (column + 14), 50, column, height - 100) for i in range(3)]
    f = tmp_path / "news.pdf"
    doc = BaseDocTemplate(str(f), pagesize=A4, pageTemplates=[PageTemplate("three", frames)])
    text = " ".join(f"Sentence {i} of the newsletter is about the town fair." for i in range(1, 80))
    doc.build([Paragraph(text, getSampleStyleSheet()["BodyText"])])

    content = load_pdf(f).content
    assert "| ---" not in content
    assert [int(n) for n in re.findall(r"Sentence (\d+) of", content)] == list(range(1, 80))


def test_pdf_that_cannot_be_parsed_gives_an_empty_document(tmp_path: Path) -> None:
    pytest.importorskip("pdfminer")
    f = tmp_path / "broken.pdf"
    f.write_bytes(b"this is not a pdf")
    with pytest.warns(RuntimeWarning, match="failed to parse"):
        doc = load_pdf(f)
    assert doc.metadata["extraction_error"] and doc.metadata["page_offsets"] == []


# ---------------------------------------------------------------------------
# JSON, code, dispatch
# ---------------------------------------------------------------------------


def test_json_jsonl_and_code_become_fenced_blocks(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text('{"name": "loom", "tags": ["a", "b"]}')
    doc = load(tmp_path / "a.json")
    assert doc.content == '# a.json\n\n```json\n{\n  "name": "loom",\n  "tags": [\n    "a",\n    "b"\n  ]\n}\n```\n'
    assert doc.metadata["top_level"] == "dict" and doc.metadata["record_count"] == 2

    (tmp_path / "rows.jsonl").write_text('{"id": 1}\n\n{"id": 2}\n')
    rows = load(tmp_path / "rows.jsonl")
    assert '```json\n{"id": 1}\n{"id": 2}\n```' in rows.content
    assert rows.metadata["record_count"] == 2

    (tmp_path / "bad.json").write_text("{nope")
    with pytest.raises(ValueError, match="not valid JSON"):
        load(tmp_path / "bad.json")

    (tmp_path / "m.py").write_text("def f():\n    return '```'\n")
    code = load(tmp_path / "m.py")
    assert code.metadata["language"] == "python"
    assert code.content == "# m.py\n\n````python\ndef f():\n    return '```'\n````\n"
    assert {".pptx", ".json", ".py", ".rst", ".mdx"} <= SUPPORTED_EXTENSIONS


def test_load_rejects_unknown_extensions(tmp_path: Path) -> None:
    (tmp_path / "x.bin").write_bytes(b"\x00")
    with pytest.raises(ValueError, match="unsupported extension"):
        load(tmp_path / "x.bin")


# ---------------------------------------------------------------------------
# Folders, URLs, async
# ---------------------------------------------------------------------------


def _folder(root: Path) -> None:
    (root / "b.md").write_text("# B\n\nsecond")
    (root / "a.txt").write_text("first")
    (root / "notes.bin").write_bytes(b"\x00")
    (root / ".hidden.md").write_text("# no")
    (root / "sub").mkdir()
    (root / "sub" / "c.csv").write_text("x,y\n1,2\n")
    (root / "sub" / "draft.md").write_text("# draft")
    (root / ".git").mkdir()
    (root / ".git" / "config.md").write_text("# no")


def test_load_dir_walks_sorted_and_skips_what_it_should(tmp_path: Path) -> None:
    _folder(tmp_path)
    docs = load_dir(tmp_path, exclude=["sub/draft*"])
    assert [Path(d.metadata["source"]).name for d in docs] == ["a.txt", "b.md", "c.csv"]
    assert [Path(d.metadata["source"]).name for d in load_dir(tmp_path, glob="*.md")] == ["b.md"]
    lazy = iter_dir(tmp_path)
    assert next(lazy).metadata["format"] == "txt"  # a generator: one file at a time
    with pytest.raises(NotADirectoryError):
        load_dir(tmp_path / "a.txt")


def test_load_dir_error_modes(tmp_path: Path) -> None:
    (tmp_path / "good.md").write_text("# ok")
    (tmp_path / "bad.json").write_text("{nope")
    with pytest.warns(RuntimeWarning, match=r"skipped .*bad\.json"):
        assert len(load_dir(tmp_path)) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(load_dir(tmp_path, on_error="skip")) == 1
    with pytest.raises(ValueError, match="not valid JSON"):
        load_dir(tmp_path, on_error="raise")
    with pytest.raises(ValueError, match="on_error"):
        load_dir(tmp_path, on_error="explode")


def test_load_dir_passes_loader_options_per_extension(tmp_path: Path) -> None:
    (tmp_path / "t.csv").write_text("a;b\n1;2\n")
    (doc,) = load_dir(tmp_path, options={".csv": {"delimiter": ","}})
    assert doc.metadata["column_count"] == 1


@pytest.fixture
def site(tmp_path: Path) -> Any:
    (tmp_path / "page").write_text("<html><title>T</title><body><main><p>Served page.</p></main></body></html>")
    (tmp_path / "data.csv").write_text("a,b\n1,2\n")
    (tmp_path / "big.txt").write_text("x" * 5000)
    types = {"/page": "text/html; charset=utf-8", "/data.csv": "application/octet-stream", "/big.txt": "text/plain"}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = (tmp_path / self.path.lstrip("/")).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", types[self.path])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_load_url(site: str) -> None:
    pytest.importorskip("bs4")
    page = load_url(f"{site}/page")
    assert page.metadata["format"] == "html" and page.metadata["source"] == f"{site}/page"
    assert "Served page." in page.content
    data = load_url(f"{site}/data.csv")  # a generic content type: the extension decides
    assert data.metadata["format"] == "csv" and "| a | b |" in data.content
    with pytest.raises(ValueError, match="larger than max_bytes"):
        load_url(f"{site}/big.txt", max_bytes=1000)
    for bad in ("file:///etc/passwd", "ftp://example.com/x", "not a url"):
        with pytest.raises(ValueError, match="http"):
            load_url(bad)


@pytest.mark.anyio
async def test_aload(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# A\n\nbody")
    assert (await aload(tmp_path / "a.md")).content == "# A\n\nbody"


# ---------------------------------------------------------------------------
# Indexing again
# ---------------------------------------------------------------------------


class _CountingEmbedder(HashEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.texts = 0

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.texts += len(texts)
        return await super().embed_batch(texts)

    async def embed(self, text: str) -> list[float]:
        self.texts += 1
        return await super().embed(text)


def _long_markdown(sections: int) -> str:
    return "# Doc\n\n" + "\n\n".join(
        f"## Part {i}\n\n" + f"Sentence about topic {i}. " * 30 for i in range(sections)
    )


@pytest.mark.anyio
async def test_unchanged_file_is_not_embedded_again(tmp_path: Path) -> None:
    f = tmp_path / "doc.md"
    f.write_text(_long_markdown(4))
    embedder = _CountingEmbedder()
    store = InMemoryVectorStore(embedder=embedder)

    ids = await index_document(f, store)
    embedded = embedder.texts
    assert embedded >= len(ids) > 3
    assert await index_document(f, store) == ids
    assert embedder.texts == embedded  # nothing embedded the second time
    await index_document(f, store, skip_unchanged=False)
    assert embedder.texts > embedded
    assert await store.count() == len(ids)

    stored = await store.get_by_ids(ids)
    assert all(c.metadata["source"] == str(f) and c.metadata["format"] == "md" for c in stored)
    assert all("start_index" in c.metadata and c.metadata["chunk_count"] == len(ids) for c in stored)


@pytest.mark.anyio
async def test_changed_file_replaces_its_chunks_and_drops_the_tail(tmp_path: Path) -> None:
    f = tmp_path / "doc.md"
    f.write_text(_long_markdown(90))  # more chunks than one look-up batch
    store = InMemoryVectorStore(embedder=HashEmbedder())
    before = await index_document(f, store)
    assert len(before) > 64

    f.write_text(_long_markdown(2).replace("topic", "subject"))
    after = await index_document(f, store)
    assert len(after) < len(before) and after == before[: len(after)]
    assert await store.count() == len(after)
    assert all("subject" in c.content or c.content.startswith("#") for c in await store.get_by_ids(after))

    f.write_text("")
    assert await index_document(f, store) == []
    assert await store.count() == 0


@pytest.mark.anyio
async def test_index_chunks_with_your_own_chunking() -> None:
    store = InMemoryVectorStore(embedder=HashEmbedder())
    doc = Document(content="alpha beta gamma delta", metadata={"source": "mem://a"})
    chunks = chunk_document(doc, RecursiveChunker(12, 0))
    ids = await index_chunks(doc, chunks, store)
    assert len(ids) == len(chunks) == await store.count()
    assert await index_chunks(doc, chunk_document(doc, RecursiveChunker(12, 0)), store) == ids


@pytest.mark.anyio
async def test_index_directory_reports_and_reruns(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# A\n\nalpha")
    (tmp_path / "b.txt").write_text("beta")
    (tmp_path / "bad.json").write_text("{nope")
    embedder = _CountingEmbedder()
    store = InMemoryVectorStore(embedder=embedder)

    with pytest.warns(RuntimeWarning, match=r"bad\.json"):
        report = await index_directory(tmp_path, store)
    assert sorted(Path(p).name for p in report.indexed) == ["a.md", "b.txt"]
    assert list(map(lambda p: Path(p).name, report.failed)) == ["bad.json"]
    assert "not valid JSON" in next(iter(report.failed.values()))
    assert report.chunk_count == await store.count() == 2

    embedded = embedder.texts
    again = await index_directory(tmp_path, store, on_error="skip")
    assert again.indexed == report.indexed and embedder.texts == embedded
    with pytest.raises(ValueError, match="not valid JSON"):
        await index_directory(tmp_path, store, on_error="raise")
    only = await index_directory(tmp_path, store, glob="*.md")
    assert [Path(p).name for p in only.indexed] == ["a.md"]


@pytest.mark.anyio
async def test_index_document_from_a_url(site: str) -> None:
    pytest.importorskip("bs4")
    store = InMemoryVectorStore(embedder=HashEmbedder())
    ids = await index_document(f"{site}/page", store)
    (stored,) = await store.get_by_ids(ids)
    assert stored.metadata["source"] == f"{site}/page" and "Served page." in stored.content


def test_json_round_trip_of_chunk_metadata() -> None:
    # every metadata value a chunker writes is plain JSON (stores keep it as such)
    text = "# T\n\n| a | b |\n|---|---|\n" + "\n".join(f"| {i} | {i} |" for i in range(80))
    for piece in MarkdownChunker(200, 0).split(text):
        assert json.loads(json.dumps(piece.metadata)) == piece.metadata


# ---------------------------------------------------------------------------
# Found in review
# ---------------------------------------------------------------------------


def test_chunkers_stay_linear_on_hostile_input() -> None:
    import time

    started = time.perf_counter()
    assert len(MarkdownChunker().split("word " * 100_000)) > 500  # one 500 kB line
    SentenceChunker().split("a" + "." * 80_000 + "b")
    MarkdownChunker().split("<table>" * 20_000 + " prose here. " * 50)
    MarkdownChunker().split("".join(f"## S{i}\n\n```py\nx = {i}\n```\n\n" for i in range(4000)))
    assert time.perf_counter() - started < 5  # each of these took 10-50 s


def test_headings_stay_with_the_long_prose_under_them() -> None:
    text = "# Guide\n\n## Installation\n\n" + "A sentence in a long paragraph. " * 31
    chunks = MarkdownChunker().split(text)
    assert chunks[0].content.startswith("# Guide\n\n## Installation\n\nA sentence")
    assert all(len(c.content) <= 800 for c in chunks)
    assert all(text[c.metadata["start_index"] : c.metadata["end_index"]] == c.content for c in chunks)
    body = text.split("\n\n", 2)[2].split()
    assert sum(c.content.count("sentence") for c in chunks) >= body.count("sentence")


def test_a_fence_with_an_info_string_does_not_close_a_block() -> None:
    text = "```python\ncode\n```python\nstill code\n```\n# Real heading\n\ntext\n"
    chunks = MarkdownChunker().split(text)
    assert [c.metadata["headers"] for c in chunks] == [[], ["Real heading"]]


def test_token_chunker_edge_cases() -> None:
    pytest.importorskip("tiktoken")
    assert "".join(c.content for c in TokenChunker(1, 0).split("tokenization unbelievable")) == (
        "tokenization unbelievable"
    )
    assert TokenChunker().split("\n\n\n") == []


def test_header_stripping_leaves_content_alone(tmp_path: Path) -> None:
    pytest.importorskip("pdfminer")
    pytest.importorskip("reportlab")
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

    styles = getSampleStyleSheet()

    def build(name: str, pages: list[list[tuple[str, str]]]) -> str:
        story: list[Any] = []
        for page in pages:
            story += [Paragraph(text, styles[style]) for style, text in page] + [PageBreak()]
        f = tmp_path / name
        SimpleDocTemplate(str(f), pagesize=A4, title="Ledger").build(story)
        return load_pdf(f).content

    # two pages that end alike: too few pages to call anything furniture
    two = build("two.pdf", [
        [("Heading1", "Chapter 1"), ("BodyText", "Sales were good."), ("BodyText", "Total: 100 USD")],
        [("Heading1", "Chapter 2"), ("BodyText", "Sales were better."), ("BodyText", "Total: 250 USD")],
    ])
    assert "Total: 100 USD" in two and "Total: 250 USD" in two and "Chapter 2" in two
    # a heading that opens most pages is still a heading
    five = build("five.pdf", [
        [("Heading1", "Results"), ("BodyText", f"Finding number {i} is described here.")]
        for i in range(5)
    ])
    assert five.count("## Results") == 5


def test_html_keeps_sections_named_after_cookies(tmp_path: Path) -> None:
    pytest.importorskip("bs4")
    f = tmp_path / "p.html"
    f.write_text(
        '<main><h2 id="cookies">Cookies</h2><p>How cookies work.</p>'
        '<section id="gdpr-compliance"><h2>GDPR</h2><p>What the law says.</p></section>'
        '<div id="cookie-consent-banner">Accept all</div></main>'
    )
    content = load_html(f).content
    assert "## Cookies" in content and "What the law says." in content
    assert "Accept all" not in content


def test_docx_text_box_is_not_read_twice_and_lists_restart(tmp_path: Path) -> None:
    docx = pytest.importorskip("docx")
    from docx.oxml import parse_xml

    d = docx.Document()
    para = d.add_paragraph("Before box. ")
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    mc = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'
    box = f"<w:p {ns}><w:r><w:t>BOXTEXT</w:t></w:r></w:p>"
    para.runs[0]._r.append(parse_xml(
        f"<mc:AlternateContent {mc} {ns}><mc:Choice Requires=\"wps\">{box}</mc:Choice>"
        f"<mc:Fallback>{box}</mc:Fallback></mc:AlternateContent>"
    ))
    para.add_run("After box.")
    d.add_paragraph("Bullet", style="List Bullet")
    d.add_paragraph("First", style="List Number")
    f = tmp_path / "b.docx"
    d.save(str(f))
    content = load_docx(f).content
    assert "Before box. After box." in content and "BOXTEXT" not in content
    assert "- Bullet\n1. First" in content


def test_excel_keeps_precision_and_empty_formula_results(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    import zipfile

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["a", "b", "c"])
    ws.append([12345678901.23, "=A2*2", '=IF(A2>5,"","big")'])
    f = tmp_path / "t.xlsx"
    wb.save(f)
    # give B2 a saved value, as a workbook saved by Excel has, and C2 an empty one
    patched = tmp_path / "saved.xlsx"
    with zipfile.ZipFile(f) as src, zipfile.ZipFile(patched, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                xml = data.decode()
                xml = xml.replace("<f>A2*2</f><v></v>", "<f>A2*2</f><v>24691357802.46</v>")
                xml = xml.replace("<f>A2*2</f><v />", "<f>A2*2</f><v>24691357802.46</v>")
                data = xml.encode()
            dst.writestr(item, data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "no saved value" warning
        content = load_excel(patched).content
    assert "| 12345678901.23 | 24691357802.46 |  |" in content


def test_load_url_rejects_what_it_cannot_read(tmp_path: Path) -> None:
    (tmp_path / "pic").write_bytes(b"\x89PNG\r\n")
    (tmp_path / "odd").write_text("plain words")

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            image = self.path.startswith("/pic")
            body = (tmp_path / ("pic" if image else "odd")).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png" if image else "text/x-thing; charset=utf8mb4")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with pytest.raises(ValueError, match="image/png"):
            load_url(f"{base}/pic")
        # an unknown text type is read as text; an unknown charset is ignored
        assert "plain words" in load_url(f"{base}/odd%00%2F..%2Fname").content
    finally:
        server.shutdown()


@pytest.mark.anyio
async def test_ids_follow_the_file_not_the_spelling_of_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "doc.md").write_text(f"# {name}\n\nbody of {name}")
    store = InMemoryVectorStore(embedder=HashEmbedder())

    monkeypatch.chdir(tmp_path / "one")
    first = await index_document("doc.md", store)
    assert await index_document(str(tmp_path / "one" / "doc.md"), store) == first  # same file
    monkeypatch.chdir(tmp_path / "two")
    second = await index_document("doc.md", store)  # same spelling, another file
    assert set(first).isdisjoint(second)
    assert await store.count() == len(first) + len(second)

    # documents without a source are told apart by their content
    a = Document(content="alpha", metadata={})
    b = Document(content="beta", metadata={})
    ids_a = await index_chunks(a, chunk_document(a), store)
    ids_b = await index_chunks(b, chunk_document(b), store)
    assert set(ids_a).isdisjoint(ids_b)


@pytest.mark.anyio
async def test_reindex_notices_metadata_and_missing_chunks(tmp_path: Path) -> None:
    f = tmp_path / "doc.md"
    f.write_text(_long_markdown(6))
    embedder = _CountingEmbedder()
    store = InMemoryVectorStore(embedder=embedder)
    doc = load(f)
    chunks = chunk_document(doc)
    ids = await index_chunks(doc, chunks, store)
    assert "document_hash" not in chunks[0].metadata  # the caller's chunks are untouched

    doc.metadata["title"] = "Renamed"
    await index_chunks(doc, chunk_document(doc), store)
    assert (await store.get_by_ids(ids[:1]))[0].metadata["title"] == "Renamed"

    await store.delete([ids[2]])
    await index_chunks(doc, chunk_document(doc), store)
    assert await store.count() == len(ids)  # the missing chunk is back


@pytest.mark.anyio
async def test_an_unreadable_pdf_is_reported_not_indexed(tmp_path: Path) -> None:
    pytest.importorskip("pdfminer")
    (tmp_path / "bad.pdf").write_bytes(b"this is not a pdf")
    (tmp_path / "ok.md").write_text("# Fine")
    store = InMemoryVectorStore(embedder=HashEmbedder())
    with pytest.warns(RuntimeWarning):
        report = await index_directory(tmp_path, store)
    assert [Path(p).name for p in report.failed] == ["bad.pdf"]
    assert await store.count() == 1
