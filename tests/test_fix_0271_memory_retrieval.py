"""0.28.0: vector-store filters, chunking and text the loaders lost."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from loomflow.embeddings import HashEmbedder
from loomflow.loader import MarkdownChunker, TokenChunker, chunk_document, load
from loomflow.loader.base import Chunk
from loomflow.loader.pdf import _strip_repeated
from loomflow.vectorstore import ChromaVectorStore, FAISSVectorStore, InMemoryVectorStore

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize("factory", ["HNSW32", "Flat"])
async def test_faiss_search_during_compaction_returns_the_right_documents(factory: str) -> None:
    pytest.importorskip("faiss")
    store = FAISSVectorStore(HashEmbedder(64), index_factory_string=factory)
    n = 400
    await store.add([Chunk(content=f"doc{i}") for i in range(n)], ids=[f"i{i}" for i in range(n)])
    wanted = [f"doc{n - 1 - i}" for i in range(10)]
    *found, _ = await asyncio.gather(
        *[store.search(text, k=1) for text in wanted],
        store.delete([f"i{i}" for i in range(220)]),  # over half: compacts
    )
    assert [hits[0].chunk.content for hits in found] == wanted


@pytest.mark.parametrize("diversity", [None, 0.3])
async def test_faiss_tight_filter_finds_every_match(diversity: float | None) -> None:
    pytest.importorskip("faiss")
    embedder = HashEmbedder(32)
    chunks = [
        Chunk(content=f"d{i}", metadata={"tenant": "rare" if i < 5 else "big"}) for i in range(1500)
    ]
    found = []
    for store in (FAISSVectorStore(embedder), InMemoryVectorStore(embedder)):
        await store.add(chunks, ids=[c.content for c in chunks])
        hits = await store.search("q", k=4, filter={"tenant": "rare"}, diversity=diversity)
        found.append([(h.id, round(h.score, 4)) for h in hits])
    assert len(found[0]) == 4 and found[0] == found[1]


async def test_chroma_compares_ints_with_fractions(tmp_path: Path) -> None:
    pytest.importorskip("chromadb")
    values = [-3, -2, 0, 2, 3, 2.5, -2.5, "z"]
    stores = [
        InMemoryVectorStore(HashEmbedder(16)),
        ChromaVectorStore(HashEmbedder(16), persist_directory=str(tmp_path)),
    ]
    for store in stores:
        await store.add([Chunk(content=str(v), metadata={"y": v}) for v in values])
    conditions: list[Any] = [{"$nin": [2.5]}, {"$nin": ["z", -2.5]}]
    conditions += [{op: x} for op in ("$ne", "$gt", "$gte", "$lt", "$lte") for x in (2.5, -2.5, 2)]
    for condition in conditions:
        a, b = [
            sorted(h.chunk.content for h in await s.search("q", k=20, filter={"y": condition}))
            for s in stores
        ]
        assert a == b, condition


def test_token_chunker_reads_control_token_names_as_text() -> None:
    pytest.importorskip("tiktoken")
    try:
        chunks = TokenChunker().split("GPT stops at <|endoftext|> here.")
    except OSError as exc:  # the vocabulary is downloaded on first use
        pytest.skip(f"no tiktoken vocabulary: {exc}")
    assert "<|endoftext|>" in chunks[0].content


@pytest.mark.parametrize("length_function", [None, lambda s: len(s.encode())])
def test_minified_code_is_cut_to_size_without_losing_any(length_function: Any) -> None:
    line = "<i>value é</i>" * 2000
    text = f"# Big\n\n```xml\n{line}\n```\n"
    chunks = MarkdownChunker(500, 50, length_function=length_function).split(text)
    measure = length_function or len
    assert max(measure(c.content) for c in chunks) <= 500
    assert line in "".join(
        text[c.metadata["start_index"] : c.metadata["end_index"]] for c in chunks
    )


def test_one_line_file_loads_into_small_chunks(tmp_path: Path) -> None:
    path = tmp_path / "m.xml"
    path.write_text("<r>" + "<i>value</i>" * 5000 + "</r>")
    assert max(len(c.content) for c in chunk_document(load(path))) <= 800


def test_heading_with_many_spaces_is_fast() -> None:
    text = "# a" + " " * 40_000 + "b\n\nbody\n"
    started = time.perf_counter()
    MarkdownChunker().split(text)
    assert time.perf_counter() - started < 3


def test_pdf_furniture_goes_but_amounts_stay() -> None:
    pages = [
        ["ACME Corp", f"Customer {name}", "Consulting", f"Total due: ${total}", f"Page {n} of 3"]
        for n, (name, total) in enumerate((("Ann", "120.50"), ("Bo", "99.00"), ("Cy", "7,500.00")), 1)
    ]
    kept = _strip_repeated([list(p) for p in pages])
    assert [p[-1] for p in kept] == ["Total due: $120.50", "Total due: $99.00", "Total due: $7,500.00"]
    assert not any("ACME" in b or b.startswith("Page") for p in kept for b in p)


def test_docx_keeps_insertions_controls_fields_and_nested_tables(tmp_path: Path) -> None:
    docx = pytest.importorskip("docx")
    from docx.oxml import parse_xml

    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'

    def run(text: str) -> str:
        return f"<w:r><w:t>{text}</w:t></w:r>"

    document = docx.Document()
    for lead, xml in (
        ("Fee: ", f'<w:ins {ns} w:id="1" w:author="a">{run("NINE HUNDRED")}</w:ins>'),
        ("Name: ", f"<w:sdt {ns}><w:sdtContent>{run('CONTROL')}</w:sdtContent></w:sdt>"),
        ("Ref: ", f'<w:fldSimple {ns} w:instr="REF x">{run("FIELD")}</w:fldSimple>'),
        (
            "Kept",
            f'<w:del {ns} w:id="2" w:author="a"><w:r><w:delText>DELETED</w:delText></w:r></w:del>',
        ),
    ):
        document.add_paragraph(lead)._p.append(parse_xml(xml))
    block = f"<w:sdt {ns}><w:sdtContent><w:p>{run('BLOCK')}</w:p></w:sdtContent></w:sdt>"
    document.element.body.insert(0, parse_xml(block))
    cell = document.add_table(1, 1).cell(0, 0)
    cell.text = "outer"
    cell.add_table(1, 1).cell(0, 0).text = "NESTED"
    document.save(str(tmp_path / "a.docx"))
    content = load(tmp_path / "a.docx").content
    for text in ("BLOCK", "Fee: NINE HUNDRED", "Name: CONTROL", "Ref: FIELD", "| outer NESTED |"):
        assert text in content
    assert "DELETED" not in content


def test_pptx_line_break_separates_words(tmp_path: Path) -> None:
    pptx = pytest.importorskip("pptx")
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    paragraph = slide.shapes.add_textbox(0, 0, 9999, 9999).text_frame.paragraphs[0]
    paragraph.add_run().text = "Hello"
    paragraph.add_line_break()
    paragraph.add_run().text = "World"
    deck.save(str(tmp_path / "a.pptx"))
    assert "Hello World" in load(tmp_path / "a.pptx").content


def test_excel_keeps_small_numbers(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    for row in (["k", "v"], ["conc", 3.2e-11], ["sum", 0.1 + 0.2]):
        book.active.append(row)
    book.save(tmp_path / "a.xlsx")
    content = load(tmp_path / "a.xlsx").content
    assert "| conc | 3.2e-11 |" in content and "| sum | 0.3 |" in content


def test_csv_reads_a_very_long_field(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("a,b\n1," + "x" * 200_000 + "\n")
    assert "x" * 200_000 in load(tmp_path / "a.csv").content


def test_html_keeps_text_it_used_to_drop_or_join(tmp_path: Path) -> None:
    pytest.importorskip("bs4")
    path = tmp_path / "a.html"

    def read(html: str) -> str:
        path.write_text(f"<body>{html}</body>")
        return load(path).content

    assert "  - deep" in read("<ul><li>one</li><ul><li>deep</li></ul></ul>")
    assert "```\na = 1\nif a:\n    b\n```" in read(
        "<ul><li>Run<pre>a = 1\nif a:\n    b</pre></li></ul>"
    )
    assert "| T P |" in read("<table><tr><td><h1>T</h1><p>P</p></td></tr></table>")
    nested = read("<table><tr><td>o<table><tr><td>IN</td></tr></table></td></tr></table>")
    assert nested.count("IN") == 1
    assert "| Q |  |" in read("<table><tr><th colspan=2>Q</th></tr><tr><td>a</td><td>b</td></tr></table>")
    assert "deep text" in read("<div>" * 1500 + "deep text" + "</div>" * 1500)
