"""Document loaders + chunking.

Reads PDF, Word, PowerPoint, Excel, CSV / TSV, markdown, plain text,
HTML, JSON and source files into a normalized :class:`Document`
whose ``content`` is markdown text. From there, a chunker breaks the
document into LLM-friendly pieces:

* :class:`MarkdownChunker` — splits on heading boundaries, keeps
  tables and code blocks whole, and records the header trail in
  chunk metadata. The default for loaded documents.
* :class:`RecursiveChunker` — format-agnostic (LangChain-compatible
  behaviour); ``RecursiveChunker.for_language("python")`` for code.
* :class:`SentenceChunker` — sentence-boundary chunks for QA-style
  RAG.
* :class:`TokenChunker` — chunk by token count (``tiktoken`` or a
  Hugging Face tokenizer).
* :class:`SemanticChunker` — new chunk where the meaning shifts
  (needs an embedder).

One-liner usage::

    from loomflow.loader import load, chunk_document

    doc = load("research.pdf")              # auto-detect format
    chunks = chunk_document(doc)            # MarkdownChunker; adds page, title, source

A folder or a URL::

    from loomflow.loader import load_dir, load_url

    docs = load_dir("handbook/")
    doc = load_url("https://example.com/post")

Or pick the loader and chunker explicitly::

    from loomflow.loader import load_pdf, RecursiveChunker

    doc = load_pdf("research.pdf", backend="docling")
    chunks = RecursiveChunker(chunk_size=800, chunk_overlap=100).split(doc.content)

Optional dependencies
---------------------

The PDF / DOCX / PowerPoint / Excel / HTML loaders are gated behind
extras so the framework's base install stays lean::

    pip install 'loomflow[loader]'              # all of the light ones
    pip install 'loomflow[loader-pdf]'          # pdfminer.six (text layer)
    pip install 'loomflow[loader-pdf-docling]'  # docling: tables, scans (heavy)
    pip install 'loomflow[loader-pdf-unstructured]'  # unstructured (heavy)
    pip install 'loomflow[loader-docx]'         # python-docx
    pip install 'loomflow[loader-pptx]'         # python-pptx
    pip install 'loomflow[loader-excel]'        # openpyxl
    pip install 'loomflow[loader-html]'         # beautifulsoup4
    pip install 'loomflow[loader-token]'        # tiktoken

Each loader raises a helpful :class:`ImportError` if its dependency
is missing.
"""

from .base import Chunk, Document
from .chunking import (
    Chunker,
    MarkdownChunker,
    RecursiveChunker,
    SemanticChunker,
    SentenceChunker,
    TokenChunker,
    achunk_document,
    chunk,
    chunk_document,
    sentence_spans,
    split_sentences,
    token_counter,
)
from .code import load_code, load_json
from .csv import load_csv, load_tsv
from .dispatch import (
    SUPPORTED_EXTENSIONS,
    aload,
    aload_dir,
    aload_url,
    iter_dir,
    iter_files,
    load,
    load_dir,
    load_url,
)
from .docx import load_docx
from .excel import load_excel
from .html import load_html
from .pdf import load_pdf
from .pptx import load_pptx
from .text import load_markdown, load_text

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "Chunk",
    "Chunker",
    "Document",
    "MarkdownChunker",
    "RecursiveChunker",
    "SemanticChunker",
    "SentenceChunker",
    "TokenChunker",
    "achunk_document",
    "aload",
    "aload_dir",
    "aload_url",
    "chunk",
    "chunk_document",
    "iter_dir",
    "iter_files",
    "load",
    "load_code",
    "load_csv",
    "load_dir",
    "load_docx",
    "load_excel",
    "load_html",
    "load_json",
    "load_markdown",
    "load_pdf",
    "load_pptx",
    "load_text",
    "load_tsv",
    "load_url",
    "sentence_spans",
    "split_sentences",
    "token_counter",
]
