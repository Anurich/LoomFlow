"""Chunking strategies for splitting documents into LLM-friendly pieces.

Five strategies, picked by what your downstream RAG / context
window needs:

* :class:`RecursiveChunker` — the format-agnostic default. Splits on
  a hierarchy of separators (paragraph → line → sentence → word) so
  semantic boundaries survive when possible. The same algorithm
  LangChain's ``RecursiveCharacterTextSplitter`` uses.
  :meth:`RecursiveChunker.for_language` gives it the separators of a
  programming language.
* :class:`MarkdownChunker` — splits on heading boundaries (``#``,
  ``##``, … and underlined headings). Each chunk's metadata records
  the trail of parent headers. Fenced code blocks and tables are kept
  whole; one too long for a chunk is split by line / by row, with the
  fence or the table header repeated in every piece. Use this for the
  markdown the loaders produce.
* :class:`SentenceChunker` — sentence-boundary chunks. Use for
  QA-style RAG where each chunk should answer one short question.
* :class:`TokenChunker` — chunk by token count (``tiktoken`` by
  default, or a Hugging Face tokenizer). Use when you need tight
  control over context-window fit.
* :class:`SemanticChunker` — starts a new chunk where the meaning
  shifts, measured with an embedder. Costs one embedding per
  sentence.

Defaults
--------

The character chunkers default to ``chunk_size=800`` characters with
``chunk_overlap=100`` (12.5% overlap). Override per-chunker as
needed, or pass ``length_function=`` (see :func:`token_counter`) to
measure size in tokens instead of characters.

``chunk_size`` is a hard upper bound for the character chunkers: no
chunk is ever longer. (The one exception: a piece of a split table
or code block also carries the repeated header / fence lines, which
are counted, so it exceeds the bound only when those plus a single
row don't fit.) ``chunk_overlap`` is an upper bound too, and
overlap is made of *whole pieces* (words, sentences, paragraphs —
whatever the text was split on), never a cut through the middle of
one. Consecutive chunks therefore share up to ``chunk_overlap``
characters, and share nothing when the piece at the boundary is
itself longer than ``chunk_overlap``. Only :class:`TokenChunker`
overlaps by a set number of tokens.

Where a chunk came from
-----------------------

Every chunk's metadata carries ``start_index`` and ``end_index``:
the character span of the source text the chunk covers
(``text[start_index:end_index]``). For most chunks that slice *is*
the chunk's content; a piece of a split table or code block adds the
repeated header / fence lines around it. :func:`chunk_document`
additionally copies the document's metadata onto each chunk and, for
a PDF, the page the chunk starts on.

Convenience factory: :func:`chunk` picks a strategy by name::

    from loomflow.loader import chunk

    pieces = chunk(text, strategy="recursive", chunk_size=800)
    pieces = chunk(text, strategy="markdown")
    pieces = chunk(text, strategy="sentence", chunk_size=400)
    pieces = chunk(text, strategy="token", chunk_size=512)
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from ..embeddings._vectors import cosine as _cosine
from .base import Chunk, Document

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

# 800 characters is about 200 tokens: small enough to retrieve
# precisely, large enough to hold a paragraph.
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100

#: ``(start, end)`` character offsets into the text being split.
Span = tuple[int, int]
LengthFunction = Callable[[str], int]


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Chunker(Protocol):
    """Anything with a ``split(text) -> list[Chunk]`` method."""

    def split(self, text: str, *, source: str = "") -> list[Chunk]:
        ...


def _check_sizes(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be < chunk_size")


def _trim(text: str, span: Span) -> Span:
    """``span`` without its leading / trailing whitespace."""
    start, end = span
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def token_counter(tokenizer: Any = "cl100k_base") -> LengthFunction:
    """A ``length_function`` that counts tokens.

    Pass it to :class:`RecursiveChunker`, :class:`MarkdownChunker` or
    :class:`SentenceChunker` to make ``chunk_size`` / ``chunk_overlap``
    token counts while still splitting on paragraphs, sentences and
    words::

        chunker = MarkdownChunker(256, 32, length_function=token_counter())

    ``tokenizer`` is a ``tiktoken`` encoding name (the default,
    ``"cl100k_base"``), a ``tiktoken`` encoding, a Hugging Face
    ``tokenizers.Tokenizer`` or a ``transformers`` tokenizer.
    """
    resolved = _resolve_tokenizer(tokenizer)

    def count(text: str) -> int:
        return len(_token_starts(resolved, text)[1])

    return count


def _resolve_tokenizer(tokenizer: Any) -> Any:
    if not isinstance(tokenizer, str):
        return tokenizer
    try:
        import tiktoken  # type: ignore[import-not-found, import-untyped]
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "tiktoken is required to count tokens. "
            "Install with: pip install 'loomflow[loader-token]', or pass "
            "your own tokenizer."
        ) from exc
    return tiktoken.get_encoding(tokenizer)


def _token_starts(tokenizer: Any, text: str) -> tuple[str, list[int]]:
    """Tokenize ``text``; return the text the offsets refer to and the
    character offset each token starts at."""
    if hasattr(tokenizer, "decode_with_offsets"):  # tiktoken
        # A document may mention "<|endoftext|>": that is text here, not
        # a control token (tiktoken raises on it by default).
        tokens = tokenizer.encode(text, disallowed_special=())
        decoded, offsets = tokenizer.decode_with_offsets(tokens)
        return decoded, list(offsets)
    encoding = None
    encode = getattr(tokenizer, "encode", None)
    if encode is not None:  # Hugging Face ``tokenizers.Tokenizer``
        try:
            encoding = encode(text, add_special_tokens=False)
        except TypeError:
            encoding = None
    offsets = getattr(encoding, "offsets", None)
    if offsets is not None:
        return text, [int(start) for start, _ in offsets]
    if callable(tokenizer):  # ``transformers`` fast tokenizer
        mapping = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )["offset_mapping"]
        return text, [int(start) for start, _ in mapping]
    raise TypeError(
        "unsupported tokenizer: pass a tiktoken encoding (or its name), a "
        "Hugging Face tokenizers.Tokenizer, or a transformers fast tokenizer"
    )


# ---------------------------------------------------------------------------
# RecursiveChunker — format-agnostic default
# ---------------------------------------------------------------------------

# Hierarchy of separators, ordered most-semantic-first. The
# splitter prefers paragraph breaks; falls back to line breaks,
# then sentence terminators, then whitespace. Same hierarchy
# LangChain's RecursiveCharacterTextSplitter uses.
_DEFAULT_SEPARATORS: tuple[str, ...] = (
    "\n\n",   # paragraph
    "\n",     # line
    ". ",     # sentence (period + space)
    "! ",
    "? ",
    "; ",
    ", ",
    " ",      # word
    "",       # character (last resort)
)

_TAIL: tuple[str, ...] = ("\n\n", "\n", " ", "")

# Per-language separators: a piece starts at one of these (a class,
# a function, a block), so a definition stays with its body.
_LANGUAGE_SEPARATORS: dict[str, tuple[str, ...]] = {
    "python": ("\nclass ", "\nasync def ", "\ndef ", "\n\tdef ", "\n    def ", "\n    async def "),
    "javascript": ("\nfunction ", "\nasync function ", "\nexport ", "\nclass ", "\nconst ", "\nlet ", "\nvar ", "\nif ", "\nfor ", "\nwhile ", "\nswitch "),
    "typescript": ("\nenum ", "\ninterface ", "\nnamespace ", "\ntype ", "\nfunction ", "\nasync function ", "\nexport ", "\nclass ", "\nconst ", "\nlet ", "\nvar ", "\nif ", "\nfor ", "\nwhile ", "\nswitch "),
    "java": ("\nclass ", "\ninterface ", "\nenum ", "\npublic ", "\nprotected ", "\nprivate ", "\nstatic ", "\nif ", "\nfor ", "\nwhile ", "\nswitch "),
    "go": ("\nfunc ", "\ntype ", "\nvar ", "\nconst ", "\nif ", "\nfor ", "\nswitch "),
    "rust": ("\nfn ", "\npub fn ", "\nimpl ", "\nstruct ", "\nenum ", "\ntrait ", "\nmod ", "\nconst ", "\nlet ", "\nif ", "\nwhile ", "\nfor ", "\nmatch "),
    "c": ("\nstruct ", "\nenum ", "\ntypedef ", "\nstatic ", "\nvoid ", "\nint ", "\nfloat ", "\ndouble ", "\nchar ", "\nif ", "\nfor ", "\nwhile ", "\nswitch "),
    "cpp": ("\nclass ", "\nstruct ", "\nnamespace ", "\ntemplate ", "\nenum ", "\nstatic ", "\nvoid ", "\nint ", "\nfloat ", "\ndouble ", "\nif ", "\nfor ", "\nwhile ", "\nswitch "),
    "csharp": ("\nnamespace ", "\nclass ", "\ninterface ", "\nenum ", "\nstruct ", "\npublic ", "\nprotected ", "\nprivate ", "\ninternal ", "\nstatic ", "\nif ", "\nfor ", "\nforeach ", "\nwhile ", "\nswitch "),
    "ruby": ("\nmodule ", "\nclass ", "\ndef ", "\nif ", "\nunless ", "\nwhile ", "\nfor ", "\ndo ", "\nbegin "),
    "php": ("\nnamespace ", "\nclass ", "\ninterface ", "\ntrait ", "\nfunction ", "\npublic ", "\nprotected ", "\nprivate ", "\nif ", "\nforeach ", "\nwhile ", "\nswitch "),
    "sql": ("\nCREATE ", "\nALTER ", "\nDROP ", "\nINSERT ", "\nUPDATE ", "\nDELETE ", "\nSELECT ", "\nWITH ", "\ncreate ", "\nalter ", "\ndrop ", "\ninsert ", "\nupdate ", "\ndelete ", "\nselect ", "\nwith "),
    "shell": ("\nfunction ", "\nif ", "\nfor ", "\nwhile ", "\ncase "),
}
_LANGUAGE_ALIASES = {
    "py": "python", "js": "javascript", "jsx": "javascript", "ts": "typescript",
    "tsx": "typescript", "golang": "go", "rs": "rust", "h": "c", "c++": "cpp",
    "cc": "cpp", "hpp": "cpp", "cs": "csharp", "rb": "ruby", "sh": "shell",
    "bash": "shell", "zsh": "shell",
}


class RecursiveChunker:
    """Recursive character splitter — the format-agnostic default.

    Produces chunks of at most ``chunk_size`` characters. Splits on
    a hierarchy of separators (paragraph → line → sentence → word →
    char), trying to preserve semantic boundaries.

    ``chunk_overlap`` is the most a chunk may repeat from the end of
    the previous one. The repeated text is always whole pieces at the
    level the text was split on, so the actual overlap is anywhere
    from 0 to ``chunk_overlap`` characters: text split into words
    overlaps by close to the full amount, while paragraphs longer
    than ``chunk_overlap`` do not overlap at all.

    ``separators`` may be customised. If none of them can break a
    run of text down to ``chunk_size`` (say ``["\\n\\n", " "]`` and a
    500-character token), the run is cut every ``chunk_size``
    characters, so the size bound holds whatever the separators.

    ``keep_separator`` says which side of a cut the separator stays
    on: ``"end"`` (the default) leaves it at the end of the piece
    before the cut, ``"start"`` puts it at the start of the piece
    after it — what you want when the separator opens something
    (``"\\ndef "``). :meth:`for_language` sets that up for code.

    ``length_function`` measures a piece; the default is ``len``
    (characters). Pass :func:`token_counter` to size chunks in
    tokens. A chunk's measured length is the sum of its pieces',
    which for tokens is the true count or slightly above it, so the
    bound still holds.

    Each chunk's metadata has ``start_index`` / ``end_index``, the
    span of ``text`` it covers; ``text[start_index:end_index]`` is the
    chunk's content.
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        separators: Sequence[str] = _DEFAULT_SEPARATORS,
        *,
        keep_separator: str = "end",
        length_function: LengthFunction | None = None,
    ) -> None:
        _check_sizes(chunk_size, chunk_overlap)
        if keep_separator not in ("end", "start"):
            raise ValueError("keep_separator must be 'end' or 'start'")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = list(separators)
        self.keep_separator = keep_separator
        self.length_function = length_function

    @classmethod
    def for_language(
        cls,
        language: str,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        *,
        length_function: LengthFunction | None = None,
    ) -> RecursiveChunker:
        """A chunker for source code in ``language``.

        Cuts before a class or function definition first, then before
        other statements, then at blank lines, lines and words, so a
        definition stays with its body whenever it fits. Languages:
        python, javascript, typescript, java, go, rust, c, cpp,
        csharp, ruby, php, sql, shell (and common short names such as
        ``py``, ``ts``, ``sh``).
        """
        key = _LANGUAGE_ALIASES.get(language.lower(), language.lower())
        if key not in _LANGUAGE_SEPARATORS:
            known = ", ".join(sorted(_LANGUAGE_SEPARATORS))
            raise ValueError(f"unknown language {language!r}; expected one of: {known}")
        return cls(
            chunk_size,
            chunk_overlap,
            (*_LANGUAGE_SEPARATORS[key], *_TAIL),
            keep_separator="start",
            length_function=length_function,
        )

    # -- measuring ---------------------------------------------------

    def _len(self, text: str, start: int, end: int) -> int:
        if self.length_function is None:
            return end - start
        return self.length_function(text[start:end])

    # -- splitting ---------------------------------------------------

    def split(self, text: str, *, source: str = "") -> list[Chunk]:
        return [
            Chunk(
                content=text[start:end],
                metadata={
                    "source": source,
                    "index": i,
                    "chunk_size": end - start,
                    "start_index": start,
                    "end_index": end,
                    "strategy": "recursive",
                },
            )
            for i, (start, end) in enumerate(self.split_spans(text))
        ]

    def split_spans(self, text: str, start: int = 0, end: int | None = None) -> list[Span]:
        """The chunks of ``text[start:end]`` as ``(start, end)`` offsets
        into ``text``, whitespace-trimmed, empty ones dropped."""
        stop = len(text) if end is None else end
        if start >= stop:
            return []
        spans = (_trim(text, s) for s in self._recursive(text, start, stop, self.separators))
        return [s for s in spans if s[0] < s[1]]

    def _pieces(self, text: str, start: int, end: int, separator: str) -> list[Span]:
        """Cut ``text[start:end]`` at every ``separator``; pieces are
        contiguous, so joining them reproduces the text."""
        cuts: list[int] = []
        at = text.find(separator, start, end)
        while at != -1 and at + len(separator) <= end:
            cut = at + len(separator) if self.keep_separator == "end" else at
            if start < cut < end:
                cuts.append(cut)
            at = text.find(separator, at + len(separator), end)
        bounds = [start, *cuts, end]
        return [(a, b) for a, b in zip(bounds, bounds[1:], strict=False) if a < b]

    def _recursive(
        self, text: str, start: int, end: int, separators: Sequence[str]
    ) -> list[Span]:
        """Split ``text[start:end]`` into chunks of at most ``chunk_size``.

        LangChain's ``RecursiveCharacterTextSplitter`` algorithm: split
        on the first separator present, merge consecutive small pieces
        back up to ``chunk_size`` (with overlap made of whole pieces),
        and recurse into any piece that is still too long using the
        finer separators — or, when none is left, cut it to size.
        """
        separator = separators[-1] if separators else ""
        finer: Sequence[str] = []
        for i, sep in enumerate(separators):
            if sep == "" or text.find(sep, start, end) != -1:
                separator, finer = sep, separators[i + 1 :]
                break
        if not separator:
            return self._hard_cut(text, start, end, self.chunk_overlap)
        chunks: list[Span] = []
        small: list[tuple[int, int, int]] = []
        for a, b in self._pieces(text, start, end, separator):
            size = self._len(text, a, b)
            if size <= self.chunk_size:
                small.append((a, b, size))
                continue
            chunks.extend(self._merge(small))
            small = []
            if finer:
                chunks.extend(self._recursive(text, a, b, finer))
            else:
                # No separator left can shorten it (custom separators
                # without ""): cut it hard, so ``chunk_size`` stays a
                # real upper bound.
                chunks.extend(self._hard_cut(text, a, b, 0))
        chunks.extend(self._merge(small))
        return chunks

    def _hard_cut(self, text: str, start: int, end: int, overlap: int) -> list[Span]:
        """Cut a run no separator can break into windows of at most
        ``chunk_size``, each starting ``overlap`` before the last one
        ended."""
        spans: list[Span] = []
        at = start
        while at < end:
            stop = self._fit(text, at, end, self.chunk_size)
            spans.append((at, stop))
            if stop >= end:
                break
            back = stop
            if overlap:
                back = stop - self._fit_back(text, at + 1, stop, overlap)
            at = max(back, at + 1)
        return spans

    def _fit(self, text: str, start: int, end: int, limit: int) -> int:
        """Largest ``stop`` with ``text[start:stop]`` no longer than
        ``limit`` (at least one character)."""
        if self.length_function is None:
            return min(end, start + limit)
        if self._len(text, start, end) <= limit:
            return end
        lo, hi = start + 1, end
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._len(text, start, mid) <= limit:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _fit_back(self, text: str, start: int, end: int, limit: int) -> int:
        """How many characters at the end of ``text[start:end]`` measure
        at most ``limit``."""
        if self.length_function is None:
            return min(limit, end - start)
        lo, hi = 0, end - start
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._len(text, end - mid, end) <= limit:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _merge(self, pieces: list[tuple[int, int, int]]) -> list[Span]:
        """Merge pieces into chunks of at most ``chunk_size``; each new
        chunk starts with the previous one's last pieces, up to
        ``chunk_overlap`` (whole pieces, never mid-word — so no overlap
        at all when the last piece alone is longer than
        ``chunk_overlap``)."""
        chunks: list[Span] = []
        current: list[tuple[int, int, int]] = []
        total = 0
        for piece in pieces:
            size = piece[2]
            if current and total + size > self.chunk_size:
                chunks.append((current[0][0], current[-1][1]))
                # Drop pieces from the front until what remains fits
                # as overlap and leaves room for the next piece.
                while current and (
                    total > self.chunk_overlap or total + size > self.chunk_size
                ):
                    total -= current.pop(0)[2]
            current.append(piece)
            total += size
        if current:
            chunks.append((current[0][0], current[-1][1]))
        return chunks


# ---------------------------------------------------------------------------
# MarkdownChunker — heading-aware
# ---------------------------------------------------------------------------


_HEADING_RE = re.compile(r"^(#{1,6})[^\S\n]+(\S(?:.*\S)?)[^\S\n]*$", re.MULTILINE)
# An underlined heading: one line of text, then a line of ``=`` (level
# 1) or ``-`` (level 2), with a blank line (or the start) above it.
_SETEXT_RULE_RE = re.compile(r"(=+|-{2,})[ \t]*\Z")
_SETEXT_NOT_TITLE = re.compile(r"\s*(?:#{1,6}\s|[-*+>|]|\d+[.)]\s|```|~~~)")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})", re.MULTILINE)
_TABLE_RULE_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_HTML_TABLE_OPEN_RE = re.compile(r"<table\b", re.IGNORECASE)
_HTML_TABLE_CLOSE_RE = re.compile(r"</table\s*>", re.IGNORECASE)


def _fenced_ranges(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` offsets of fenced code blocks (CommonMark: a
    fence closes on a line of the same character, at least as long;
    an unclosed fence runs to the end)."""
    ranges: list[tuple[int, int]] = []
    open_at: int | None = None
    fence = ""
    for m in _FENCE_RE.finditer(text):
        marker = m.group(1)
        if open_at is None:
            open_at, fence = m.start(), marker
        elif marker[0] == fence[0] and len(marker) >= len(fence):
            line_end = text.find("\n", m.end())
            stop = len(text) if line_end == -1 else line_end
            if text[m.end() : stop].strip():
                continue  # a closing fence carries nothing after it
            ranges.append((open_at, stop))
            open_at = None
    if open_at is not None:
        ranges.append((open_at, len(text)))
    return ranges


def _overlaps(ranges: list[Span], start: int, end: int) -> list[Span]:
    """The members of ``ranges`` (sorted, not overlapping each other)
    that overlap ``[start, end)``."""
    first = bisect.bisect_right(ranges, (start, start)) - 1
    if first < 0 or ranges[first][1] <= start:
        first += 1
    found: list[Span] = []
    for lo, hi in ranges[first:]:
        if lo >= end:
            break
        found.append((lo, hi))
    return found


def _setext_headings(text: str) -> list[tuple[int, int, str]]:
    """``(start, level, title)`` of every underlined heading: a line
    of text with a blank line (or the start) above it and a line of
    ``=`` or ``-`` below. One pass over the lines."""
    found: list[tuple[int, int, str]] = []
    lines = _line_spans(text, 0, len(text))
    for i in range(1, len(lines)):
        a, b = lines[i]
        if b - a < 1 or text[a] not in "=-":
            continue
        rule = _SETEXT_RULE_RE.match(text, a, b)
        if rule is None:
            continue
        ta, tb = lines[i - 1]
        title = text[ta:tb]
        if not title.strip() or _SETEXT_NOT_TITLE.match(title):
            continue
        if i >= 2 and text[lines[i - 2][0] : lines[i - 2][1]].strip():
            continue  # the last line of a paragraph, not a title
        found.append((ta, 1 if text[a] == "=" else 2, title.strip()))
    return found


def _line_spans(text: str, start: int, end: int) -> list[Span]:
    """The lines of ``text[start:end]``, each without its newline."""
    spans: list[Span] = []
    at = start
    while at < end:
        nl = text.find("\n", at, end)
        stop = end if nl == -1 else nl
        spans.append((at, stop))
        at = stop + 1
    return spans


def _heading_prefix(text: str, *, single: bool = False) -> int:
    """How many characters of ``text`` are opening headings (``#``
    lines, underlined titles and the blank lines between them);
    ``single`` stops after the first heading."""
    lines = _line_spans(text, 0, len(text))
    i = 0
    done = 0
    while i < len(lines):
        a, b = lines[i]
        line = text[a:b]
        if not line.strip():
            i += 1
        elif _HEADING_RE.match(line):
            i += 1
            done += 1
        elif (
            i + 1 < len(lines)
            and _SETEXT_RULE_RE.match(text, lines[i + 1][0], lines[i + 1][1])
            and not _SETEXT_NOT_TITLE.match(line)
        ):
            i += 2
            done += 1
        else:
            break
        if single and done:
            break
    if not done:
        return 0
    return lines[i][0] if i < len(lines) else len(text)


class _Unit:
    """One piece of a section on its way to becoming a chunk: a span
    of the source and, for a rewrapped table / code piece, the content
    that replaces the plain slice."""

    __slots__ = ("start", "end", "content", "block")

    def __init__(
        self, start: int, end: int, content: str | None = None, block: str | None = None
    ) -> None:
        self.start = start
        self.end = end
        self.content = content
        self.block = block


class MarkdownChunker:
    """Split markdown on heading boundaries.

    Each chunk corresponds to one section: the heading line plus
    its content up to (but not including) the next heading. Both
    ``# Title`` headings and underlined ones (``Title`` over a line of
    ``===`` or ``---``) count. A section longer than ``chunk_size`` is
    split further, block by block:

    * **Prose** goes through :class:`RecursiveChunker`.
    * **A fenced code block** stays whole when it fits. A longer one
      is split between lines (inside a line only when that line alone
      is too long, as in minified files), and every piece is wrapped in the
      block's own fence (with its language), so each is valid
      markdown on its own.
    * **A table** stays whole when it fits. A longer one is split
      between rows, and every piece starts with the table's header
      rows. (An HTML ``<table>`` is kept whole when it fits and split
      as prose otherwise.)

    Small neighbouring pieces are merged back up to ``chunk_size``,
    so a sentence introducing a code block stays with it.

    A heading with nothing under it (a title followed directly by a
    sub-heading, say) is not emitted as a chunk of its own — a bare
    heading retrieves well and answers nothing. It is prepended to
    the next section's chunk instead, so the content carries its
    heading trail in the text as well as in the metadata.

    Each chunk's metadata records ``headers``, the trail of parent
    headers (the path from the document root to this section), and
    ``start_index`` / ``end_index``, the span of the source it covers.
    A piece of a split table or code block also has ``block``
    (``"table"`` / ``"code"``); its content is that span plus the
    repeated header / fence lines.

    Use this for markdown produced by the loaders — it preserves
    the document's hierarchy.
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        *,
        length_function: LengthFunction | None = None,
    ) -> None:
        _check_sizes(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_function = length_function
        self._fallback = RecursiveChunker(
            chunk_size, chunk_overlap, length_function=length_function
        )

    def _len(self, value: str) -> int:
        return len(value) if self.length_function is None else self.length_function(value)

    def split(self, text: str, *, source: str = "") -> list[Chunk]:
        if not text:
            return []
        fenced = _fenced_ranges(text)
        sections = self._merge_heading_only(text, self._sections(text, fenced))
        chunks: list[Chunk] = []
        for headers, start, end in sections:
            if not text[start:end].strip():
                continue
            if self._len(text[start:end]) <= self.chunk_size:
                units = [_Unit(start, end)]
                strategy = "markdown"
            else:
                units = self._split_section(text, start, end, fenced)
                strategy = "markdown+recursive"
            for unit in units:
                content = unit.content if unit.content is not None else text[unit.start : unit.end]
                metadata: dict[str, Any] = {
                    "source": source,
                    "index": len(chunks),
                    "chunk_size": len(content),
                    "start_index": unit.start,
                    "end_index": unit.end,
                    "headers": list(headers),
                    "strategy": strategy,
                }
                if unit.block is not None:
                    metadata["block"] = unit.block
                chunks.append(Chunk(content=content, metadata=metadata))
        return chunks

    # -- sections ----------------------------------------------------

    @staticmethod
    def _headings(text: str, fenced: list[Span]) -> list[tuple[int, int, str]]:
        """``(start, level, title)`` of every heading outside a code
        block, in document order."""

        def in_code(at: int) -> bool:
            return bool(_overlaps(fenced, at, at + 1))

        found = [
            (m.start(), len(m.group(1)), m.group(2))
            for m in _HEADING_RE.finditer(text)
            if not in_code(m.start())
        ]
        found += [heading for heading in _setext_headings(text) if not in_code(heading[0])]
        return sorted(found)

    def _sections(self, text: str, fenced: list[Span]) -> list[tuple[list[str], int, int]]:
        """``(headers, start, end)`` per section, where ``headers`` is
        the path of header strings from the root to the section."""
        headings = self._headings(text, fenced)
        if not headings:
            return [([], 0, len(text))]
        sections: list[tuple[list[str], int, int]] = []
        if headings[0][0] > 0 and text[: headings[0][0]].strip():
            sections.append(([], 0, headings[0][0]))
        stack: list[tuple[int, str]] = []
        for i, (start, level, title) in enumerate(headings):
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            end = headings[i + 1][0] if i + 1 < len(headings) else len(text)
            sections.append(([t for _, t in stack], start, end))
        return sections

    @staticmethod
    def _merge_heading_only(
        text: str, sections: list[tuple[list[str], int, int]]
    ) -> list[tuple[list[str], int, int]]:
        """Fold sections that are nothing but a heading into the
        section that follows (which keeps its own header trail). A
        trailing heading with nothing after it stays as it is, so no
        text is ever dropped."""
        merged: list[tuple[list[str], int, int]] = []
        pending: tuple[list[str], int, int] | None = None
        for headers, start, end in sections:
            body = text[start:end]
            if headers:
                body = body[_heading_prefix(body, single=True) :]
            if headers and not body.strip():
                pending = (headers, pending[1] if pending else start, end)
                continue
            merged.append((headers, pending[1] if pending else start, end))
            pending = None
        if pending:
            merged.append(pending)
        return merged

    # -- a section too long for one chunk ----------------------------

    def _split_section(
        self, text: str, start: int, end: int, fenced: list[Span]
    ) -> list[_Unit]:
        units: list[_Unit] = []
        for kind, a, b in self._blocks(text, start, end, fenced):
            # A bare heading right above a block that has to be split
            # rides on the block's first piece, not alone in a chunk.
            lead: _Unit | None = None
            if kind in ("code", "table") and units and self._heading_only(text, units[-1]):
                lead = units[-1]
            if kind == "prose":
                units.extend(self._split_prose(text, a, b))
            elif self._len(text[a:b]) <= self.chunk_size:
                units.append(_Unit(a, b))
            elif kind == "code":
                pieces = self._split_code(text, a, b, lead)
                units[-1 if lead and pieces and pieces[0].start == lead.start else len(units) :] = pieces
            elif kind == "table":
                pieces = self._split_table(text, a, b, lead)
                units[-1 if lead and pieces and pieces[0].start == lead.start else len(units) :] = pieces
            else:  # an HTML table too long to keep whole
                units.extend(_Unit(s, e) for s, e in self._fallback.split_spans(text, a, b))
        return self._pack(text, units)

    def _split_prose(self, text: str, start: int, end: int) -> list[_Unit]:
        """Prose through the recursive chunker. Headings that open it
        stay on the first chunk of what follows: that chunk is cut
        shorter to make room, instead of the headings standing alone."""
        spans = self._fallback.split_spans(text, start, end)
        body = start + _heading_prefix(text[start:end])
        if body == start or body >= end or not text[body:end].strip() or len(spans) < 2:
            return [_Unit(s, e) for s, e in spans]
        room = self.chunk_size - self._len(text[start:body])
        if room < self.chunk_size // 2:  # the headings leave too little: keep them apart
            return [_Unit(s, e) for s, e in spans]
        rest = self._fallback.split_spans(text, body, end)
        if not rest:
            return [_Unit(s, e) for s, e in spans]
        first = rest[0]
        if self._len(text[start : first[1]]) > self.chunk_size:
            # Re-cut the first chunk so its opening piece fits beside the headings.
            tighter = RecursiveChunker(
                room, min(self.chunk_overlap, room - 1), length_function=self.length_function
            )
            rest = [*tighter.split_spans(text, first[0], first[1]), *rest[1:]]
            first = rest[0]
        return [_Unit(start, first[1]), *(_Unit(s, e) for s, e in rest[1:])]

    def _blocks(
        self, text: str, start: int, end: int, fenced: list[Span]
    ) -> list[tuple[str, int, int]]:
        """Cut ``text[start:end]`` into prose, code, table and HTML
        table blocks, in order."""
        special: list[tuple[str, int, int]] = [
            ("code", max(lo, start), min(hi, end)) for lo, hi in _overlaps(fenced, start, end)
        ]
        code = [(a, b) for _, a, b in special]

        def free(a: int, b: int) -> bool:
            return not _overlaps(code, a, b)

        lines = _line_spans(text, start, end)
        i = 0
        while i < len(lines) - 1:
            a, b = lines[i]
            row = text[a:b]
            if (
                "|" in row
                and _TABLE_RULE_RE.match(text[lines[i + 1][0] : lines[i + 1][1]])
                and "|" in text[lines[i + 1][0] : lines[i + 1][1]]
                and free(a, lines[i + 1][1])
            ):
                j = i + 2
                while j < len(lines) and "|" in text[lines[j][0] : lines[j][1]] and free(*lines[j]):
                    j += 1
                special.append(("table", a, lines[j - 1][1]))
                i = j
            else:
                i += 1
        at = start
        while True:
            opened = _HTML_TABLE_OPEN_RE.search(text, at, end)
            closed = _HTML_TABLE_CLOSE_RE.search(text, opened.end(), end) if opened else None
            if opened is None or closed is None:
                break  # no table, or one that never closes: nothing further can close either
            if free(opened.start(), closed.end()):
                special.append(("html", opened.start(), closed.end()))
            at = closed.end()
        special.sort(key=lambda block: block[1])
        blocks: list[tuple[str, int, int]] = []
        at = start
        for kind, a, b in special:
            if a > at and text[at:a].strip():
                blocks.append(("prose", at, a))
            blocks.append((kind, a, b))
            at = b
        if at < end and text[at:end].strip():
            blocks.append(("prose", at, end))
        return blocks

    @staticmethod
    def _heading_only(text: str, unit: _Unit) -> bool:
        if unit.content is not None or unit.block is not None:
            return False
        lines = [line for line in text[unit.start : unit.end].split("\n") if line.strip()]
        return bool(lines) and all(_HEADING_RE.match(line) for line in lines)

    def _groups(
        self, text: str, lines: list[Span], budget: int, first_budget: int | None = None
    ) -> list[Span]:
        """Group consecutive lines into runs measuring at most
        ``budget`` (a single longer line is a run of its own); the
        first run may have a smaller budget."""
        groups: list[Span] = []
        first = 0
        limit = budget if first_budget is None else first_budget
        for i in range(1, len(lines) + 1):
            if i == len(lines) or self._len(text[lines[first][0] : lines[i][1]]) > limit:
                groups.append((lines[first][0], lines[i - 1][1]))
                first = i
                limit = budget
        return groups

    def _pieces(self, text: str, start: int, end: int, budget: int, size: int) -> list[Span]:
        """``text[start:end]`` whole when it measures at most
        ``budget``, else cut into pieces of at most ``size``, at a word
        where one ends in the second half of the piece."""
        if self._len(text[start:end]) <= budget:
            return [(start, end)]
        cutter = RecursiveChunker(size, 0, length_function=self.length_function)
        pieces: list[Span] = []
        at = start
        while at < end:
            stop = cutter._fit(text, at, end, size)
            if stop < end:
                space = text.rfind(" ", at + (stop - at) // 2, stop)
                stop = space + 1 if space != -1 else stop
            pieces.append((at, stop))
            at = stop
        return pieces

    def _split_code(
        self, text: str, start: int, end: int, lead: _Unit | None = None
    ) -> list[_Unit]:
        lines = _line_spans(text, start, end)
        opening = text[lines[0][0] : lines[0][1]]
        marker = _FENCE_RE.match(opening)
        fence = marker.group(1) if marker else "```"
        closed = len(lines) > 1 and text[lines[-1][0] : lines[-1][1]].strip().startswith(fence)
        body = lines[1:-1] if closed else lines[1:]
        if not body:  # nothing to split between: cut it like prose
            return [_Unit(s, e) for s, e in self._fallback.split_spans(text, start, end)]
        closing = fence[0] * len(fence)
        budget = max(1, self.chunk_size - self._len(opening) - self._len(closing) - 2)
        prefix = text[lead.start : lead.end].rstrip() + "\n\n" if lead else ""
        room = budget - self._len(prefix)
        if room < budget // 2:  # the heading leaves too little: keep it apart
            prefix, lead, room = "", None, budget
        # A line over the budget is cut too: a minified file is one line.
        body = [piece for a, b in body for piece in self._pieces(text, a, b, budget, room)]
        units = [
            _Unit(a, b, f"{opening}\n{text[a:b]}\n{closing}", "code")
            for a, b in self._groups(text, body, budget, room)
        ]
        if lead and units:
            units[0] = _Unit(lead.start, units[0].end, prefix + (units[0].content or ""), "code")
        return units

    def _split_table(
        self, text: str, start: int, end: int, lead: _Unit | None = None
    ) -> list[_Unit]:
        lines = _line_spans(text, start, end)
        header = text[lines[0][0] : lines[1][1]]
        rows = lines[2:]
        if not rows:  # header rows only: cut them like prose
            return [_Unit(s, e) for s, e in self._fallback.split_spans(text, start, end)]
        budget = max(1, self.chunk_size - self._len(header) - 1)
        room = budget - (self._len(text[lead.start : start]) if lead else 0)
        if room < budget // 2:  # the heading leaves too little: keep it apart
            lead, room = None, budget
        units: list[_Unit] = []
        for n, (a, b) in enumerate(self._groups(text, rows, budget, room)):
            if n == 0:
                units.append(_Unit(lead.start if lead else start, b, None, "table"))
            else:
                units.append(_Unit(a, b, f"{header}\n{text[a:b]}", "table"))
        return units

    def _pack(self, text: str, units: list[_Unit]) -> list[_Unit]:
        """Merge neighbouring plain pieces while they fit together."""
        packed: list[_Unit] = []
        for unit in units:
            last = packed[-1] if packed else None
            if (
                last is not None
                and last.content is None
                and unit.content is None
                and last.block is None
                and unit.block is None
                and unit.start >= last.start
                and self._len(text[last.start : unit.end]) <= self.chunk_size
            ):
                last.end = max(last.end, unit.end)
            else:
                packed.append(unit)
        return packed


# ---------------------------------------------------------------------------
# SentenceChunker
# ---------------------------------------------------------------------------


# A possible sentence boundary: terminator(s), any closing quotes /
# brackets, then whitespace — or a CJK full stop, which ends a
# sentence with or without a following space.
_BOUNDARY_RE = re.compile(
    r"(?<![.!?…])(?P<end>[.!?…]++[\"'”’»)\]]*+)(?P<gap>\s+)"
    r"|(?<![。！？])(?P<cjk>[。！？]++[”’」』）]*+)(?P<cjk_gap>\s*)"
)

# Abbreviations whose trailing period does not end a sentence.
_ABBREVIATIONS = frozenset(
    {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "rev",
        "gen", "col", "lt", "sgt", "capt", "gov", "sen", "rep", "hon",
        "vs", "cf", "al", "ca", "approx", "est", "viz",
        "e.g", "i.e", "eg", "ie", "a.m", "p.m",
        "fig", "figs", "eq", "eqs", "sec", "ch", "vol", "pp", "ed", "eds",
        "inc", "ltd", "co", "corp", "dept", "univ", "no", "nos",
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
        "oct", "nov", "dec",
    }
)
# The word a period closes (back to whitespace / an opening bracket).
_LAST_WORD_RE = re.compile(r"[^\s(\[\"'“‘«]+\Z")
# Dotted acronyms: "U.S", "e.g", "Ph.D" (the final period is the
# candidate boundary itself).
_DOTTED_ACRONYM_RE = re.compile(r"(?:[^\W\d_]{1,2}\.)+[^\W\d_]{1,2}\Z")
# These end a sentence when the next one starts with a capital
# ("…apples, pears, etc. The rest…") but not otherwise.
_SOFT_ABBREVIATIONS = frozenset({"etc", "no", "nos", "co", "inc", "ltd", "corp", "est"})


def _is_sentence_break(text: str, match: re.Match[str]) -> bool:
    """Decide whether a boundary candidate really ends a sentence."""
    if match.group("cjk") is not None:
        return True
    end = match.group("end")
    following = text[match.end() : match.end() + 1]
    if not following:
        return False  # trailing whitespace, nothing follows
    if not end.startswith(".") or len(end.rstrip("\"'”’»)]")) > 1:
        return True  # "!", "?", "…", "?!", "..." always end one
    # A single period: look at the word it closes.
    word_match = _LAST_WORD_RE.search(
        text, max(0, match.start() - 32), match.start()
    )
    word = word_match.group(0) if word_match else ""
    lowered = word.lower()
    if lowered in _SOFT_ABBREVIATIONS:
        return following.isupper()
    if lowered in _ABBREVIATIONS or _DOTTED_ACRONYM_RE.match(word):
        return False
    # An initial ("J. K. Rowling", "U. S."): one capital letter.
    if len(word) == 1 and word.isalpha() and word.isupper():
        return False
    # A list number at the start of a line ("1. First item").
    if word.isdigit() and len(word) <= 3 and word_match is not None:
        preceding = text[: word_match.start()].rstrip(" \t")
        if not preceding or preceding.endswith("\n"):
            return False
    return True


def sentence_spans(text: str) -> list[Span]:
    """The sentences of ``text`` as ``(start, end)`` offsets, each
    without surrounding whitespace. See :func:`split_sentences`."""
    spans: list[Span] = []
    start = 0
    for match in _BOUNDARY_RE.finditer(text):
        if not _is_sentence_break(text, match):
            continue
        boundary = match.end("end") if match.group("end") is not None else match.end("cjk")
        span = _trim(text, (start, boundary))
        if span[0] < span[1]:
            spans.append(span)
        start = match.end()
    tail = _trim(text, (start, len(text)))
    if tail[0] < tail[1]:
        spans.append(tail)
    return spans


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences.

    A sentence ends at ``.``, ``!``, ``?`` or ``…`` (plus any closing
    quote / bracket) followed by whitespace, or at a CJK full stop
    (``。！？``) with or without whitespace. The next sentence may
    start with anything — an uppercase or lowercase letter in any
    script, a digit, a quote or a bracket — so text that isn't
    capitalised English prose still splits. Periods after common
    abbreviations (``Dr.``, ``e.g.``, ``Fig.``) and single-letter
    initials don't split.
    """
    return [text[start:end] for start, end in sentence_spans(text)]


class SentenceChunker:
    """Sentence-boundary chunks.

    Splits into sentences with :func:`split_sentences` — terminators
    (``.``, ``!``, ``?``, ``…``, CJK ``。！？``) followed by whitespace,
    whatever the next sentence starts with (any script, any case,
    digits, quotes, brackets), skipping common abbreviations and
    initials. Greedily packs sentences up to ``chunk_size``
    characters. Each new chunk starts with the previous chunk's last
    whole sentences, as many as fit in ``chunk_overlap`` characters —
    possibly none, when the last sentence is longer than that.

    A chunk is a slice of the source (``start_index`` / ``end_index``
    in its metadata), so whatever stood between two sentences — a
    space, a paragraph break, nothing at all in Chinese or Japanese —
    is kept as it was.

    Best for QA-style RAG where each chunk should answer one short
    question.
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        *,
        length_function: LengthFunction | None = None,
    ) -> None:
        _check_sizes(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_function = length_function
        # A sentence longer than a chunk is split at word (then
        # character) boundaries instead of becoming an oversized chunk.
        self._splitter = RecursiveChunker(
            chunk_size, 0, (" ", ""), length_function=length_function
        )

    def _len(self, text: str, start: int, end: int) -> int:
        if self.length_function is None:
            return end - start
        return self.length_function(text[start:end])

    def split(self, text: str, *, source: str = "") -> list[Chunk]:
        return [
            Chunk(
                content=text[start:end],
                metadata={
                    "source": source,
                    "index": i,
                    "chunk_size": end - start,
                    "start_index": start,
                    "end_index": end,
                    "strategy": "sentence",
                },
            )
            for i, (start, end) in enumerate(self.split_spans(text))
        ]

    def _pieces(self, text: str) -> list[Span]:
        pieces: list[Span] = []
        for start, end in sentence_spans(text):
            if self._len(text, start, end) <= self.chunk_size:
                pieces.append((start, end))
            else:
                pieces.extend(self._splitter.split_spans(text, start, end))
        return pieces

    def split_spans(self, text: str) -> list[Span]:
        """The chunks of ``text`` as ``(start, end)`` offsets."""
        return self._pack(text, self._pieces(text), breaks=frozenset())

    def _pack(self, text: str, pieces: list[Span], breaks: frozenset[int]) -> list[Span]:
        """Pack sentences into chunks; ``breaks`` are the indexes of
        sentences that must start a new chunk."""
        chunks: list[Span] = []
        current: list[Span] = []
        for n, piece in enumerate(pieces):
            if current and (
                n in breaks or self._len(text, current[0][0], piece[1]) > self.chunk_size
            ):
                chunks.append((current[0][0], current[-1][1]))
                # Overlap: the last whole sentences that fit in
                # ``chunk_overlap`` and still leave room for this one.
                keep: list[Span] = []
                for previous in reversed(current):
                    if (
                        self._len(text, previous[0], current[-1][1]) > self.chunk_overlap
                        or self._len(text, previous[0], piece[1]) > self.chunk_size
                    ):
                        break
                    keep.insert(0, previous)
                current = keep
            current.append(piece)
        if current:
            chunks.append((current[0][0], current[-1][1]))
        return chunks


# ---------------------------------------------------------------------------
# TokenChunker
# ---------------------------------------------------------------------------


class TokenChunker:
    """Chunk by token count.

    Each chunk is at most ``chunk_size`` TOKENS (not characters)
    with up to ``chunk_overlap`` tokens of overlap. Use this when you
    need tight control over context-window fit (embedding models
    have hard token limits — text-embedding-3-large is 8191).

    ``tokenizer`` picks the tokenizer: ``None`` uses the ``tiktoken``
    encoding named by ``encoding``; or pass a ``tiktoken`` encoding, a
    Hugging Face ``tokenizers.Tokenizer`` or a ``transformers`` fast
    tokenizer, so chunks are sized for the embedding model you use.

    With ``respect_words=True`` (the default) a chunk never starts or
    ends inside a word: a boundary that falls mid-word moves back to
    the start of that word, so such a chunk is a few tokens shorter
    than ``chunk_size``. When no word starts in the second half of
    the window (one very long "word"), the window is cut where it
    ends. Pass ``False`` for windows of exactly ``chunk_size``
    tokens.

    Each chunk's metadata has ``token_count`` and ``start_index`` /
    ``end_index``, the span of the source it covers.

    The default tokenizer requires ``tiktoken``:
    ``pip install 'loomflow[loader-token]'``.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        encoding: str = "cl100k_base",  # GPT-4 / 4o / 4.1 default
        *,
        tokenizer: Any = None,
        respect_words: bool = True,
    ) -> None:
        _check_sizes(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding_name = encoding
        self.tokenizer = tokenizer
        self.respect_words = respect_words

    def split(self, text: str, *, source: str = "") -> list[Chunk]:
        if not text:
            return []
        if self.tokenizer is None:
            try:
                import tiktoken  # type: ignore[import-not-found, import-untyped]
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "tiktoken is required for TokenChunker. "
                    "Install with: pip install 'loomflow[loader]'"
                ) from exc
            tokenizer = tiktoken.get_encoding(self.encoding_name)
            name = self.encoding_name
        else:
            tokenizer = self.tokenizer
            name = str(getattr(tokenizer, "name", None) or type(tokenizer).__name__)

        # Cut on character boundaries: decoding a token slice that
        # splits a multi-byte character produced U+FFFD. Each token's
        # character offset maps a token window to a slice of the text
        # (a character shared by two tokens goes to the later chunk
        # too, never half of it).
        decoded, starts = _token_starts(tokenizer, text)
        total = len(starts)
        if not total:
            return []
        starts.append(len(decoded))

        def mid_word(token: int) -> bool:
            at = starts[token]
            return 0 < at < len(decoded) and decoded[at - 1].isalnum() and decoded[at].isalnum()

        chunks: list[Chunk] = []
        first = 0
        while first < total:
            last = min(first + self.chunk_size, total)
            if self.respect_words and last < total:
                moved = last
                floor = first + max(1, self.chunk_size // 2)
                while moved > floor and mid_word(moved):
                    moved -= 1
                if not mid_word(moved):
                    last = moved
            content = decoded[starts[first] : starts[last]]
            if content.strip():
                chunks.append(
                    Chunk(
                        content=content,
                        metadata={
                            "source": source,
                            "index": len(chunks),
                            "chunk_size": len(content),
                            "start_index": starts[first],
                            "end_index": starts[last],
                            "token_count": last - first,
                            "encoding": name,
                            "strategy": "token",
                        },
                    )
                )
            if last >= total:
                break
            following = max(last - self.chunk_overlap, first + 1)
            if self.respect_words:
                # Start the overlap on a word too (never past ``last``).
                moved = following
                while moved < last and mid_word(moved):
                    moved += 1
                if not mid_word(moved):
                    following = moved
            first = following
        return chunks


# ---------------------------------------------------------------------------
# SemanticChunker
# ---------------------------------------------------------------------------


class SemanticChunker:
    """Start a new chunk where the meaning shifts.

    Embeds every sentence (together with ``window`` neighbours on each
    side, which smooths out one-off sentences), measures how far each
    one is from the next, and starts a new chunk at the largest jumps:
    those above the ``breakpoint_percentile``-th percentile of all the
    jumps in the text. ``chunk_size`` stays a hard upper bound, so a
    long run without a jump is still cut, at a sentence boundary.

    It costs one embedding per sentence, and on ordinary documents it
    is not reliably better than :class:`RecursiveChunker` or
    :class:`MarkdownChunker`; it earns its cost on text with no
    structure to split on (transcripts, long unformatted prose).

    ``embedder`` is any Loomflow embedder (``embed_batch``). Embedding
    is async, so use :meth:`asplit`; :meth:`split` is the same call for
    code that isn't async and raises inside a running event loop.
    """

    def __init__(
        self,
        embedder: Any,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        *,
        breakpoint_percentile: float = 90.0,
        window: int = 1,
        length_function: LengthFunction | None = None,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if not 0 < breakpoint_percentile < 100:
            raise ValueError("breakpoint_percentile must be between 0 and 100")
        if window < 0:
            raise ValueError("window must be >= 0")
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.breakpoint_percentile = breakpoint_percentile
        self.window = window
        self._packer = SentenceChunker(chunk_size, 0, length_function=length_function)

    async def asplit(self, text: str, *, source: str = "") -> list[Chunk]:
        pieces = self._packer._pieces(text)
        breaks: frozenset[int] = frozenset()
        if len(pieces) > 2:
            windows = [
                text[pieces[max(0, i - self.window)][0] : pieces[min(len(pieces) - 1, i + self.window)][1]]
                for i in range(len(pieces))
            ]
            vectors = await self.embedder.embed_batch(windows)
            jumps = [
                1.0 - _cosine(vectors[i], vectors[i + 1]) for i in range(len(vectors) - 1)
            ]
            ordered = sorted(jumps)
            rank = min(len(ordered) - 1, int(len(ordered) * self.breakpoint_percentile / 100))
            threshold = ordered[rank]
            breaks = frozenset(
                i + 1 for i, jump in enumerate(jumps) if jump >= threshold and jump > 0
            )
        return [
            Chunk(
                content=text[start:end],
                metadata={
                    "source": source,
                    "index": i,
                    "chunk_size": end - start,
                    "start_index": start,
                    "end_index": end,
                    "strategy": "semantic",
                },
            )
            for i, (start, end) in enumerate(self._packer._pack(text, pieces, breaks))
        ]

    def split(self, text: str, *, source: str = "") -> list[Chunk]:
        import asyncio

        import anyio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return anyio.run(lambda: self.asplit(text, source=source))
        raise RuntimeError(
            "SemanticChunker.split() can't run inside an event loop; "
            "use `await chunker.asplit(text)`"
        )


# ---------------------------------------------------------------------------
# Whole documents
# ---------------------------------------------------------------------------

# Document metadata that describes the file, not a chunk of it.
_DOCUMENT_ONLY = frozenset({"page_offsets"})


def _document_chunks(document: Document, chunks: list[Chunk]) -> list[Chunk]:
    """Put the document's metadata, and the page, on its chunks."""
    inherited = {k: v for k, v in document.metadata.items() if k not in _DOCUMENT_ONLY}
    pages = document.metadata.get("page_offsets")
    for piece in chunks:
        own = piece.metadata
        if not own.get("source"):
            own.pop("source", None)
        piece.metadata = {**inherited, **own}
        start = own.get("start_index")
        if pages and isinstance(start, int):
            piece.metadata["page"] = max(1, bisect.bisect_right(pages, start))
            last = max(start, int(own.get("end_index", start)) - 1)
            page_end = max(1, bisect.bisect_right(pages, last))
            if page_end != piece.metadata["page"]:
                piece.metadata["page_end"] = page_end
    return chunks


def chunk_document(document: Document, chunker: Chunker | None = None) -> list[Chunk]:
    """Chunk a loaded :class:`Document`, keeping track of where each
    chunk came from.

    Splits ``document.content`` with ``chunker`` (default:
    :class:`MarkdownChunker`, since every loader produces markdown)
    and copies the document's metadata — ``source``, ``format``,
    ``title`` … — onto each chunk. For a PDF each chunk also gets
    ``page``, the page it starts on, and ``page_end`` when it runs
    onto a later one.

    ::

        doc = load("report.pdf")
        for piece in chunk_document(doc):
            print(piece.metadata["page"], piece.metadata["headers"])
    """
    used = chunker if chunker is not None else MarkdownChunker()
    source = str(document.metadata.get("source", ""))
    return _document_chunks(document, used.split(document.content, source=source))


async def achunk_document(document: Document, chunker: Chunker | None = None) -> list[Chunk]:
    """:func:`chunk_document` off the event loop. A chunker with an
    ``asplit`` method (:class:`SemanticChunker`) is awaited; any other
    runs in a worker thread."""
    import anyio.to_thread

    used = chunker if chunker is not None else MarkdownChunker()
    source = str(document.metadata.get("source", ""))
    asplit = getattr(used, "asplit", None)
    if asplit is not None:
        chunks = await asplit(document.content, source=source)
    else:
        chunks = await anyio.to_thread.run_sync(
            lambda: used.split(document.content, source=source)
        )
    return _document_chunks(document, chunks)


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def chunk(
    text: str,
    *,
    strategy: str = "recursive",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    source: str = "",
    # Strategy-specific options (only used by their named strategy;
    # exposed explicitly so IDEs surface them in autocomplete instead
    # of hiding them behind ``**kwargs``).
    separators: Sequence[str] | None = None,  # recursive
    encoding: str = "cl100k_base",            # token
    language: str | None = None,              # code
) -> list[Chunk]:
    """One-liner chunking: pick a strategy by name and split.

    * ``strategy="recursive"`` (default) — char-level recursive
      split. Honours ``separators`` (list of separator strings,
      tried in order). Default separators: paragraphs, sentences,
      words, characters.
    * ``strategy="markdown"`` — splits on heading boundaries;
      preserves the header trail in each chunk's metadata and keeps
      tables and code blocks whole.
    * ``strategy="sentence"`` — splits on sentence boundaries.
    * ``strategy="token"`` — chunks by token count via ``tiktoken``
      (requires the ``loader-token`` extra). Honours ``encoding``
      (default ``"cl100k_base"`` for GPT-4 / 4o / 4.1).
    * ``strategy="code"`` — source code; needs ``language=``
      (``"python"``, ``"typescript"``, …).

    Strategy-specific kwargs are silently ignored when not
    applicable (e.g. ``encoding=`` is harmless if you use
    ``strategy="markdown"``). :class:`SemanticChunker` needs an
    embedder, so build it yourself.
    """
    chunker: Chunker
    if strategy == "recursive":
        chunker = RecursiveChunker(
            chunk_size,
            chunk_overlap,
            separators if separators is not None else _DEFAULT_SEPARATORS,
        )
    elif strategy == "markdown":
        chunker = MarkdownChunker(chunk_size, chunk_overlap)
    elif strategy == "sentence":
        chunker = SentenceChunker(chunk_size, chunk_overlap)
    elif strategy == "token":
        chunker = TokenChunker(chunk_size, chunk_overlap, encoding)
    elif strategy == "code":
        if language is None:
            raise ValueError("strategy='code' needs language=, e.g. language='python'")
        chunker = RecursiveChunker.for_language(language, chunk_size, chunk_overlap)
    else:
        raise ValueError(
            f"unknown strategy {strategy!r}; "
            "expected: recursive, markdown, sentence, token, code"
        )
    return chunker.split(text, source=source)
