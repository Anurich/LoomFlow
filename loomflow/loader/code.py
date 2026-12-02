"""JSON and source-code loaders → markdown.

Both put the file in one fenced code block under a ``# <filename>``
heading. :class:`~loomflow.loader.MarkdownChunker` splits a long
block between lines and repeats the fence (with its language) in
every piece, so each chunk stays a valid snippet.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .base import DEFAULT_ENCODING, Document, read_text_file

#: File extension → the language written on the code fence.
CODE_LANGUAGES: dict[str, str] = {
    ".py": "python", ".js": "javascript", ".jsx": "jsx", ".mjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx", ".java": "java", ".kt": "kotlin",
    ".go": "go", ".rs": "rust", ".c": "c", ".h": "c", ".cpp": "cpp",
    ".cc": "cpp", ".hpp": "cpp", ".cs": "csharp", ".rb": "ruby",
    ".php": "php", ".swift": "swift", ".scala": "scala", ".sh": "bash",
    ".bash": "bash", ".zsh": "bash", ".sql": "sql", ".css": "css",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".xml": "xml",
}


def _fenced(text: str, language: str) -> str:
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{text.rstrip(chr(10))}\n{fence}\n"


def load_code(
    path: str | Path,
    *,
    language: str | None = None,
    encoding: str = DEFAULT_ENCODING,
    errors: str = "strict",
) -> Document:
    """Load a source file (or YAML / TOML / XML) as a fenced code block.

    ``language`` is taken from the extension unless given. To chunk
    code along its functions and classes instead, read the file
    yourself and use ``RecursiveChunker.for_language(...)``.
    """
    p = Path(path)
    text = read_text_file(p, encoding=encoding, errors=errors)
    used = language if language is not None else CODE_LANGUAGES.get(p.suffix.lower(), "")
    return Document(
        content=f"# {p.name}\n\n{_fenced(text, used)}",
        metadata={
            "source": str(p),
            "format": "code",
            "language": used,
            "line_count": text.count("\n") + (1 if text else 0),
        },
    )


def load_json(
    path: str | Path,
    *,
    encoding: str = DEFAULT_ENCODING,
    errors: str = "strict",
) -> Document:
    """Load a ``.json`` file, or a ``.jsonl`` / ``.ndjson`` file of one
    record per line, as a fenced ``json`` block.

    JSON is re-indented (two spaces) so it can be split between lines;
    JSON Lines stays one record per line. A file that isn't valid JSON
    raises :class:`ValueError` naming the file and the position.
    """
    p = Path(path)
    text = read_text_file(p, encoding=encoding, errors=errors)
    lines = p.suffix.lower() in (".jsonl", ".ndjson")
    try:
        if lines:
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
            body = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
            kind, count = "lines", len(records)
        else:
            data = json.loads(text)
            body = json.dumps(data, indent=2, ensure_ascii=False)
            kind = type(data).__name__
            count = len(data) if isinstance(data, list | dict) else 1
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p} is not valid JSON: {exc}") from exc
    return Document(
        content=f"# {p.name}\n\n{_fenced(body, 'json')}",
        metadata={
            "source": str(p),
            "format": "jsonl" if lines else "json",
            "top_level": kind,
            "record_count": count,
        },
    )
