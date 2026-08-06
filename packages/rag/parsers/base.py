"""Shared parser vocabulary.

Every parser produces `ParsedUnit`s: a piece of text plus the span that makes its citation
verifiable. A parser that cannot say where text came from has no business in the pipeline.
"""

from enum import StrEnum
from pathlib import PurePosixPath
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from packages.core.errors import InvalidInputError
from packages.core.types import SourceSpan


class MediaType(StrEnum):
    PDF = "pdf"
    MARKDOWN = "markdown"
    TEXT = "text"
    JSON = "json"
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"


CODE_MEDIA_TYPES = frozenset({MediaType.PYTHON, MediaType.JAVASCRIPT, MediaType.TYPESCRIPT})

_EXTENSIONS: dict[str, MediaType] = {
    ".pdf": MediaType.PDF,
    ".md": MediaType.MARKDOWN,
    ".markdown": MediaType.MARKDOWN,
    ".txt": MediaType.TEXT,
    ".text": MediaType.TEXT,
    ".json": MediaType.JSON,
    ".py": MediaType.PYTHON,
    ".js": MediaType.JAVASCRIPT,
    ".mjs": MediaType.JAVASCRIPT,
    ".cjs": MediaType.JAVASCRIPT,
    ".jsx": MediaType.JAVASCRIPT,
    ".ts": MediaType.TYPESCRIPT,
    ".tsx": MediaType.TYPESCRIPT,
}


class ParsedUnit(BaseModel):
    """One addressable piece of a document, before size-based chunking."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    span: SourceSpan


class Parser(Protocol):
    def __call__(self, filename: str, data: bytes) -> list[ParsedUnit]: ...


def media_type_for(filename: str) -> MediaType:
    suffix = PurePosixPath(filename).suffix.lower()
    try:
        return _EXTENSIONS[suffix]
    except KeyError:
        raise InvalidInputError(
            f"unsupported file type: {suffix or filename!r}",
            hint=f"supported extensions are {', '.join(sorted(_EXTENSIONS))}",
        ) from None


def split_lines(text: str) -> list[str]:
    """Split on newlines only.

    `str.splitlines` also breaks on form feed, U+2028 and U+0085, which editors, git and
    tracebacks do not count as lines. Using it would make a citation point at the wrong line.
    """
    normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalised:
        return []
    lines = normalised.split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def decode_text(filename: str, data: bytes) -> str:
    """Decode as UTF-8, tolerating a BOM. Binary content is a caller error, not a crash."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidInputError(
            f"{filename} is not valid UTF-8 text",
            hint="upload a UTF-8 encoded file, or use a supported binary format such as PDF",
            detail=str(exc),
        ) from exc
