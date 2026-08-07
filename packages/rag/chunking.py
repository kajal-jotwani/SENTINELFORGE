"""Size-based chunking that never widens a citation.

Parsers produce addressable units; some are too large to embed usefully. Splitting one must
leave every resulting chunk's span *true*:

- `lines` locators are narrowed to the exact sub-range the chunk covers.
- `page` and `section` locators are repeated unchanged, because a page cannot be subdivided
  and the text genuinely is on that page.

A span may become less precise. It may never become wrong.

Only blank chunks are discarded. A short section is kept rather than filtered out: dropping
content because it is small loses answers silently, which is worse than indexing a small chunk.
"""

from pydantic import BaseModel, ConfigDict

from packages.core.types import Locator, SourceSpan

from .parsers import ParsedUnit
from .parsers.base import split_lines

MAX_CHUNK_CHARS = 1200


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    ordinal: int
    text: str
    span: SourceSpan


def _narrowed(span: SourceSpan, line_start: int, line_end: int) -> SourceSpan:
    return SourceSpan(
        filename=span.filename,
        locator=Locator(kind="lines", line_start=line_start, line_end=line_end),
    )


def _split_lines(unit: ParsedUnit, max_chars: int) -> list[tuple[str, SourceSpan]]:
    """Split a line-addressed unit, tracking exact line numbers as we go."""
    offset = unit.span.locator.line_start
    if offset is None:
        raise ValueError(f"lines locator without line_start: {unit.span.render()}")

    lines = split_lines(unit.text)
    pieces: list[tuple[str, SourceSpan]] = []
    buffer: list[str] = []
    buffer_start = offset

    for index, line in enumerate(lines):
        if buffer and len("\n".join([*buffer, line])) > max_chars:
            pieces.append(
                ("\n".join(buffer), _narrowed(unit.span, buffer_start, offset + index - 1))
            )
            buffer = []
            buffer_start = offset + index

        if len(line) > max_chars:
            # This loop only ever broke *between* lines, so the budget was unenforced for
            # anything line-addressed: a minified bundle or a single-line 10 MB .txt became
            # one chunk, embedded as one string and returned whole. Markdown escaped it only
            # because `_pack` has this fallback and `_split_lines` did not. Slicing keeps the
            # span honest — every piece really is on that one line.
            if buffer:
                pieces.append(
                    ("\n".join(buffer), _narrowed(unit.span, buffer_start, offset + index - 1))
                )
                buffer = []
            line_span = _narrowed(unit.span, offset + index, offset + index)
            pieces.extend(
                (line[start : start + max_chars], line_span)
                for start in range(0, len(line), max_chars)
            )
            buffer_start = offset + index + 1
            continue

        buffer.append(line)

    if buffer:
        pieces.append(
            ("\n".join(buffer), _narrowed(unit.span, buffer_start, offset + len(lines) - 1))
        )

    return pieces


def _pack(text: str, max_chars: int, separators: tuple[str, ...]) -> list[str]:
    """Greedily group `text` into pieces within budget, falling back to finer separators.

    Indented JSON and markdown tables contain no blank line at all, so paragraph splitting
    alone would return a piece far over budget rather than a piece that is merely coarse.
    """
    if len(text) <= max_chars:
        return [text]
    if not separators:
        return [text[index : index + max_chars] for index in range(0, len(text), max_chars)]

    separator, rest = separators[0], separators[1:]
    pieces: list[str] = []
    buffer: list[str] = []

    for part in text.split(separator):
        if buffer and len(separator.join([*buffer, part])) > max_chars:
            pieces.extend(_pack(separator.join(buffer), max_chars, rest))
            buffer = []
        buffer.append(part)

    if buffer:
        pieces.extend(_pack(separator.join(buffer), max_chars, rest))

    return pieces


def _split_blocks(unit: ParsedUnit, max_chars: int) -> list[tuple[str, SourceSpan]]:
    """Split a page- or section-addressed unit, repeating its locator on every piece."""
    return [(piece, unit.span) for piece in _pack(unit.text, max_chars, ("\n\n", "\n"))]


def chunk_units(units: list[ParsedUnit], max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """Turn parsed units into embeddable chunks, preserving span truth."""
    pieces: list[tuple[str, SourceSpan]] = []

    for unit in units:
        if len(unit.text) <= max_chars:
            pieces.append((unit.text, unit.span))
        elif unit.span.locator.kind == "lines":
            pieces.extend(_split_lines(unit, max_chars))
        else:
            pieces.extend(_split_blocks(unit, max_chars))

    kept = [(text.strip(), span) for text, span in pieces if text.strip()]
    return [
        Chunk(ordinal=ordinal, text=text, span=span) for ordinal, (text, span) in enumerate(kept)
    ]
