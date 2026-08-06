"""Code parsing: line windows snapped to top-level definitions, addressed by line range.

A definition boundary is recognised at column zero only, so a nested `def` does not split its
enclosing class. Long blocks are windowed rather than truncated, and every window carries the
exact line range it spans — which is the whole point of citing code by line.
"""

import re
from itertools import pairwise

from packages.core.types import Locator, SourceSpan

from .base import CODE_MEDIA_TYPES, MediaType, ParsedUnit, decode_text, split_lines

MAX_BLOCK_LINES = 60

_BOUNDARIES: dict[MediaType, re.Pattern[str]] = {
    MediaType.PYTHON: re.compile(r"^(?:@|def |class |async def )"),
    MediaType.JAVASCRIPT: re.compile(
        r"^(?:export |function |class |const |let |var |async function |module\.exports)"
    ),
    MediaType.TYPESCRIPT: re.compile(
        r"^(?:export |function |class |const |let |var |async function "
        r"|interface |type |enum |declare |abstract )"
    ),
}


def _boundary_lines(lines: list[str], pattern: re.Pattern[str]) -> list[int]:
    """Zero-based indices where a new top-level definition starts."""
    starts = [index for index, line in enumerate(lines) if pattern.match(line)]

    # A decorator or an `export` belongs with the definition it introduces, so collapse runs
    # of adjacent boundaries down to the first of the run. Compare against the previous index
    # rather than the run's start, or a stacked-decorator run keeps every other line.
    collapsed: list[int] = []
    previous: int | None = None
    for index in starts:
        if previous is None or index != previous + 1:
            collapsed.append(index)
        previous = index
    return collapsed


def _segments(lines: list[str], boundaries: list[int]) -> list[tuple[int, int]]:
    """Half-open zero-based segments covering the whole file."""
    cuts = sorted({0, *boundaries, len(lines)})
    return [(start, end) for start, end in pairwise(cuts) if end > start]


def parse(filename: str, data: bytes, media_type: MediaType) -> list[ParsedUnit]:
    if media_type not in CODE_MEDIA_TYPES:
        raise ValueError(f"{media_type} is not a code media type")

    lines = split_lines(decode_text(filename, data))
    if not lines:
        return []

    pattern = _BOUNDARIES[media_type]
    units: list[ParsedUnit] = []

    for start, end in _segments(lines, _boundary_lines(lines, pattern)):
        for window_start in range(start, end, MAX_BLOCK_LINES):
            window_end = min(window_start + MAX_BLOCK_LINES, end)
            text = "\n".join(lines[window_start:window_end])
            if not text.strip():
                continue
            units.append(
                ParsedUnit(
                    text=text,
                    span=SourceSpan(
                        filename=filename,
                        locator=Locator(
                            kind="lines",
                            line_start=window_start + 1,
                            line_end=window_end,
                        ),
                    ),
                )
            )

    return units
