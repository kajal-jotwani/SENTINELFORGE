"""Markdown parsing: one unit per heading section, addressed by its full heading path.

Fenced code blocks are tracked, because a `#` comment inside a fence is not a heading and
splitting on it would attribute code to a section that does not exist.
"""

import re

from packages.core.types import Locator, SourceSpan, truncated_section

from .base import ParsedUnit, decode_text, split_lines

_HEADING = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<title>.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(?P<marker>`{3,}|~{3,})")

PREAMBLE = "(preamble)"


def _path_for(stack: list[tuple[int, str]]) -> str:
    return " > ".join(title for _, title in stack) or PREAMBLE


def parse(filename: str, data: bytes) -> list[ParsedUnit]:
    lines = split_lines(decode_text(filename, data))

    units: list[ParsedUnit] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    current_path = PREAMBLE
    fence: str | None = None

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            units.append(
                ParsedUnit(
                    text=text,
                    span=SourceSpan(
                        filename=filename,
                        locator=Locator(kind="section", section=truncated_section(current_path)),
                    ),
                )
            )
        buffer.clear()

    for line in lines:
        opener = _FENCE.match(line)
        if opener is not None:
            marker = opener.group("marker")
            # Only a fence of the same character and at least the same length closes an open
            # one, per CommonMark. Treating any fence as a toggle lets a ``` inside a ~~~ block
            # end it early and invent a section that is really example code.
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            buffer.append(line)
            continue

        heading = None if fence is not None else _HEADING.match(line)
        if heading is None:
            buffer.append(line)
            continue

        flush()
        level = len(heading.group("hashes"))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading.group("title").strip()))
        current_path = _path_for(stack)
        buffer.append(line)

    flush()
    return units
