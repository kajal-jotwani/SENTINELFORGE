"""Plain text parsing: one unit per blank-line separated block, addressed by line range."""

from packages.core.types import Locator, SourceSpan

from .base import ParsedUnit, decode_text, split_lines


def parse(filename: str, data: bytes) -> list[ParsedUnit]:
    lines = split_lines(decode_text(filename, data))

    units: list[ParsedUnit] = []
    block: list[str] = []
    start = 1

    def flush(end: int) -> None:
        if not any(line.strip() for line in block):
            block.clear()
            return
        units.append(
            ParsedUnit(
                text="\n".join(block).strip(),
                span=SourceSpan(
                    filename=filename,
                    locator=Locator(kind="lines", line_start=start, line_end=end),
                ),
            )
        )
        block.clear()

    for number, line in enumerate(lines, start=1):
        if line.strip():
            if not block:
                start = number
            block.append(line)
        else:
            flush(number - 1)

    flush(len(lines))
    return units
