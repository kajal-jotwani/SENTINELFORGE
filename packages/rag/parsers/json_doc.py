"""JSON parsing: size-aware recursive descent, addressed by JSON path.

Descend only while a node is too large to stand alone. A service record that fits stays whole,
because splitting it mid-object would produce chunks that answer no question.
"""

import json
from typing import Any

from packages.core.errors import InvalidInputError
from packages.core.types import Locator, SourceSpan, truncated_section

from .base import ParsedUnit, decode_text

MAX_NODE_CHARS = 800


def _render(node: Any) -> str:
    return json.dumps(node, indent=2, ensure_ascii=False)


def _walk(node: Any, path: str, units: list[tuple[str, str]]) -> None:
    rendered = _render(node)

    if len(rendered) <= MAX_NODE_CHARS or not isinstance(node, dict | list):
        units.append((path, rendered))
        return

    if isinstance(node, dict):
        for key, value in node.items():
            _walk(value, f"{path}.{key}", units)
    else:
        for index, value in enumerate(node):
            _walk(value, f"{path}[{index}]", units)


def parse(filename: str, data: bytes) -> list[ParsedUnit]:
    text = decode_text(filename, data)
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidInputError(
            f"{filename} is not valid JSON",
            hint=f"parse error at line {exc.lineno}, column {exc.colno}: {exc.msg}",
            detail=str(exc),
        ) from exc
    except RecursionError as exc:
        raise InvalidInputError(
            f"{filename} is nested too deeply to parse",
            hint="flatten the structure or split the file before uploading",
            detail=str(exc),
        ) from exc

    collected: list[tuple[str, str]] = []
    try:
        _walk(document, "$", collected)
    except RecursionError as exc:
        raise InvalidInputError(
            f"{filename} is nested too deeply to index",
            hint="flatten the structure or split the file before uploading",
            detail=str(exc),
        ) from exc

    return [
        ParsedUnit(
            text=f"{path}\n{rendered}",
            span=SourceSpan(
                filename=filename,
                locator=Locator(kind="section", section=truncated_section(path)),
            ),
        )
        for path, rendered in collected
    ]
