"""Parser registry: filename in, addressable units out."""

from packages.core.errors import InvalidInputError

from . import code_doc, json_doc, markdown_doc, pdf_doc, text_doc
from .base import (
    CODE_MEDIA_TYPES,
    MediaType,
    ParsedUnit,
    decode_text,
    media_type_for,
)

__all__ = [
    "CODE_MEDIA_TYPES",
    "MediaType",
    "ParsedUnit",
    "decode_text",
    "media_type_for",
    "parse",
]

_PARSERS = {
    MediaType.PDF: pdf_doc.parse,
    MediaType.MARKDOWN: markdown_doc.parse,
    MediaType.TEXT: text_doc.parse,
    MediaType.JSON: json_doc.parse,
}


def parse(filename: str, data: bytes, media_type: MediaType | None = None) -> list[ParsedUnit]:
    """Parse a document into addressable units.

    `media_type` is inferred from the extension unless given explicitly.
    """
    resolved = media_type or media_type_for(filename)

    if resolved in CODE_MEDIA_TYPES:
        return code_doc.parse(filename, data, resolved)

    try:
        parser = _PARSERS[resolved]
    except KeyError:
        raise InvalidInputError(
            f"no parser registered for {resolved}",
            hint=f"supported types are {', '.join(sorted(m.value for m in MediaType))}",
        ) from None

    return parser(filename, data)
