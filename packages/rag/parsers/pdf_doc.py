"""PDF parsing: one unit per page, so every citation names a page the reader can turn to."""

import io

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from packages.core.errors import InvalidInputError
from packages.core.types import Locator, SourceSpan

from .base import ParsedUnit


def parse(filename: str, data: bytes) -> list[ParsedUnit]:
    try:
        reader = PdfReader(io.BytesIO(data))
    except (PdfReadError, ValueError, OSError) as exc:
        raise InvalidInputError(
            f"{filename} could not be read as a PDF",
            hint="check the file is not encrypted or truncated, then upload it again",
            detail=str(exc),
        ) from exc

    units: list[ParsedUnit] = []
    for number, page in enumerate(reader.pages, start=1):
        # pypdf raises a wide range of types on malformed page content; all of them mean the
        # same thing to the caller, so they are funnelled into one actionable error.
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            raise InvalidInputError(
                f"{filename} page {number} could not be extracted",
                hint="the PDF may use an unsupported encoding; try re-exporting it",
                detail=str(exc),
            ) from exc

        if not text.strip():
            continue

        units.append(
            ParsedUnit(
                text=text.strip(),
                span=SourceSpan(
                    filename=filename,
                    locator=Locator(kind="page", page=number),
                ),
            )
        )

    if not units:
        raise InvalidInputError(
            f"{filename} contains no extractable text",
            hint="this is likely a scanned PDF; OCR it before uploading",
        )

    return units
