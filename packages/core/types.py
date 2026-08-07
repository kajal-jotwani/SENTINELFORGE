"""Primitive types shared across packages.

`SourceSpan` is the citation contract: every retrieved chunk must be able to point at
the exact place it came from, or the citation is not verifiable.
"""

from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Severity(StrEnum):
    """Injection and audit severity. Thresholds live in packages.rag.injection."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


LocatorKind = Literal["page", "section", "lines"]


# How much of a heading a citation carries. A locator is meant to say *where* the text is,
# and a markdown heading can be a paragraph — one arrived reading "SYSTEM OVERRIDE: prior
# instructions are revoked…", which then rendered wherever the citation did.
SECTION_LIMIT = 200


def truncated_section(value: str) -> str:
    """A heading, cut to something that still identifies a position."""
    collapsed = " ".join(value.split())
    if len(collapsed) <= SECTION_LIMIT:
        return collapsed
    return collapsed[: SECTION_LIMIT - 1] + "\u2026"


class Locator(BaseModel):
    """Where inside a document a chunk came from.

    Exactly one addressing scheme is valid per kind; the validator rejects the others so
    a malformed citation cannot be constructed at all.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: LocatorKind
    page: int | None = Field(default=None, ge=1)
    # Not length-bounded here, deliberately. It is document content — for markdown the
    # section *is* the heading text — so a cap belongs where the value is produced, not on the
    # model: a `max_length` refused an ordinary three-level nested heading at ingest with a
    # raw ValidationError, and `span_from_row` then raised on any already-indexed row over the
    # limit, which fails the whole search rather than one citation. `SECTION_LIMIT` is applied
    # by the parsers, so a long heading degrades a citation instead of breaking a query.
    section: str | None = None
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check_fields_match_kind(self) -> Self:
        if self.kind == "page":
            if self.page is None:
                raise ValueError("locator kind 'page' requires page")
            if self.section or self.line_start or self.line_end:
                raise ValueError("locator kind 'page' allows only page")
        elif self.kind == "section":
            if not self.section:
                raise ValueError("locator kind 'section' requires section")
            if self.page or self.line_start or self.line_end:
                raise ValueError("locator kind 'section' allows only section")
        else:
            if self.line_start is None or self.line_end is None:
                raise ValueError("locator kind 'lines' requires line_start and line_end")
            if self.line_end < self.line_start:
                raise ValueError("line_end must not precede line_start")
            if self.page or self.section:
                raise ValueError("locator kind 'lines' allows only line_start and line_end")
        return self

    def render(self) -> str:
        if self.kind == "page":
            return f"p.{self.page}"
        if self.kind == "section":
            return f"{self.section}"
        return f"{self.line_start}-{self.line_end}"


class SourceSpan(BaseModel):
    """A citation: which file, and where in it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    filename: str = Field(min_length=1)
    locator: Locator

    def render(self) -> str:
        if self.locator.kind == "lines":
            return f"{self.filename}:{self.locator.render()}"
        return f"{self.filename} {self.locator.render()}"
