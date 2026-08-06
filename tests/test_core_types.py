import pytest
from pydantic import ValidationError

from packages.core.types import Locator, Severity, SourceSpan


def test_page_locator_renders_citation() -> None:
    span = SourceSpan(filename="handbook.pdf", locator=Locator(kind="page", page=7))
    assert span.render() == "handbook.pdf p.7"


def test_lines_locator_renders_citation() -> None:
    span = SourceSpan(
        filename="api.py", locator=Locator(kind="lines", line_start=120, line_end=148)
    )
    assert span.render() == "api.py:120-148"


def test_section_locator_renders_citation() -> None:
    span = SourceSpan(
        filename="design.md", locator=Locator(kind="section", section="Security > Sandbox")
    )
    assert span.render() == "design.md Security > Sandbox"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "page"},
        {"kind": "page", "page": 3, "section": "Intro"},
        {"kind": "section"},
        {"kind": "lines", "line_start": 5},
        {"kind": "lines", "line_start": 10, "line_end": 4},
        {"kind": "lines", "line_start": 1, "line_end": 2, "page": 9},
    ],
)
def test_malformed_locator_is_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Locator(**kwargs)


def test_locator_is_immutable() -> None:
    locator = Locator(kind="page", page=1)
    with pytest.raises(ValidationError):
        locator.page = 2  # type: ignore[misc]


def test_severity_values() -> None:
    assert [s.value for s in Severity] == ["low", "medium", "high"]
