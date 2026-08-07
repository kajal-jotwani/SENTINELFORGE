"""Parser tests, run against the real corpus rather than fixtures shaped to suit the parsers."""

from pathlib import Path

import pytest

from packages.core.errors import InvalidInputError
from packages.rag.parsers import MediaType, media_type_for, parse

DOCS = Path(__file__).resolve().parent.parent / "sample_data" / "docs"
SAMPLE_REPO = Path(__file__).resolve().parent.parent / "sample_data" / "repo"


def _read(path: Path) -> bytes:
    return path.read_bytes()


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("a.pdf", MediaType.PDF),
        ("a.md", MediaType.MARKDOWN),
        ("a.markdown", MediaType.MARKDOWN),
        ("a.txt", MediaType.TEXT),
        ("a.json", MediaType.JSON),
        ("a.py", MediaType.PYTHON),
        ("a.js", MediaType.JAVASCRIPT),
        ("a.ts", MediaType.TYPESCRIPT),
        ("a.tsx", MediaType.TYPESCRIPT),
    ],
)
def test_media_type_detection(filename: str, expected: MediaType) -> None:
    assert media_type_for(filename) is expected


def test_unsupported_extension_is_actionable() -> None:
    with pytest.raises(InvalidInputError) as excinfo:
        media_type_for("payload.exe")
    assert ".pdf" in excinfo.value.hint


# --- PDF: page locators ---------------------------------------------------------------


def test_pdf_yields_one_unit_per_page_with_page_locators() -> None:
    units = parse("onboarding_guide.pdf", _read(DOCS / "onboarding_guide.pdf"))

    assert len(units) == 3
    assert [u.span.locator.page for u in units] == [1, 2, 3]
    assert all(u.span.locator.kind == "page" for u in units)


def test_pdf_citation_renders_with_page_number() -> None:
    units = parse("onboarding_guide.pdf", _read(DOCS / "onboarding_guide.pdf"))
    assert units[2].span.render() == "onboarding_guide.pdf p.3"


def test_pdf_page_locator_points_at_the_right_page() -> None:
    """The citation is only useful if the cited page actually contains the text."""
    units = parse("onboarding_guide.pdf", _read(DOCS / "onboarding_guide.pdf"))
    page_three = next(u for u in units if u.span.locator.page == 3)
    assert "shell injection" in page_three.text


def test_non_pdf_bytes_rejected_with_a_hint() -> None:
    with pytest.raises(InvalidInputError) as excinfo:
        parse("broken.pdf", b"this is definitely not a pdf")
    assert excinfo.value.hint


# --- Markdown: section locators -------------------------------------------------------


def test_markdown_sections_use_full_heading_path() -> None:
    units = parse("engineering_handbook.md", _read(DOCS / "engineering_handbook.md"))
    sections = [u.span.locator.section for u in units]

    assert "Meridian Labs Engineering Handbook > Input validation" in sections
    assert "Meridian Labs Engineering Handbook > Security" in sections


def test_markdown_section_content_matches_its_heading() -> None:
    units = parse("engineering_handbook.md", _read(DOCS / "engineering_handbook.md"))
    validation = next(
        u
        for u in units
        if u.span.locator.section.endswith("Input validation")  # type: ignore[union-attr]
    )
    assert "must reject empty or whitespace-only input" in validation.text
    assert "Network calls retry three times" not in validation.text


def test_markdown_heading_inside_a_code_fence_is_not_a_heading() -> None:
    source = b"""# Title

## Real section

```python
# not a heading
def f():
    pass
```

more body
"""
    units = parse("fenced.md", source)
    sections = [u.span.locator.section for u in units]
    assert sections == ["Title", "Title > Real section"]
    assert "# not a heading" in units[1].text


def test_markdown_content_before_any_heading_is_labelled() -> None:
    units = parse("pre.md", b"intro line\n\n# Later\n\nbody\n")
    assert units[0].span.locator.section == "(preamble)"


# --- Text: line locators --------------------------------------------------------------


def test_text_blocks_carry_line_ranges() -> None:
    units = parse("incident_2026_03_11.txt", _read(DOCS / "incident_2026_03_11.txt"))

    assert all(u.span.locator.kind == "lines" for u in units)
    assert units[0].span.locator.line_start == 1


def test_text_line_range_is_accurate() -> None:
    """Slice the original file by the reported range and expect the chunk back."""
    path = DOCS / "incident_2026_03_11.txt"
    lines = path.read_text().splitlines()
    units = parse(path.name, _read(path))

    for unit in units:
        start = unit.span.locator.line_start
        end = unit.span.locator.line_end
        assert start is not None and end is not None
        assert "\n".join(lines[start - 1 : end]).strip() == unit.text


def test_blank_lines_separate_blocks() -> None:
    units = parse("t.txt", b"one\ntwo\n\nthree\n")
    assert [(u.span.locator.line_start, u.span.locator.line_end) for u in units] == [(1, 2), (4, 4)]


# --- JSON: path locators --------------------------------------------------------------


def test_json_paths_address_records() -> None:
    units = parse("service_catalog.json", _read(DOCS / "service_catalog.json"))
    sections = [u.span.locator.section for u in units]

    assert any(s is not None and s.startswith("$.services[") for s in sections)
    assert all(s is not None and s.startswith("$") for s in sections)


def test_json_keeps_a_record_whole_rather_than_splitting_it() -> None:
    units = parse("service_catalog.json", _read(DOCS / "service_catalog.json"))
    service = next(u for u in units if u.span.locator.section == "$.services[0]")
    assert "textstats-api" in service.text
    assert "memory_mb" in service.text


def test_small_json_is_a_single_unit() -> None:
    units = parse("small.json", b'{"a": 1, "b": 2}')
    assert len(units) == 1
    assert units[0].span.locator.section == "$"


def test_invalid_json_hint_names_the_position() -> None:
    with pytest.raises(InvalidInputError) as excinfo:
        parse("bad.json", b'{"a": }')
    assert "line" in excinfo.value.hint and "column" in excinfo.value.hint


# --- Code: line locators snapped to definitions ---------------------------------------


def test_python_splits_on_top_level_definitions() -> None:
    path = SAMPLE_REPO / "textstats" / "analyze.py"
    units = parse(path.name, _read(path))

    assert all(u.span.locator.kind == "lines" for u in units)
    target = next(u for u in units if "def average_word_length" in u.text)
    assert "def word_frequencies" not in target.text


def test_code_line_range_is_accurate() -> None:
    path = SAMPLE_REPO / "textstats" / "analyze.py"
    lines = path.read_text().splitlines()
    units = parse(path.name, _read(path))

    for unit in units:
        start = unit.span.locator.line_start
        end = unit.span.locator.line_end
        assert start is not None and end is not None
        assert "\n".join(lines[start - 1 : end]) == unit.text


def test_code_citation_renders_as_file_and_line_range() -> None:
    units = parse("analyze.py", _read(SAMPLE_REPO / "textstats" / "analyze.py"))
    rendered = units[0].span.render()
    assert rendered.startswith("analyze.py:")
    assert "-" in rendered.split(":", 1)[1]


def test_nested_definition_does_not_split_its_parent() -> None:
    source = b"""class Outer:
    def inner(self):
        return 1

    def other(self):
        return 2


def top_level():
    return 3
"""
    units = parse("nested.py", source)
    outer = next(u for u in units if u.text.startswith("class Outer"))
    assert "def inner" in outer.text
    assert "def other" in outer.text
    assert "def top_level" not in outer.text


def test_decorator_stays_with_its_function() -> None:
    source = b"""@cache
def decorated():
    return 1


def plain():
    return 2
"""
    units = parse("dec.py", source)
    decorated = next(u for u in units if "def decorated" in u.text)
    assert decorated.text.startswith("@cache")


def test_typescript_and_javascript_are_parsed() -> None:
    ts = parse("client.ts", _read(SAMPLE_REPO / "clients" / "client.ts"))
    js = parse("report.js", _read(SAMPLE_REPO / "clients" / "report.js"))

    assert any("export class TextStatsClient" in u.text for u in ts)
    assert any("interface" in u.text for u in ts)
    assert any("function formatFrequencyTable" in u.text for u in js)
    assert all(u.span.locator.kind == "lines" for u in ts + js)


def test_binary_content_in_a_text_format_is_rejected() -> None:
    with pytest.raises(InvalidInputError) as excinfo:
        parse("weird.py", b"\xff\xfe\x00\x01binary")
    assert "UTF-8" in excinfo.value.message


def test_every_media_type_has_a_working_parser() -> None:
    """A registered media type with no parser is a gap that only shows up in production."""
    samples: dict[MediaType, tuple[str, bytes]] = {
        MediaType.PDF: ("onboarding_guide.pdf", _read(DOCS / "onboarding_guide.pdf")),
        MediaType.MARKDOWN: ("a.md", b"# T\n\nbody\n"),
        MediaType.TEXT: ("a.txt", b"body\n"),
        MediaType.JSON: ("a.json", b'{"a": 1}'),
        MediaType.PYTHON: ("a.py", b"def f():\n    return 1\n"),
        MediaType.JAVASCRIPT: ("a.js", b"function f() { return 1; }\n"),
        MediaType.TYPESCRIPT: ("a.ts", b"export const f = (): number => 1;\n"),
    }
    assert set(samples) == set(MediaType)

    for media_type, (filename, data) in samples.items():
        units = parse(filename, data)
        assert units, f"{media_type} produced no units"


# --- regression: span truth under hostile whitespace and fencing -------------------------


def test_stacked_decorators_stay_with_their_function() -> None:
    """A run of decorators is one boundary; keeping every other line severs the definition."""
    source = b'@app.route("/health")\n@requires_auth\n@traced\ndef health():\n    return "ok"\n'
    units = parse("routes.py", source)

    assert len(units) == 1
    assert units[0].span.locator.line_start == 1
    assert "def health()" in units[0].text


def test_form_feed_does_not_shift_line_numbers() -> None:
    """`str.splitlines` treats \\x0c as a line break; editors and git do not."""
    source = b"def a():\n    pass\n\x0c\ndef b():\n    pass\n"
    units = parse("ff.py", source)

    starts = [u.span.locator.line_start for u in units]
    assert starts == [1, 4]
    assert "def b()" in units[-1].text


def test_unicode_line_separator_does_not_shift_line_numbers() -> None:
    source = "x = 1\ny = '\u2028'\ndef c():\n    pass\n".encode()
    units = parse("ls.py", source)

    assert units[-1].span.locator.line_start == 3


def test_crlf_line_endings_produce_the_same_spans_as_lf() -> None:
    lf = parse("a.py", b"def a():\n    pass\ndef b():\n    pass\n")
    crlf = parse("a.py", b"def a():\r\n    pass\r\ndef b():\r\n    pass\r\n")

    assert [u.span for u in lf] == [u.span for u in crlf]


def test_backtick_fence_is_not_closed_by_a_tilde_fence() -> None:
    """A ~~~ inside a ``` block is example text, not a fence, so no section is invented."""
    source = b"# Guide\n\n```\n~~~\n# Not A Heading\n~~~\n```\n\n## Real\n\nbody\n"
    units = parse("guide.md", source)

    sections = [u.span.locator.section for u in units]
    assert "Guide > Not A Heading" not in sections
    assert "Guide > Real" in sections


def test_longer_fence_is_not_closed_by_a_shorter_one() -> None:
    source = b"# Guide\n\n````\n```\n## Swallowed\n```\n````\n\n## Real\n\nbody\n"
    units = parse("guide.md", source)

    sections = [u.span.locator.section for u in units]
    assert "Guide > Swallowed" not in sections
    assert "Guide > Real" in sections


def test_deeply_nested_json_is_an_actionable_error_not_a_crash() -> None:
    payload = ("[" * 2000 + "]" * 2000).encode()
    with pytest.raises(InvalidInputError) as excinfo:
        parse("deep.json", payload)
    assert "nested too deeply" in excinfo.value.message


def test_json_section_locator_is_the_real_path_to_the_value() -> None:
    """JSON citations are only verifiable if the path actually addresses the cited value."""
    payload = b'{"services": [{"name": "api", "notes": "' + b"n" * 900 + b'"}]}'
    units = parse("catalog.json", payload)

    sections = [u.span.locator.section for u in units]
    assert "$.services[0].notes" in sections
    notes = next(u for u in units if u.span.locator.section == "$.services[0].notes")
    assert "n" * 900 in notes.text


def test_a_very_long_heading_degrades_the_citation_instead_of_failing_the_ingest() -> None:
    """A `max_length` on the model looked like the right place and was not: three ordinary
    nested headings exceed 200 characters of path, and the ingest then failed with a raw
    pydantic error. Worse, `span_from_row` raised on any *already-indexed* row over the
    limit, so one long heading failed every subsequent search rather than one citation."""
    from packages.core.types import SECTION_LIMIT

    heading = "H" * 400
    units = parse("long.md", f"# {heading}\n\nbody text here\n".encode(), MediaType.MARKDOWN)

    section = units[0].span.locator.section
    assert section is not None
    assert len(section) <= SECTION_LIMIT
    assert section.startswith("HHH")
