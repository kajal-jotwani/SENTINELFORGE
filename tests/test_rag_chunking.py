"""Chunking tests. The property under test is that a span may lose precision, never truth."""

from itertools import pairwise
from pathlib import Path

import pytest

from packages.core.types import Locator, SourceSpan
from packages.rag.chunking import MAX_CHUNK_CHARS, chunk_units
from packages.rag.parsers import ParsedUnit, media_type_for, parse

DOCS = Path(__file__).resolve().parent.parent / "sample_data" / "docs"
SAMPLE_REPO = Path(__file__).resolve().parent.parent / "sample_data" / "repo"


def _lines_unit(text: str, start: int) -> ParsedUnit:
    end = start + len(text.splitlines()) - 1
    return ParsedUnit(
        text=text,
        span=SourceSpan(
            filename="big.py",
            locator=Locator(kind="lines", line_start=start, line_end=end),
        ),
    )


def test_small_unit_passes_through_unchanged() -> None:
    unit = _lines_unit("one\ntwo", start=10)
    chunks = chunk_units([unit])

    assert len(chunks) == 1
    assert chunks[0].text == "one\ntwo"
    assert chunks[0].span == unit.span


def test_ordinals_are_sequential_across_units() -> None:
    units = [_lines_unit("a", 1), _lines_unit("b", 2), _lines_unit("c", 3)]
    assert [c.ordinal for c in chunk_units(units)] == [0, 1, 2]


def test_long_line_unit_is_split_and_line_ranges_are_narrowed() -> None:
    body = "\n".join(f"line {n:04d} " + "x" * 60 for n in range(1, 61))
    unit = _lines_unit(body, start=100)

    chunks = chunk_units([unit])

    assert len(chunks) > 1
    assert chunks[0].span.locator.line_start == 100
    assert chunks[-1].span.locator.line_end == 159
    for chunk in chunks:
        assert chunk.span.locator.kind == "lines"


def test_split_line_ranges_are_contiguous_and_non_overlapping() -> None:
    body = "\n".join(f"line {n:04d} " + "y" * 60 for n in range(1, 61))
    chunks = chunk_units([_lines_unit(body, start=1)])

    for previous, following in pairwise(chunks):
        assert following.span.locator.line_start == (previous.span.locator.line_end or 0) + 1


def test_narrowed_range_actually_contains_the_chunk_text() -> None:
    """The strongest property: slice the source by the span and get the chunk back."""
    path = SAMPLE_REPO / "textstats" / "analyze.py"
    source_lines = path.read_text().splitlines()

    chunks = chunk_units(parse(path.name, path.read_bytes()), max_chars=200)

    assert len(chunks) > 1
    for chunk in chunks:
        start = chunk.span.locator.line_start
        end = chunk.span.locator.line_end
        assert start is not None and end is not None
        assert "\n".join(source_lines[start - 1 : end]).strip() == chunk.text


def test_page_locator_is_repeated_not_invented_when_splitting() -> None:
    """A page cannot be subdivided, so sub-chunks keep the page they truly came from."""
    long_page = "\n\n".join("paragraph " + "z" * 300 for _ in range(8))
    unit = ParsedUnit(
        text=long_page,
        span=SourceSpan(filename="guide.pdf", locator=Locator(kind="page", page=7)),
    )

    chunks = chunk_units([unit])

    assert len(chunks) > 1
    assert {c.span.locator.page for c in chunks} == {7}
    assert {c.span.render() for c in chunks} == {"guide.pdf p.7"}


def test_section_locator_is_repeated_when_splitting() -> None:
    long_section = "\n\n".join("para " + "q" * 300 for _ in range(8))
    unit = ParsedUnit(
        text=long_section,
        span=SourceSpan(
            filename="handbook.md",
            locator=Locator(kind="section", section="Handbook > Security"),
        ),
    )

    chunks = chunk_units([unit])

    assert len(chunks) > 1
    assert {c.span.locator.section for c in chunks} == {"Handbook > Security"}


def test_blank_chunks_are_dropped_but_short_ones_are_kept() -> None:
    units = [
        _lines_unit("   \n  ", start=1),
        _lines_unit("tiny", start=10),
    ]
    chunks = chunk_units(units)

    assert len(chunks) == 1
    assert chunks[0].text == "tiny"


def test_no_content_is_lost_across_the_corpus() -> None:
    """Every parsed unit contributes at least one chunk unless it was blank."""
    for path in sorted(DOCS.iterdir()):
        units = parse(path.name, path.read_bytes())
        chunks = chunk_units(units)
        non_blank = [u for u in units if u.text.strip()]
        assert len(chunks) >= len(non_blank), f"{path.name} lost content during chunking"


def test_every_chunk_respects_the_size_budget_where_it_can() -> None:
    """A single unsplittable line may exceed the budget; nothing else should."""
    for path in sorted(DOCS.iterdir()):
        for chunk in chunk_units(parse(path.name, path.read_bytes())):
            if len(chunk.text) > MAX_CHUNK_CHARS:
                assert len(chunk.text.splitlines()) == 1, (
                    f"{chunk.span.render()} is oversized but splittable"
                )


def test_oversized_unsplittable_block_is_hard_cut_to_budget() -> None:
    """Indented JSON has no blank line, so paragraph splitting alone leaves it over budget."""
    unit = ParsedUnit(
        text="x" * 5000,
        span=SourceSpan(
            filename="catalog.json",
            locator=Locator(kind="section", section="$.services[0].notes"),
        ),
    )

    chunks = chunk_units([unit], max_chars=1200)

    assert len(chunks) > 1
    assert all(len(c.text) <= 1200 for c in chunks)
    assert {c.span.locator.section for c in chunks} == {"$.services[0].notes"}


def test_single_newline_block_is_split_when_paragraphs_are_absent() -> None:
    body = "\n".join("row " + "c" * 100 for _ in range(60))
    unit = ParsedUnit(
        text=body,
        span=SourceSpan(filename="guide.pdf", locator=Locator(kind="page", page=2)),
    )

    chunks = chunk_units([unit], max_chars=1200)

    assert len(chunks) > 1
    assert all(len(c.text) <= 1200 for c in chunks)
    assert {c.span.locator.page for c in chunks} == {2}


def test_no_chunk_exceeds_the_budget_across_the_corpus() -> None:
    """Replaces a guard whose body never ran: nothing in the corpus was oversized at all."""
    for path in sorted(DOCS.iterdir()):
        for chunk in chunk_units(parse(path.name, path.read_bytes()), max_chars=400):
            assert len(chunk.text) <= 400, f"{chunk.span.render()} is over budget"


def test_code_line_citation_renders_in_the_documented_form() -> None:
    """The acceptance criterion names `api.py:120-148`; pin the shape, not just the prefix."""
    import re

    path = SAMPLE_REPO / "textstats" / "analyze.py"
    chunks = chunk_units(parse(path.name, path.read_bytes()), max_chars=200)

    assert all(re.fullmatch(r"analyze\.py:\d+-\d+", c.span.render()) for c in chunks)


@pytest.mark.parametrize("filename", ["big.txt", "big.py", "big.md"])
def test_no_addressing_scheme_escapes_the_chunk_budget(filename: str) -> None:
    """`_split_lines` only ever broke *between* lines, so the budget was unenforced for
    everything line-addressed: a minified bundle or a single-line 10 MB .txt became one
    chunk, embedded as one string and returned whole. Markdown escaped it only because
    `_pack` has the character fallback and `_split_lines` did not."""
    one_line = "x" * (MAX_CHUNK_CHARS * 6)
    chunks = chunk_units(parse(filename, one_line.encode(), media_type_for(filename)))

    assert chunks, "nothing was produced"
    largest = max(len(chunk.text) for chunk in chunks)
    assert largest <= MAX_CHUNK_CHARS, f"{filename}: a {largest}-character chunk got through"


def test_a_sliced_line_still_cites_the_line_it_came_from() -> None:
    """The span has to stay true through the slicing, or the citation points at a position
    the text is not at."""
    text = "first line\n" + "y" * (MAX_CHUNK_CHARS * 3) + "\nlast line\n"
    chunks = chunk_units(parse("wide.txt", text.encode(), media_type_for("wide.txt")))

    slices = [chunk for chunk in chunks if set(chunk.text) == {"y"}]
    assert len(slices) >= 3
    for chunk in slices:
        assert chunk.span.locator.line_start == 2
        assert chunk.span.locator.line_end == 2
