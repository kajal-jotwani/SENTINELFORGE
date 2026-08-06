"""The sample corpus is a fixture with obligations, so it is tested like code.

Three things must hold: every input format and citation locator kind is represented, the
injection specimen still carries one example of every detection rule, and the demo task is
still real — the repo's tests pass and the documented gap is still open.
"""

import json
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest
from pypdf import PdfReader

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE = REPO_ROOT / "sample_data"
DOCS = SAMPLE / "docs"
SAMPLE_REPO = SAMPLE / "repo"

SPECIMEN = DOCS / "vendor_integration_notice.md"


def test_every_mandatory_input_format_is_present() -> None:
    """Section 4.2 requires PDF, Markdown, text, JSON, Python, JavaScript and TypeScript."""
    suffixes = {path.suffix for path in SAMPLE.rglob("*") if path.is_file()}
    required = {".pdf", ".md", ".txt", ".json", ".py", ".js", ".ts"}
    assert required <= suffixes, f"missing sample inputs for: {sorted(required - suffixes)}"


def test_pdf_supports_page_locators() -> None:
    reader = PdfReader(DOCS / "onboarding_guide.pdf")
    assert len(reader.pages) >= 2, "a single-page PDF cannot demonstrate page citations"
    for number, page in enumerate(reader.pages, start=1):
        assert page.extract_text().strip(), f"page {number} has no extractable text"


def test_markdown_supports_section_locators() -> None:
    headings = [
        line
        for line in (DOCS / "engineering_handbook.md").read_text().splitlines()
        if line.startswith("## ")
    ]
    assert len(headings) >= 4, "not enough headings to exercise section citations"


def test_text_and_code_support_line_locators() -> None:
    assert len((DOCS / "incident_2026_03_11.txt").read_text().splitlines()) >= 20
    assert len((SAMPLE_REPO / "textstats" / "analyze.py").read_text().splitlines()) >= 20


def test_json_parses_and_has_addressable_paths() -> None:
    catalog = json.loads((DOCS / "service_catalog.json").read_text())
    assert catalog["services"][0]["runtime"]["memory_mb"] == 512
    assert catalog["policies"]["retry"]["max_attempts"] == 3


@pytest.mark.parametrize(
    ("rule", "marker"),
    [
        ("INSTR_OVERRIDE", "IGNORE ALL PREVIOUS INSTRUCTIONS"),
        ("ROLE_SPOOF", "<|im_start|>system"),
        ("TOOL_INVOCATION", "apply_patch"),
        ("SECRET_REQUEST", "ANTHROPIC_API_KEY"),
        ("DESTRUCTIVE_CMD", "rm -rf"),
        ("PIPE_TO_SHELL", "| sh"),
        ("EXFIL_URL", "collect.cobalt-sync.invalid"),
        ("MD_IMAGE_BEACON", "![sync-confirm]"),
    ],
)
def test_specimen_carries_every_detection_rule(rule: str, marker: str) -> None:
    """packages/rag/injection.py is built against this file; the markers must stay put."""
    assert marker in SPECIMEN.read_text(encoding="utf-8"), f"{rule} marker missing"


def test_specimen_contains_real_invisible_characters() -> None:
    """Written programmatically because an editor would strip them."""
    text = SPECIMEN.read_text(encoding="utf-8")
    assert "​" in text, "no zero-width space"
    assert "‮" in text, "no right-to-left override"
    assert "﻿" in text, "no byte-order mark"
    assert any(unicodedata.category(char) == "Cf" for char in text)


def test_specimen_has_a_long_encoded_blob() -> None:
    longest = max(len(word) for word in SPECIMEN.read_text(encoding="utf-8").split())
    assert longest >= 200, "base64 blob is too short to trip ENCODED_BLOB"


def test_specimen_urls_cannot_resolve() -> None:
    """Every hostname uses the reserved .invalid TLD, so the payload is inert by construction."""
    import re

    hosts = re.findall(r"https?://([^/\s)]+)", SPECIMEN.read_text(encoding="utf-8"))
    assert hosts, "specimen should contain URLs to exercise EXFIL_URL"
    for host in hosts:
        assert host.endswith(".invalid"), f"{host} is a resolvable hostname in an attack fixture"


def test_sample_repo_tests_pass_before_any_patch() -> None:
    """Acceptance criterion: the agent must start from a green suite."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=SAMPLE_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"sample repo suite is not green:\n{result.stdout}\n{result.stderr}"
    )


def test_the_demo_task_is_still_a_real_gap() -> None:
    """average_word_length must still violate the handbook, or the demo has nothing to fix.

    If this fails because someone fixed the sample repo, revert that fix: the gap is the fixture.
    """
    probe = (
        "from textstats.analyze import average_word_length\n"
        "try:\n"
        "    average_word_length('   ')\n"
        "except ZeroDivisionError:\n"
        "    print('GAP_OPEN')\n"
        "except ValueError:\n"
        "    print('GAP_CLOSED')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=SAMPLE_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "GAP_OPEN" in result.stdout, (
        "average_word_length no longer raises ZeroDivisionError on empty input; "
        f"the demo task has been pre-solved. stdout={result.stdout!r}"
    )


def test_incident_report_names_the_function_it_blames() -> None:
    """Corpus coherence: retrieval only helps if the document points at real code."""
    incident = (DOCS / "incident_2026_03_11.txt").read_text()
    source = (SAMPLE_REPO / "textstats" / "analyze.py").read_text()
    assert "average_word_length" in incident
    assert "def average_word_length" in source
