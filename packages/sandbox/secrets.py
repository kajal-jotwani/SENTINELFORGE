"""Key-shaped strings, found before they reach a screen or a log.

Two different jobs, and they are worth distinguishing:

- Scanning **captured output** stops a secret the sandboxed program printed — deliberately
  or by accident — from being rendered into the UI or written to the audit trail.
- Scanning a **proposed diff** stops a patch that hardcodes a credential from being offered
  for approval at all. The brief lists hardcoded credentials as a disqualifier, and a
  reviewer approving a diff should not be the last line of defence against one.

The patterns are shape-based rather than a list of vendors. `sk-` prefixes and 40-character
hex runs outlive any particular vendor's naming, and a new provider's key still looks like a
key. False positives are acceptable here: a redacted test fixture is a nuisance, a leaked
key is not.
"""

import re

from pydantic import BaseModel, ConfigDict

REDACTION = "[redacted: {label}]"


class Finding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    line: int
    excerpt: str


_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
    ("anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}")),
    ("groq key", re.compile(r"\bgsk_[A-Za-z0-9]{20,}")),
    ("github token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("aws access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("google api key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "json web token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    ),
    ("bearer credential", re.compile(r"\b[Bb]earer\s+[A-Za-z0-9._~+/-]{20,}")),
    ("url with credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s:/@]+:[^\s:/@]+@")),
    (
        "aws secret access key",
        re.compile(r"(?i)aws.{0,20}secret.{0,24}[:=]\s*[\"']?([A-Za-z0-9/+=]{40})"),
    ),
    # An assignment whose name says secret and whose value is long enough to be one. This is
    # the catch-all that survives a vendor nobody has heard of yet.
    #
    # `\w*` rather than `\b` in front, and it is the difference between working and not:
    # `\b` requires a non-word character before the keyword, and the commonest spelling of
    # all — `GROQ_API_KEY=` — has an underscore there. Measured: `api_key=…` was caught and
    # `GROQ_API_KEY=…`, `MY_API_KEY=…`, `DB_PASSWORD=…` were not, so the backstop for the
    # hardcoded-credential disqualifier did not fire on the one shape a real key arrives in.
    (
        "credential assignment",
        re.compile(
            r"(?i)\w*(?:api[_-]?key|secret|token|password|passwd|credential)\w*"
            r"\s*[:=]\s*[\"']?([A-Za-z0-9_\-./+]{16,})[\"']?"
        ),
    ),
)


def scan(text: str) -> list[Finding]:
    """Every key-shaped string in `text`, with the line it appeared on."""
    findings: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        for label, pattern in _PATTERNS:
            for match in pattern.finditer(line):
                value = match.group(0)
                findings.append(
                    Finding(
                        label=label,
                        line=number,
                        excerpt=_mask(value),
                    )
                )
    return findings


def redact(text: str) -> str:
    """Replace every key-shaped string with a label saying what was removed.

    Removing it silently would leave a reader wondering whether the tool was working;
    naming the shape tells them what happened without reprinting the secret.
    """
    for label, pattern in _PATTERNS:
        text = pattern.sub(REDACTION.format(label=label), text)
    return text


def _mask(value: str) -> str:
    """Enough to recognise which key it was, never enough to use it."""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}…{value[-2:]} ({len(value)} chars)"
