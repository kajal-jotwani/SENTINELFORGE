"""Request bodies. `extra="forbid"` throughout, matching the MCP tool contract.

A client that sent the wrong field learns so here rather than getting a result that quietly
ignored half its request.
"""

import unicodedata
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IngestRequest(Strict):
    filename: str = Field(min_length=1, max_length=255)
    content: str
    collection: Literal["docs", "repo"] = "docs"
    base64_encoded: bool = False

    @field_validator("filename")
    @classmethod
    def _sanitise(cls, value: str) -> str:
        """A filename is a citation label here, never a path.

        Nothing downstream opens it, so this is defence in depth — but a stored
        `../../etc/passwd` renders in a citation as though the corpus contained it, and a
        bidi override renders `‮gnp.exe` as `exe.png` in the same place.
        """
        # Checked before stripping: `strip()` would turn "\n.md" into the valid ".md",
        # which accepts a different filename rather than refusing this one.
        if any(unicodedata.category(character) in {"Cc", "Cf", "Co", "Cn"} for character in value):
            raise ValueError("filename must not contain control or formatting characters")
        cleaned = value.strip()
        if not cleaned or "\\" in cleaned or cleaned != PurePosixPath(cleaned).name:
            raise ValueError("filename must be a bare name, with no path separators")
        if cleaned in {".", ".."}:
            raise ValueError("filename must not be a path segment")
        return cleaned


class AskRequest(Strict):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=6, gt=0, le=20)
    collection: Literal["docs", "repo"] | None = None


class TaskRequest(Strict):
    prompt: str = Field(min_length=1, max_length=2000)
    target_files: list[str] = Field(default_factory=list, max_length=20)


class ApproveRequest(Strict):
    patch_id: str = Field(min_length=1, max_length=128)


class SandboxRequest(Strict):
    command: list[str] = Field(min_length=1, max_length=32)
    patch_id: str | None = Field(default=None, max_length=128)
