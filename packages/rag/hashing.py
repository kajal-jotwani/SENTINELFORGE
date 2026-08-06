"""Content identity.

Two hashes doing two different jobs:

- The **document** hash answers "has this file changed since we indexed it?". Normalising
  line endings and trailing whitespace first means a file that round-tripped through a
  Windows editor is not re-embedded for no reason. That is the whole of incremental
  re-indexing: only changed documents are re-embedded.
- The **chunk** hash answers "have we already embedded this exact text?", and it is the
  chunk's primary key. Because it is content-addressed rather than document-scoped, the
  same licence header across forty files costs one embedding instead of forty.
"""

import hashlib


def normalise(text: str) -> str:
    """Fold away differences that do not change what a document says."""
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    # Trailing newlines only. Stripping leading ones would fold a change that shifts every
    # line number in the file into "unchanged", leaving every citation off by one.
    return "\n".join(line.rstrip() for line in unified.split("\n")).rstrip("\n")


def content_hash(data: bytes, *, text: bool = True) -> str:
    """Hash a document's bytes, normalising first when they are text.

    The caller says whether this is text rather than the function guessing by attempting a
    decode: a PDF whose bytes happen to be valid UTF-8 would otherwise take the text path
    and pay for several full-file copies to fold line endings that carry no meaning.
    """
    if text:
        try:
            return hashlib.sha256(normalise(data.decode("utf-8-sig")).encode("utf-8")).hexdigest()
        except UnicodeDecodeError:
            pass
    return hashlib.sha256(data).hexdigest()


def chunk_hash(text: str) -> str:
    """The chunk's identity, and therefore its primary key."""
    return hashlib.sha256(normalise(text).encode("utf-8")).hexdigest()


def document_id(collection: str, filename: str) -> str:
    """Deterministic, so re-ingesting a file updates its row instead of creating a second.

    The schema's UNIQUE (collection, filename) says the same thing; deriving the id from
    the same pair means the two cannot disagree.
    """
    return hashlib.sha256(f"{collection}\x00{filename}".encode()).hexdigest()[:32]
