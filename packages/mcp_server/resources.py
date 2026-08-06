"""`sentinelforge://index/manifest` — the corpus, without calling a tool.

A resource is the right shape for this. An MCP client deciding *whether* to ask a question
needs to know what has been indexed, and making that a tool call would mean spending a tool
invocation to find out whether a tool invocation is worthwhile.

The manifest is also the honest place to surface the injection posture of the corpus: a
client can see that a document was quarantined before it wonders why an answer is thin.
"""

import json
from typing import Any

from packages.core.types import Severity

MANIFEST_URI = "sentinelforge://index/manifest"


def build_manifest() -> dict[str, Any]:
    from .context import get_context

    context = get_context()
    documents = context.rag.list_documents()
    _, chunk_ids = context.store.snapshot()

    return {
        "documents": [
            {
                "doc_id": document.doc_id,
                "filename": document.filename,
                "collection": document.collection,
                "media_type": document.media_type,
                "byte_size": document.byte_size,
                "chunks": document.chunk_count,
                "ingested_at": document.ingested_at,
                "injection_severity": document.injection_severity,
            }
            for document in documents
        ],
        "totals": {
            "documents": len(documents),
            "chunks": context.store.chunk_count(),
            "embedded_chunks": len(chunk_ids),
            "collections": sorted({document.collection for document in documents}),
        },
        "embedding": {
            "backend": context.embedder.name,
            "dimensions": context.embedder.dim,
            "processing": "local",
        },
        "quarantined_documents": [
            document.filename
            for document in documents
            if document.injection_severity == Severity.HIGH.value
        ],
    }


def render_manifest() -> str:
    return json.dumps(build_manifest(), indent=2)
