"""MCP server package.

Importing the package registers every tool. Without this, the registry is populated only
as a side effect of importing `server`, so anything that reaches for `registry.invoke`
directly sees an incomplete tool set — which fails as "unknown tool" rather than as a
missing import, and is correspondingly confusing.
"""

from . import tools as _tools  # noqa: F401 — importing registers the tools
