"""MCP server (stdio) exposing the agent's read-only Sentry tools.

The three tools are the same ones the triage agent uses (see
``agent._tools_schema``), backed by ``SentryReadOnlyClient``. Nothing here can
write, resolve or assign anything in Sentry.

Run: ``triage-mcp`` (needs the ``mcp`` extra and the SENTRY_* env vars).
"""
from __future__ import annotations

import json
import sys
from typing import Any, Callable

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from .config import Settings, load_env
from .sentry_client import SentryReadOnlyClient

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                            openWorldHint=True)


def build_server(sentry_factory: Callable[[], SentryReadOnlyClient]) -> MCPServer:
    """Build the server. The Sentry client is created on first tool call."""
    server = MCPServer("paceline-triage-agent")
    holder: dict[str, SentryReadOnlyClient] = {}

    def sentry() -> SentryReadOnlyClient:
        if "client" not in holder:
            holder["client"] = sentry_factory()
        return holder["client"]

    def dump(data: Any) -> str:
        return json.dumps(data, default=str)

    @server.tool(description="Fetch Sentry issue metadata (title, counts, "
                             "first/last seen, status).", annotations=READ_ONLY,
                 structured_output=False)
    def get_issue(issue_id: str) -> str:
        return dump(sentry().get_issue(issue_id))

    @server.tool(description="Fetch the latest event (stacktrace, tags, context) "
                             "for an issue.", annotations=READ_ONLY,
                 structured_output=False)
    def get_latest_event(issue_id: str) -> str:
        return dump(sentry().get_latest_event(issue_id))

    @server.tool(description="List recent app releases (to assess regressions).",
                 annotations=READ_ONLY, structured_output=False)
    def list_releases() -> str:
        return dump(sentry().list_releases())

    return server


def _default_sentry() -> SentryReadOnlyClient:
    s = Settings.from_env()  # raises RuntimeError when SENTRY_* are missing
    return SentryReadOnlyClient(token=s.sentry_token, org=s.sentry_org,
                                project=s.sentry_project,
                                base_url=s.sentry_base_url)


def main() -> int:
    load_env()
    try:
        Settings.from_env()  # fail fast, before any client connects
    except RuntimeError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    build_server(_default_sentry).run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
