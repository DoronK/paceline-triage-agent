"""MCP server: same read-only tool surface as the agent, served over MCP.

Uses a mocked Sentry transport with synthetic data only.
"""
from __future__ import annotations

import json

import httpx
import pytest

pytest.importorskip("mcp")

from triage_agent.agent import _tools_schema  # noqa: E402
from triage_agent.mcp_server import build_server  # noqa: E402
from triage_agent.sentry_client import SentryReadOnlyClient  # noqa: E402


def _client(seen: list[httpx.Request]) -> SentryReadOnlyClient:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/releases/"):
            return httpx.Response(200, json=[{"version": "1.2.3"}])
        if request.url.path.endswith("/events/latest/"):
            return httpx.Response(200, json={"eventID": "e1"})
        return httpx.Response(200, json={"id": "42", "title": "Synthetic crash"})

    return SentryReadOnlyClient("t", "org", "proj",
                                transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_tool_names_match_the_agent_and_are_read_only():
    server = build_server(lambda: _client([]))
    listed = await server.list_tools()
    assert {t.name for t in listed} == {t["name"] for t in _tools_schema()}
    assert all(t.annotations and t.annotations.read_only_hint for t in listed)


@pytest.mark.asyncio
async def test_calls_reach_sentry_with_get_only():
    seen: list[httpx.Request] = []
    server = build_server(lambda: _client(seen))
    issue = await server.call_tool("get_issue", {"issue_id": "42"})
    event = await server.call_tool("get_latest_event", {"issue_id": "42"})
    rels = await server.call_tool("list_releases", {})
    assert json.loads(issue.content[0].text)["title"] == "Synthetic crash"
    assert json.loads(event.content[0].text)["eventID"] == "e1"
    assert json.loads(rels.content[0].text)[0]["version"] == "1.2.3"
    assert {r.method for r in seen} == {"GET"}


@pytest.mark.asyncio
async def test_client_is_built_lazily():
    built = []

    def factory():
        built.append(1)
        return _client([])

    server = build_server(factory)
    await server.list_tools()
    assert built == []
    await server.call_tool("list_releases", {})
    await server.call_tool("list_releases", {})
    assert built == [1]
