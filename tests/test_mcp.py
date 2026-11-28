"""MCP server tool parity with default_tools() and CLI wiring."""

from __future__ import annotations

import asyncio

from peer_agent.cli import _build_parser
from peer_agent.mcp import round_to_whole_weeks, server
from peer_agent.tools import default_tools


def test_mcp_server_exposes_every_default_tool():
    mcp_tools = asyncio.run(server.list_tools())
    mcp_names = {tool.name for tool in mcp_tools}
    registry_names = {tool.name for tool in default_tools(object())}
    assert mcp_names == registry_names


def test_mcp_round_to_whole_weeks_and_cli_subcommand():
    assert round_to_whole_weeks(10) == 7
    assert round_to_whole_weeks(11) == 14
    parsed = _build_parser().parse_args(["mcp"])
    assert parsed.command == "mcp"
