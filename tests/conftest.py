"""Shared pytest setup: put the MCP server root on sys.path and provide a
workspace fixture that monkeypatches tools.config.WORKSPACE_ROOT (it is read
at import time from MCP_WORKSPACE_ROOT)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

@pytest.fixture
def workspace(tmp_path, monkeypatch) -> Path:
    """A throwaway workspace; tools resolve paths inside it."""
    import tools.config as cfg

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(cfg, "WORKSPACE_ROOT", str(ws))
    return ws


@pytest.fixture
def science(tmp_path, monkeypatch):
    from fastmcp import FastMCP

    from tools import config, geomodel, runctx

    monkeypatch.setattr(config, "WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.setattr(runctx, "SHARED", True)
    token = tmp_path / "control"
    token.write_text("private-control")
    monkeypatch.setenv("SCIENTIFIC_RUNTIME_URL", "http://127.0.0.1:3001/internal/science")
    monkeypatch.setenv("SCIENTIFIC_RUNTIME_TOKEN_FILE", str(token))
    server = FastMCP("science")
    server.add_middleware(runctx.RunDirMiddleware())
    geomodel.register_tools(server)
    return server
