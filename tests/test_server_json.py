"""server.json is published to the official MCP Registry by .github/workflows/publish-mcp.yml."""

import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "io.github.EigenformAI/geocluster-mcp"


def test_server_json_matches_project_and_image():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    version = project["version"]

    assert server["name"] == NAME
    assert server["version"] == version
    assert len(server["description"]) <= 100
    (package,) = server["packages"]
    assert package["registryType"] == "oci"
    assert package["identifier"] == f"ghcr.io/eigenformai/geocluster-mcp:{version}"


def test_dockerfile_label_proves_image_ownership():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r'io\.modelcontextprotocol\.server\.name="([^"]+)"', dockerfile).group(1) == NAME
