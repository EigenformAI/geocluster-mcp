# Geocluster MCP as a stdio container, published to ghcr.io and listed in the official MCP Registry.
#
#   docker run -i --rm --mount type=bind,src=/path/to/your/project,dst=/workspace \
#     ghcr.io/eigenformai/geocluster-mcp:<version>
#
# Every tool resolves paths inside /workspace; outputs land in results/ beside each input.

FROM python:3.12-slim-bookworm

# The MCP Registry verifies image ownership through this label; it must equal server.json's name.
LABEL io.modelcontextprotocol.server.name="io.github.EigenformAI/geocluster-mcp" \
      org.opencontainers.image.source="https://github.com/EigenformAI/geocluster-mcp" \
      org.opencontainers.image.description="MCP server with 45 exploration-geoscience tools" \
      org.opencontainers.image.licenses="Apache-2.0"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so code changes do not rebuild the scientific stack.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY LICENSE NOTICE main.py ./
COPY tools ./tools
COPY training ./training

RUN useradd --create-home --uid 1000 geocluster \
    && mkdir -p /workspace \
    && chown geocluster:geocluster /workspace
USER geocluster

# matplotlib and numba (via umap-learn) need writable cache folders; Agg because there is no display.
ENV PATH="/app/.venv/bin:${PATH}" \
    MCP_WORKSPACE_ROOT=/workspace \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba

# stdio transport: FastMCP's default for mcp.run(). stdout carries the protocol.
CMD ["python", "-c", "from main import mcp; mcp.run()"]
