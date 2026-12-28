# Geocluster MCP

Geocluster MCP is a [Model Context Protocol](https://modelcontextprotocol.io) server with 64 tools: 45 exploration-data tools and 19 scientific-owner tools. Requests to clean drillhole geochemistry, cluster measurements, rank anomalies, or plot a magnetic survey run as pandas, rasterio, and scikit-learn operations against workspace files.

Paths must resolve inside one workspace. Derived outputs use workspace or conversation-specific `results/` folders. `verify_claims` compares reported numbers against source data.

- **Inputs:** CSV, Excel (`.xls` and `.xlsx`), and LAS (well logs) for tabular data; GeoTIFF for rasters.
- **Built with:** [FastMCP](https://github.com/jlowin/fastmcp), pandas, GeoPandas, rasterio, scikit-learn, UMAP.
- **Transport:** SSE by default; shared Streamable HTTP at `/mcp` for runtime conversations.

Native voxel creation and named revisions belong to the canonical project runtime. The legacy shared voxel store, stamping tools, direct CSV-to-voxel pipeline, text-classification publishing pipeline, and viewer-bundle exporter are retired.

## Tools

The default catalog contains 64 tools, grouped below. File arguments use workspace paths. The optional training tools are disabled by default.

### Inspect & profile

- `list_files(directory)`: list files in a workspace directory.
- `inspect_dataset(path)`: summarize the dataset's shape, column types, and statistics.
- `inspect_specific_columns(path, columns, ...)`: per-column stats, unique values, or value counts.
- `check_missing(path)`: columns with missing values.
- `inspect_raster(path, verbose)`: raster shape, CRS, bounds, transform, per-band stats.
- `profile_geochem(path, from_col, to_col, element_cols)`: depth-weighted mean, max, and grade-thickness for assay intervals.
- `query_data(path, operation, ...)`: use `describe`, `correlations`, `head`, `tail`, `value_counts`, `sample`, `percentiles`, or `filter_summary`. The last operation counts rows that match an expression and summarizes their numeric columns.

### Spatial

- `reproject(path, target_crs, ...)`: reproject vector data with a known CRS or CSV points (supply `x_col`, `y_col`, and `source_crs`). For rasters, use `align_grids` with a reference raster in the target CRS.
- `resample(path, scale_factor)`: change raster resolution (`0.5` halves, `2.0` doubles).
- `clip_to_extent(path, min_x, min_y, max_x, max_y, crs)`: clip a raster to a bounding box.
- `align_grids(source_path, reference_path)`: match a raster to a reference grid and CRS.

### Reshape & transform

- `normalize`, `standardize`, `log_transform`, `smooth`: per-column scaling and rolling-window smoothing.
- `pivot`, `melt`: reshape long-to-wide and back.
- `merge_datasets(path, right_path, on, how)`: join two datasets.
- `filter_rows(path, column, operator, value)`: row filter (`==`, `>`, `in`, `contains`, `not_null`, ...).
- `convert_dtype(path, columns, dtype, errors)`: cast columns to numeric, int, float, str, or datetime.

### Features

- `select_bands(path, indices)`: extract raster bands (1-based).
- `band_math(path, expression)`: raster algebra with `b1`, `b2`, ... for example `(b1-b2)/(b1+b2)`.
- `compute_gradient(path, method)`: edge detection (Sobel).
- `texture_features(path, method)`: texture rasters (entropy).
- `select_columns`, `compute_ratios(pairs)`: keep columns, or compute ratios like `Au_ppb/Cu_ppm`.
- `aggregate(path, spatial_op, statistic, ...)`: aggregate by grid cell (`grid:50`) or by category (`col:RockType`).

### Anomaly & ranking

- `compute_anomaly(path, columns, method)`: anomaly scores by z-score, MAD, or ratio.
- `threshold(path, column, value, mode)`: keep rows above or below a cutoff.
- `rank_by_metric(path, metric, top_n)`: top N rows by a metric.

### Clustering

- `reduce_dimensions(path, columns, method, n_components)`: PCA or UMAP. PCA also returns each component's `explained_variance_ratio`.
- `cluster(path, columns, algorithm, ...)`: k-means or DBSCAN.

### Visualization

- `plot_map(path, x_col, y_col, color_col)`: map from a raster or an x/y CSV.
- `plot_scatter`, `plot_histogram`, `plot_clusters`: standard plots, saved as PNG.

### Data cleaning (geology-aware)

- `validate_geology(path)`: scan a dataset for common quality issues across hole ids, coordinates, geochem columns, and detection limits.
- `detect_cleaning_issues(path, columns)`: granular per-column diagnosis.
- `fix_decimals(path, columns, ...)`: convert comma-decimal values (`1,23`) to dot-decimal.
- `parse_detection_limits(path, columns, method)`: turn `<0.01` style strings into numbers.
- `remove_duplicates`, `standardize_terms(column, mapping)`: dedupe rows, normalize categorical terms.

### Provenance, export & verification

- `summarize_provenance(workspace_path)`: list artifacts and write `provenance_log.json` in `results/` under the active run or, without a run, the workspace root. Pass a directory to select its `results/` folder. During a run, paths outside that run still use the run's `results/` folder.
- `export_artifact(path, format, ...)`: bundle results as `zip`, `xlsx`, or `geojson`.
- `verify_claims(claims, path)`: check numeric claims against the source data.

### Scientific owner

The 19 `geomodel_*` tools cover sessions, hypothesis queries and edits, source ingestion, scientific jobs, original-intent recovery, and review preparation. They call the runtime's private scientific adapter. The adapter owns binding authorization, source capture, and job ownership; MCP never opens the scientific store or runs its workers.

To use `geomodel_*`, run the [shared HTTP server](#shared-streamable-http) through the runtime supervisor with `SCIENTIFIC_RUNTIME_URL` and `SCIENTIFIC_RUNTIME_TOKEN_FILE` configured. The runtime scope hook must supply trusted conversation, session, and invocation IDs on every scientific call, including `geomodel_session`. A standalone SSE or stdio server cannot supply that context. On shared HTTP, `run_dir` alone is insufficient.

Mutations require a stable caller-selected action key. Reuse the original key and unchanged request after an unknown outcome, rather than submitting a new job.

## Setup

Requires Python 3.12 or later and [uv](https://github.com/astral-sh/uv). For the scientific integration, use the revision supplied by your runtime. For standalone exploration:

```bash
git clone https://github.com/EigenformAI/geocluster-mcp
cd geocluster-mcp
uv sync
```

## Running the server

Point `MCP_WORKSPACE_ROOT` at the directory that holds your data, then start the server:

```bash
MCP_WORKSPACE_ROOT=/path/to/your/project uv run python main.py
# Starting Geocluster MCP on http://0.0.0.0:7654/sse
```

If `MCP_WORKSPACE_ROOT` is unset it defaults to the current directory. Any path a tool receives is resolved inside the workspace, and a path that escapes it is rejected.

### Shared Streamable HTTP

The runtime uses one server for every conversation:

```bash
MCP_WORKSPACE_ROOT=/path/to/your/project MCP_TRANSPORT=http \
	MCP_HOST=127.0.0.1 MCP_PORT=7710 uv run python main.py
```

Connect a Streamable HTTP client to `http://127.0.0.1:7710/mcp`. Each tool call must supply `run_dir: "runs/<conversation-id>"`; the middleware selects that call's output folder before validating the ordinary tool arguments. The server requires a loopback host, no server-wide `GEOCLUSTER_RUN_DIR`, and disabled training in shared mode. It exposes `/healthz` with mode and in-flight work counts.

Synchronous tools run in a bounded worker pool. `MCP_TOOL_THREADS` and `MCP_TOOL_THREADS_PER_RUN` configure positive worker limits. Calls exceeding capacity wait for their run's permit; different conversations retain independent output contexts.

### stdio instead of SSE

For a stdio client, run the imported server directly:

```bash
MCP_WORKSPACE_ROOT=/path/to/your/project uv run python -c 'from main import mcp; mcp.run()'
```

### Docker (stdio, as listed in the MCP Registry)

Each release tag publishes `ghcr.io/eigenformai/geocluster-mcp`, listed in the official MCP Registry as `io.github.EigenformAI/geocluster-mcp`. The container speaks stdio, and the folder you mount at `/workspace` is its workspace:

```json
{
  "mcpServers": {
    "geocluster": {
      "command": "docker",
      "args": [
        "run", "-i", "--rm",
        "--mount", "type=bind,src=/path/to/your/project,dst=/workspace",
        "ghcr.io/eigenformai/geocluster-mcp:latest"
      ]
    }
  }
}
```

The container runs as UID 1000. On Linux, if your user has a different UID, add `"--user", "<your uid>:<your gid>"` before the image name so outputs can be written to the mounted folder.

## Connecting an MCP client

For an SSE-capable client, point it at the server URL:

```json
{
  "mcpServers": {
    "geocluster": {
      "url": "http://localhost:7654/sse"
    }
  }
}
```

## Outputs

Without a conversation folder, file-derived outputs use `results/` beside the input. SSE callers can select a server-wide `GEOCLUSTER_RUN_DIR=runs/<conversation-id>`. Shared HTTP callers select the folder per call with `run_dir`; inputs outside that folder produce `<run>/results/`. A chain whose input already lives in that run's `results/` folder keeps its outputs there.

Tools return their generated paths. Publication behavior is tool-specific: the shared CSV/raster/plot output helpers and ZIP export use atomic replacement, while other writers can write directly to their final paths. `summarize_provenance` lists generated evidence, and `export_artifact` bundles ordinary results.

## Example

`example/` holds a magnetic-survey raster (`mag_survey.tif`) and a sample geochemistry CSV (`my_csv.csv`). Run the server with the workspace pointed at the repo root, then ask an agent to, for example, inspect the raster, compute a texture or gradient layer, cluster the geochemistry, and plot the result.

## Design notes

- **Library loading:** heavy libraries are generally imported within tools; shared mode also warms the threadpool controller before serving concurrent work.
- **DataFrame cache:** `query_data` loads the file on a cache miss. The cache checks modification time, size, and inode before reusing a frame. It evicts the least recently used frames to stay within `MCP_CACHE_MAX_MB` (default 512 MiB). Frames larger than the budget, or half the budget on shared HTTP, are returned without caching.
- **Workspace isolation:** `resolve_path` refuses any path outside `MCP_WORKSPACE_ROOT`.

## FAQ

**Which MCP clients does this work with?**
Clients that support SSE, Streamable HTTP, or stdio through the corresponding startup command. Shared HTTP clients must include the per-call `run_dir` argument.

**Does the server need an API key?**
Ordinary exploration tools need no API key. Configure your client's model credentials in the client. Scientific tools require the runtime's private control credential and an authorized scientific binding. Optional training uses a separate model proxy and token.

**Can it overwrite or damage my data?**
Paths outside the workspace are rejected. Derived results go to the selected output folder and never replace an existing file: repeating an operation writes a numbered copy (`a_log-2.csv`). The raster tools `resample`, `clip_to_extent` and `align_grids`, and `export_artifact` to xlsx or geojson, still write under a fixed name. Check a tool's arguments before requesting edits.

**Is my data sent anywhere?**
Exploration tools process files locally. Your MCP client decides which tool outputs to send to its model. Scientific calls go to the runtime's scientific adapter.

If you enable standalone training (`GEOCLUSTER_TRAINING_ENABLED=1`), `generate_hypotheses` sends the session question and recorded tool names and arguments to `TRAINING_LLM_PROXY_URL` (defaults to `LLM_PROXY_URL`). That prompt excludes the recorded tool results. Shared HTTP does not allow training.

**Is it geology-specific, or does it work on any tabular and raster data?**
The spatial, transform, clustering, anomaly, and plotting tools are generic. The cleaning tools (`validate_geology`, `parse_detection_limits`, `profile_geochem`) assume drillhole and assay conventions.

**How is this different from just asking a model to write pandas code?**
The tools are pre-built, input-validated, and consistent between runs. The agent composes them instead of regenerating fragile scripts each time, and `verify_claims` audits the numbers afterwards.

## Licensing

- Original MCP code: [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution and scope.
- Third-party dependencies and material retain their own terms and copyright notices.
