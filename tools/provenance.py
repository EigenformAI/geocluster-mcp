# NOTE: Heavy imports (pandas, geopandas) deferred to function bodies for fast MCP startup.

import os
import time
import json
import zipfile

from .config import atomic_output, default_results_dir, get_output_dir, resolve_path, unused_name


def summarize_provenance(workspace_path: str = None):
    """List all artifacts in results folder with metadata."""
    if workspace_path:
        results_dir = get_output_dir(workspace_path)
    else:
        results_dir = default_results_dir()  # was "results", relative to the server cwd

    if not os.path.exists(results_dir):
        return f"No results folder found at {results_dir}. No analysis performed yet."

    artifacts = []
    for f in os.listdir(results_dir):
        path = os.path.join(results_dir, f)
        if os.path.isfile(path) and not f.startswith("."):
            stats = os.stat(path)

            ftype = "Unknown Artifact"
            name_lower = f.lower()
            if "kmeans" in name_lower or "dbscan" in name_lower:
                ftype = "Clustering Result"
            elif "hist" in name_lower:
                ftype = "Histogram Plot"
            elif "map" in name_lower:
                ftype = "Map Plot"
            elif "scatter" in name_lower:
                ftype = "Scatter Plot"
            elif "anom" in name_lower:
                ftype = "Anomaly Detection"
            elif "clean" in name_lower or "subset" in name_lower:
                ftype = "Cleaned Data"
            elif ".zip" in name_lower:
                ftype = "Exported Archive"

            artifacts.append(
                {
                    "filename": f,
                    "type": ftype,
                    "size_kb": round(stats.st_size / 1024, 2),
                    "created": time.ctime(stats.st_ctime),
                }
            )

    summary_path = os.path.join(results_dir, "provenance_log.json")
    with atomic_output(summary_path, keep_ext=False, replace=True) as tmp, open(tmp, "w") as f:
        json.dump(artifacts, f, indent=2)

    return {
        "status": "success",
        "results_dir": results_dir,
        "total_artifacts": len(artifacts),
        "log_path": summary_path,
        "inventory": artifacts,
    }


def export_artifact(path: str = "all", format: str = "zip", workspace_path: str = None):
    """Archive a file or 'all' results as zip, or convert one CSV to xlsx or geojson."""
    resolved_file = None
    if path != "all":
        try:
            resolved_file = resolve_path(path)
        except ValueError as e:
            return f"Error: {str(e)}"

    if workspace_path:
        output_dir = get_output_dir(workspace_path)
    elif resolved_file and os.path.exists(resolved_file):
        output_dir = get_output_dir(resolved_file)
    else:
        output_dir = default_results_dir()

    if format == "zip":
        timestamp = int(time.time())
        zip_name = f"geocluster_export_{timestamp}.zip"
        zip_path = unused_name(os.path.join(output_dir, zip_name))  # two exports in one second
        zip_name = os.path.basename(zip_path)

        if path == "all" and not os.path.exists(output_dir):
            return f"Error: Results folder not found at {output_dir}"
        if path != "all" and not os.path.exists(resolved_file):
            return f"Error: File {path} not found."
        # built under a hidden temp name: a failed export leaves no partial zip for the next 'all' export to pack
        with atomic_output(zip_path, keep_ext=False) as tmp, zipfile.ZipFile(tmp, "w") as zipf:
            if path == "all":
                for root, dirs, files in os.walk(output_dir):
                    dirs[:] = [d for d in dirs if not d.startswith(".")]
                    for file in files:
                        if file == zip_name or file.startswith("."):  # temps of writes in progress
                            continue
                        try:
                            member = os.path.join(root, file)
                            zipf.write(member, os.path.relpath(member, output_dir))
                        except FileNotFoundError:  # replaced or removed while walking
                            continue
            else:
                zipf.write(resolved_file, os.path.basename(resolved_file))

        return {"status": "success", "output_path": zip_path}

    if format not in ("xlsx", "geojson"):
        return "Error: Format not supported. Use 'zip', 'xlsx', or 'geojson'."
    if not resolved_file or not resolved_file.lower().endswith(".csv"):
        return f"Error: {format} export only works for CSV files."
    stem = os.path.splitext(os.path.basename(resolved_file))[0]
    output_path = os.path.join(output_dir, f"{stem}.{format}")

    if format == "xlsx":
        try:
            import pandas as pd
            df = pd.read_csv(resolved_file)
            with atomic_output(output_path) as tmp:
                df.to_excel(tmp, index=False)
        except Exception as e:
            return f"Error converting to Excel: {str(e)}"

    else:
        try:
            import pandas as pd
            import geopandas as gpd
            df = pd.read_csv(resolved_file)

            x_col = next(
                (
                    c
                    for c in df.columns
                    if c.lower() in ["x", "lon", "longitude", "easting"]
                ),
                None,
            )
            y_col = next(
                (
                    c
                    for c in df.columns
                    if c.lower() in ["y", "lat", "latitude", "northing"]
                ),
                None,
            )

            if not x_col or not y_col:
                return "Error: Could not auto-detect coordinate columns."

            gdf = gpd.GeoDataFrame(
                df, geometry=gpd.points_from_xy(df[x_col], df[y_col])
            )
            with atomic_output(output_path) as tmp:
                gdf.to_file(tmp, driver="GeoJSON", layer=stem)
        except Exception as e:
            return f"Error converting to GeoJSON: {str(e)}"

    return {"status": "success", "output_path": output_path}
