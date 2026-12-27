"""Check the grids, sample values and formats of the files written by the tools."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point

from tools import features, hygiene, spatial


def write_raster(path, data, pixel_size=1, nodata=None):
    count, height, width = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        crs="EPSG:3857",
        nodata=nodata,
        transform=from_origin(10, 20, pixel_size, pixel_size),
        count=count,
        width=width,
        height=height,
        dtype=data.dtype,
    ) as dst:
        dst.write(data)


def test_unsigned_normalized_difference(workspace):
    data = np.array([[[1, 200]], [[2, 100]]], dtype="uint8")
    write_raster(workspace / "unsigned.tif", data)
    result = features.band_math("unsigned.tif", "(b1-b2)/(b1+b2)")
    with rasterio.open(result["output_path"]) as src:
        np.testing.assert_allclose(src.read(1), [[-1 / 3, 1 / 3]])


def test_band_math_masks_only_missing_operands(workspace):
    data = np.array(
        [[[10000, 45000, 30000], [200, 65535, 24000]], [[30000, 30000, 50000], [200, 1200, 65535]]],
        dtype="uint16",
    )
    write_raster(workspace / "survey.tif", data, nodata=65535)
    result = features.band_math("survey.tif", "(b1-b2)/(b1+b2)")
    with rasterio.open(result["output_path"]) as src:
        values = src.read(1, masked=True)
        np.testing.assert_array_equal(values.mask, [[False] * 3, [False, True, True]])
        np.testing.assert_allclose(values.compressed(), [-0.5, 0.2, -0.25, 0])

    result = features.band_math("survey.tif", "np.where(b1 > 200, 1, 0)")
    with rasterio.open(result["output_path"]) as src:
        values = src.read(1, masked=True)
        np.testing.assert_array_equal(values.mask, [[False] * 3, [False, True, False]])


@pytest.mark.parametrize("operation", [features.compute_gradient, features.texture_features])
def test_single_plane_features_on_three_bands(workspace, operation):
    write_raster(workspace / "rgb.tif", np.arange(27, dtype="uint8").reshape(3, 3, 3))
    with rasterio.open(operation("rgb.tif")["output_path"]) as src:
        assert src.dtypes == ("float32",)
        assert src.read(1).max() > 0


@pytest.mark.parametrize("bands, reference_bands", [(3, 1), (1, 3)])
def test_alignment_uses_reference_geometry_and_source_samples(workspace, bands, reference_bands):
    values = np.arange(bands, dtype="float32") + 1.25
    data = np.broadcast_to(values[:, None, None], (bands, 4, 4))
    write_raster(workspace / "source.tif", data, nodata=-9999)
    write_raster(workspace / "grid.tif", np.zeros((reference_bands, 2, 2), dtype="uint8"), 2)
    result = spatial.align_grids("source.tif", "grid.tif")
    assert isinstance(result, dict), result
    with rasterio.open(result["output_path"]) as src:
        assert src.transform == from_origin(10, 20, 2, 2)
        assert src.shape == (2, 2)
        assert src.dtypes == ("float32",) * bands
        assert src.nodata == -9999
        np.testing.assert_allclose(src.read()[:, 0, 0], values)


def test_verbose_statistics_mask_each_band_and_keep_first_band_summary(workspace):
    data = np.array([[[1, 3], [np.nan, np.nan]], [[np.nan] * 2] * 2, [[9] * 2] * 2])
    write_raster(workspace / "survey.tif", data, nodata=np.nan)
    report = hygiene.inspect_raster("survey.tif", verbose=True)
    assert report["statistics"] == {"min": 1, "max": 3, "mean": 2, "std": 1}
    assert report["band_statistics"] == [
        report["statistics"],
        {"min": None, "max": None, "mean": None, "std": None},
        {"min": 9, "max": 9, "mean": 9, "std": 0},
    ]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("known_crs", [True, False])
def test_vector_output_uses_geojson_and_assigns_missing_crs(workspace, known_crs):
    points = gpd.GeoDataFrame({"id": [1]}, geometry=[Point(1, 0)], crs="EPSG:4326")
    points.to_file(workspace / "points.shp")
    if not known_crs:
        (workspace / "points.prj").unlink()
    result = spatial.reproject("points.shp", "EPSG:3857", source_crs=None if known_crs else "EPSG:4326")
    assert isinstance(result, dict), result
    output = Path(result["output_path"])
    assert output.suffix == ".geojson"
    assert gpd.read_file(output).geometry.x.iloc[0] == pytest.approx(111319.49)


def test_csv_reprojection_preserves_table_format(workspace):
    (workspace / "points.csv").write_text("x,y\n1,0\n")
    result = spatial.reproject("points.csv", "EPSG:3857", "x", "y", "EPSG:4326")
    assert result["output_path"].endswith(".csv")
    assert pd.read_csv(result["output_path"]).x.iloc[0] == pytest.approx(111319.49)
