import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from tools import config, provenance


@pytest.mark.parametrize("format", ["xlsx", "geojson"])
def test_conversion_uses_run_results_and_preserves_source(workspace, format):
    source = workspace / "survey.csv" / "site.1.CSV"
    source.parent.mkdir()
    source.write_text("x,y,Au\n10,20,42\n")
    run = config.validate_call_run_dir("runs/A")
    token = config._CALL_RUN_DIR.set(run)
    try:
        result = provenance.export_artifact("survey.csv/site.1.CSV", format)
    finally:
        config._CALL_RUN_DIR.reset(token)

    assert source.read_text() == "x,y,Au\n10,20,42\n"
    output = Path(run) / "results" / f"site.1.{format}"
    assert result == {"status": "success", "output_path": str(output)}
    if format == "xlsx":
        import pandas as pd

        assert pd.read_excel(output).to_dict("records") == [{"x": 10, "y": 20, "Au": 42}]
    else:
        collection = json.loads(output.read_text())
        assert collection["name"] == "site.1"
        point = collection["features"][0]
        assert point["geometry"]["coordinates"] == [10, 20]
        assert point["properties"]["Au"] == 42


def test_relative_inputs_get_distinct_archives_beside_their_data(workspace, monkeypatch):
    monkeypatch.setattr(config, "RUN_DIR", None)
    monkeypatch.setattr(provenance.time, "time", lambda: 1700000000)
    data = workspace / "data"
    data.mkdir()
    archives = {}
    for name in ("a.csv", "b.csv"):
        (data / name).write_text(name)
        archives[name] = Path(provenance.export_artifact(f"data/{name}")["output_path"])

    assert len(set(archives.values())) == 2
    for name, path in archives.items():
        assert path.parent == data / "results"
        with ZipFile(path) as archive:
            assert archive.namelist() == [name]
            assert archive.read(name) == name.encode()


def test_export_all_preserves_subdirectories(workspace, monkeypatch):
    monkeypatch.setattr(config, "RUN_DIR", None)
    for folder in ("a", "b", ".hidden"):
        directory = workspace / "results" / folder
        directory.mkdir(parents=True)
        (directory / "x.csv").write_text(folder)
        (directory / ".partial").write_text("unfinished")

    with ZipFile(provenance.export_artifact()["output_path"]) as archive:
        assert sorted(archive.namelist()) == ["a/x.csv", "b/x.csv"]
        assert archive.read("a/x.csv") == b"a"
        assert archive.read("b/x.csv") == b"b"
