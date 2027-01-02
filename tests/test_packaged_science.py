"""The installed scientific engine, driven as an agent drives it: through the MCP tools, reading only result text.

Set SCIENTIFIC_OWNER_TEST_BIN to an installed application's bin/geomodel-host. Like the other runtime-backed
test, this needs the checkout inside a runtime checkout, for the runtime's own scientific adapter.
"""
import asyncio
import csv
import io
import json
import os
import subprocess
from pathlib import Path

import pytest
from fastmcp import Client
from jsonschema import Draft7Validator

ENGINE = os.environ.get("SCIENTIFIC_OWNER_TEST_BIN")
pytestmark = pytest.mark.skipif(not ENGINE, reason="SCIENTIFIC_OWNER_TEST_BIN names no installed geomodel-host")
SCOPE = {"run_dir": "runs/ses_root", "actingSessionId": "ses_child", "rootConversationId": "ses_root", "invocationId": "call-1"}


@pytest.fixture
def agent(science, tmp_path, monkeypatch):
    """Call one tool and return its parsed text. An agent never sees the structured content."""
    process = subprocess.Popen(["node", str(Path(__file__).with_name("packaged_science_fixture.mjs")), ENGINE, str(tmp_path)],
                               stdout=subprocess.PIPE, text=True)
    try:
        monkeypatch.setenv("SCIENTIFIC_RUNTIME_URL", json.loads(process.stdout.readline())["url"])

        def call(operation, **arguments):
            async def journey():
                async with Client(science) as client:
                    return await client.call_tool(f"geomodel_{operation}", {**arguments, **SCOPE}, raise_on_error=False)
            (content,) = asyncio.run(journey()).content
            assert len(content.text.encode()) <= 50 * 1024, "the client would cut this result"
            value = json.loads(content.text)
            return value.get("result") or value["error"]
        yield call
    finally:
        process.terminate()
        process.wait(timeout=10)


def document(call, handle, max_bytes):
    """Read a planning document in pages, as its handle allows."""
    text, cursor = "", None
    while True:
        page = call("list_operations", projection={"kind": "range", "handle": handle}, max_bytes=max_bytes, cursor=cursor)
        text, cursor = text + page["data"]["text"], page["continuation_cursor"]
        if page["exhaustive"]:
            return json.loads(text)


def test_discovery_text_carries_names_pins_and_schemas(agent):
    def listing(**page):
        names, cursor = [], None
        while True:
            result = agent("list_operations", projection={"kind": "summary"}, cursor=cursor, **page)
            names += [(item["entry_kind"], item["name"]) for item in result["data"]["items"]]
            cursor = result["continuation_cursor"]
            if result["exhaustive"]:
                return names
            assert page, "the default page must hold the whole list"

    names = listing()
    assert {("operation", "apply"), ("operation", "submit_job"), ("recipe", "branch_hypothesis_set")} <= set(names)
    assert listing(max_bytes=6000) == listing(max_bytes=14000) == names

    (runtime,) = agent("list_operations", projection={"kind": "compile_runtime"})["data"]["items"]
    ready = {profile["profile"]: profile["state"] for profile in runtime["descriptor"]["profiles"] if profile["state"]["kind"] == "ready"}
    pins = ready["compile-predict-dev/0"]["pins"]
    assert {"expected_loopstructural_manifest_digest", "expected_simpeg_manifest_digest"} <= pins.keys()
    assert all(pin.startswith("sha256:") for pin in pins.values())
    assert runtime["descriptor"]["qualifiers"] and all(isinstance(text, str) for text in runtime["descriptor"]["qualifiers"])

    selected = agent("list_operations", projection={"kind": "compile_runtime"}, max_bytes=2000)["data"]["document"]
    assert document(agent, selected["handle"], 2000) == runtime

    apply = {"kind": "descriptor", "entry_kind": "operation", "name": "apply"}
    (whole,) = agent("list_operations", projection=apply)["data"]["items"]
    assert {"name", "selections"} <= whole["descriptor"]["request_schema"]["definitions"]["HypothesisV0"]["properties"].keys()
    selected = agent("list_operations", projection=apply, max_bytes=6000)["data"]["document"]
    assert document(agent, selected["handle"], 30000) == whole
    command = {"command_id": "c", "idempotency_key": "c", "target_ref": "main", "batch": {"operations": []}}
    Draft7Validator(whole["descriptor"]["request_schema"]).validate({**command, "principal": "host", "session_id": "host"})

    refused = agent("fetch_artifact", digest=selected["digest"], offset=0, max_bytes=1000)
    assert refused["code"] == "read.scope"
    assert "list_operations" in refused["nextAction"] and "handle" in refused["nextAction"]


def test_refused_reads_name_the_way_forward(agent):
    unknown = agent("list_operations", projection={"kind": "descriptor", "entry_kind": "operation", "name": "create_object"})
    assert unknown["code"] == "catalog.selection"
    assert '{"kind":"summary"}' in unknown["nextAction"] and "geomodel_apply" in unknown["nextAction"]

    ref_name = agent("query", commit="main", object_kind="hypothesis")
    assert ref_name["code"] == "read.integrity"
    assert '{"kind":"head","name":"main"}' in ref_name["nextAction"]
    page_size = agent("query", commit="main", object_kind="hypothesis", max_bytes=1)
    assert page_size["code"] == "read.request" and "commit" not in page_size["nextAction"]
    assert agent("get", anchor={"kind": "head", "name": "main"})["envelope"]["commit_id"] is None


STATIONS = """station,easting_m,northing_m,elevation_m
S01,0.5,0.5,2.0
S02,1.5,0.5,2.0
"""


def test_an_empty_project_gains_hypotheses_and_an_experiment_without_a_job(agent):
    def create(key, *records):
        """Preview, apply, and return the exact revision of each new record, all from text."""
        head = agent("get", anchor={"kind": "head", "name": "main"})["envelope"]["commit_id"]
        command = {"command_id": key, "idempotency_key": key, "target_ref": "main", "expected_ref_head": head,
                   "batch": {"base_commit": head, "operations": [
                       {"op": "create_object", "object": {"schema": "geomodel.object/0", "object_id": name, "extensions": {},
                                                          "body": {"kind": name.split(":")[0].replace("-", "_"), "body": body}}}
                       for name, body in records]}}
        preview = agent("preview_operations", command=command)
        receipt = agent("apply", **command)
        assert receipt["status"] == "applied", receipt
        assert receipt["result_commit"] == preview["would_be_commit"]
        return [{"object_id": name, "revision_id": revision}
                for (name, _), revision in zip(records, receipt["written_revisions"], strict=True)]

    below, above = create("units", *[(f"feature:{side}", {
        "name": side, "feature_kind": "unit", "material_bearing": True, "description": f"Rock {side} the contact"}) for side in ("below", "above")])
    planes = create("planes", *[(f"planar-structural-model:{name}", {
        "origin_xyz_m": [0, 0, 0], "maximum_xyz_m": [2, 1, 1],
        "interface_points_xyz_m": [[x, 0, 0.5], [x, 1, 0.5]],
        "orientation_points": [{"project_xyz_m": [x, 0.5, 0.5], "normal_project_xyz": [1, 0, 0]}],
        "above_feature_revision": above, "below_feature_revision": below, "classification_tolerance": 1e-9})
        for name, x in (("west", 0.8), ("east", 1.2))])
    interpretations = create("densities", *[(f"interpretation:{unit['object_id'].split(':')[1]}", {
        "claim": "Assumed density contrast", "subject_revisions": [unit], "provenance_source_revisions": [], "generated_analysis": False})
        for unit in (below, above)])
    (density,) = create("density", ("physical-property-model:density", {
        "property": "density_contrast", "canonical_unit": "kg/m3", "assignments": [
            {"material_feature_id": unit["object_id"], "interpretation_basis_feature_revision": unit["revision_id"],
             "value": {"kind": "fixed", "quantity": {"value": value, "quantity_kind": "density_contrast", "unit": "kg/m3"}},
             "interpretation_revision": basis}
            for unit, basis, value in zip((below, above), interpretations, (-100.0, 200.0), strict=True)]}))
    # Station rows become a survey once their frame, datum and units are known.
    rows = list(csv.DictReader(io.StringIO(STATIONS)))
    (survey,) = create("survey", ("survey:stations", {
        "coordinate_frame": {"crs": "EPSG:28350", "projected": True, "right_handed": True, "axis_order": ["x", "y", "z"],
                             "axis_unit": "m", "vertical_kind": "elevation", "vertical_positive": "up", "vertical_datum": "AHD"},
        "stations": [{"datum_id": row["station"], "project_xyz_m": [float(row[key]) for key in ("easting_m", "northing_m", "elevation_m")]} for row in rows],
        "datum_layout": [row["station"] for row in rows],
        "channel": {"method": "gravity", "quantity": "acceleration", "direction_project_xyz": [0, 0, 1], "unit": "m/s2"},
        "inducing_field_project_xyz": None}))

    hypotheses = create("hypotheses", *[(f"hypothesis:{name}", {
        "name": f"Contact in the {name}", "assumptions": ["Density contrasts are assumed"],
        "selections": [below, above, plane, *interpretations, density]}) for name, plane in zip(("west", "east"), planes, strict=True)])
    (realization,) = create("realization", ("realization:west", {"hypothesis_revision": hypotheses[0], "assignments": {}}))
    (experiment,) = create("experiment", ("experiment:west", {
        "hypothesis_revision": hypotheses[0], "realization_revisions": [realization], "survey_revision": survey,
        "property_model_revisions": [density], "observables": ["gravity_vertical"], "requested_derivatives": [], "precision": "float64",
        "mesh_spec": {"mesh_kind": "tensor", "origin_xyz_m": [0, 0, 0], "cell_widths_x_m": [1, 1], "cell_widths_y_m": [1],
                      "cell_widths_z_m": [1], "cell_order": "x-fastest", "active_cell_rule": {"kind": "all"}}}))

    commit = agent("get", anchor={"kind": "head", "name": "main"})["envelope"]["commit_id"]
    found = agent("query", commit=commit, object_kind="hypothesis")
    assert found["exhaustive"] and {hypothesis["revision_id"] for hypothesis in hypotheses} <= {
        item["revision"]["revision_id"] for item in found["items"]}

    def saved(revision):
        return agent("get", anchor={"kind": "revision", "revision": revision})["envelope"]["object"]["body"]["body"]
    for hypothesis, plane in zip(hypotheses, planes, strict=True):
        assert saved(hypothesis)["selections"] == [below, above, plane, *interpretations, density]
    assert saved(realization)["hypothesis_revision"] == hypotheses[0]
    pins = {"hypothesis_revision": hypotheses[0], "realization_revisions": [realization], "survey_revision": survey,
            "property_model_revisions": [density]}
    assert saved(experiment).items() >= pins.items()

    session = agent("session")["session"]
    assert session["budget_usage"]["consumed"]["job_count"] == session["budget_usage"]["outstanding"]["job_count"] == 0
