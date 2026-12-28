import pytest

from tools.hygiene import query_data
from tools.verification import verify_claims


@pytest.mark.parametrize("fields", [
    {"rows": [0]}, {"rows": []}, {"rows": ["bad", 1]}, {"rows": [0, 1.5]},
    {"rows": "01"}, {"rows": [False, 1]}, {"rows": [1, 0]}, {"rows": [0, 2]},
    {"operation": "mean", "value": "bad"}, {"value": "inf"},
    {"tolerance": "bad"}, {"tolerance": -1}, {"tolerance": "nan"},
    {"column": []}, {"operation": []},
])
def test_bad_claim_cannot_match_or_interrupt_batch(workspace, fields):
    (workspace / "samples.csv").write_text("Au\n1\n9\n")
    claim = {"column": "Au", "value": 9}
    result = verify_claims([{**claim, **fields}, {**claim, "rows": [1, 1]}], "samples.csv")
    assert result["summary"] == "1 verified, 0 failed, 1 not found"
    assert result["not_found"][0]["reason"]
    assert result["verified"][0]["rows"] == [1, 1]


def test_exact_uses_text_membership_or_numeric_tolerance(workspace):
    (workspace / "samples.csv").write_text("assay,Au\n12,1\nND,9\n")
    result = verify_claims([
        {"column": "assay", "value": 12},
        {"column": "assay", "value": "ND"},
        {"column": "assay", "value": "12.0"},
        {"column": "Au", "value": 9, "rows": [0, 0]},
        {"column": "Au", "value": 9.05},
    ], "samples.csv")
    assert [c["actual"] for c in result["verified"]] == [12, "ND", 9]
    assert [c["actual"] for c in result["failed"]] == [None, 1]


def test_column_count_matches_describe_without_changing_total_rows(workspace):
    (workspace / "samples.csv").write_text("id,Au\n1,1\n2,4\n3,\n4,2\n5,3\n")
    count = query_data("samples.csv", "describe", columns=["Au"])["describe"]["Au"]["count"]
    assert count == 4
    claim = {"column": "Au", "operation": "count"}
    result = verify_claims([
        {**claim, "value": count},
        {**claim, "value": 2, "rows": [1, 3]},
        {**claim, "value": 0, "rows": [2, 2]},
        {**claim, "value": 5},
    ], "samples.csv")
    assert result["total_rows"] == 5
    assert [c["actual"] for c in result["verified"]] == [4, 2, 0]
    assert [c["actual"] for c in result["failed"]] == [4]
