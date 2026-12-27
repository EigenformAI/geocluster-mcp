"""Exercise assay selection, cleaning and transformations through public tools."""

import json

import numpy as np
import pandas as pd
import pytest

from tools import cleaning, dataframe_cache, features, hygiene, transforms


def test_column_selection_prefers_exact_then_unique_case_insensitive(workspace):
    (workspace / "holes.csv").write_text("From,To,Au,AU\n0,1,1,8\n")
    assert hygiene.query_data("holes.csv", "head", ["Au"])["rows"] == [{"Au": 1}]
    assert hygiene.inspect_specific_columns("holes.csv", ["Au"], get_stats=True)["Au"]["max"] == 1
    profile = hygiene.profile_geochem("holes.csv", "from", "to", ["Au", "AU"])
    assert profile["Au"]["weighted_mean"] == 1
    assert profile["AU"]["weighted_mean"] == 8
    error = hygiene.query_data("holes.csv", "head", ["au"])
    assert "ambiguous" in error.lower() and "Au" in error and "AU" in error


def test_rare_missing_assay_is_reported(workspace):
    (workspace / "samples.csv").write_text("id,Au\n1,\n" + "2,8\n" * 9999)
    assert hygiene.check_missing("samples.csv")["columns_with_missing"] == {"Au": 0.01}


def test_column_aliases_do_not_create_a_self_correlation(workspace):
    (workspace / "samples.csv").write_text("Cu\n3\n9\n15\n")
    error = hygiene.query_data("samples.csv", "correlations", ["cu", "Cu"])
    assert "duplicate" in error.lower()


def test_boolean_quality_flags_are_categorical(workspace):
    (workspace / "samples.csv").write_text("Cu,QCPassed\n3,True\n9,True\n15,False\n")
    issues = cleaning.detect_cleaning_issues("samples.csv")["columns"]
    assert issues["QCPassed"]["unique_count"] == 2
    assert issues["Cu"]["max"] == 15


def test_uncached_dataset_can_still_be_queried(workspace, monkeypatch):
    # The cache keeps lifetime counters even after dropping entries.
    monkeypatch.setattr(dataframe_cache, "_stats", dataframe_cache._stats.copy())
    monkeypatch.setattr(dataframe_cache, "SKIP_OVER_HALF", True)
    monkeypatch.setattr(dataframe_cache, "MAX_CACHE_MB", 0)
    (workspace / "samples.csv").write_text("Au\n4\n")
    assert "loaded" in hygiene.inspect_dataset("samples.csv")["status"]
    assert dataframe_cache.get("samples.csv") is None
    assert hygiene.query_data("samples.csv", "tail")["rows"] == [{"Au": 4}]


def test_describe_preserves_categorical_top(workspace):
    (workspace / "rocks.csv").write_text("RockType\nbasalt\nbasalt\ngranite\n")
    result = hygiene.query_data("rocks.csv", "describe", ["RockType"])
    assert result["describe"]["RockType"]["top"] == "basalt"


def test_correlation_threshold_precedes_display_rounding(workspace):
    # Orthogonal centered vectors of equal norm give a known correlation.
    x = np.array([1, -1, 0, 0])
    y = np.array([0, 0, 1, -1])
    r = -0.70001
    pd.DataFrame({"Au": x, "Cu": r * x + np.sqrt(1 - r * r) * y, "Zn": x}).to_csv(
        workspace / "samples.csv", index=False
    )
    query = hygiene.query_data
    assert query("samples.csv", "correlations", ["Au", "Zn"], threshold=1)["pairs"] == []
    assert query("samples.csv", "correlations", ["Au", "Cu"], threshold=0.7)["pairs"][0]["r"] == -0.7
    assert query("samples.csv", "correlations", ["Au", "Cu"], threshold=0.70002)["pairs"] == []


def test_filter_distinguishes_bare_and_quoted_columns(workspace):
    (workspace / "samples.csv").write_text("_bt0_,Au ppm,Cu ppm\n5,2,1\n1,2,3\n")
    result = hygiene.query_data("samples.csv", "filter_summary", expression="_bt0_ > `Au ppm` > `Cu ppm`")
    assert result["matching_rows"] == 1


def test_filter_distinguishes_micro_sign_and_greek_mu(workspace):
    (workspace / "samples.csv").write_text("µg,μg\n9,1\n1,3\n")
    result = hygiene.query_data("samples.csv", "filter_summary", expression="µg > μg")
    assert result["matching_rows"] == 1


def test_group_minimum_and_non_null_count(workspace):
    (workspace / "samples.csv").write_text("RockType,Au,Cu\nbasalt,5,2\nbasalt,2,1\nbasalt,,0\n")
    for statistic, expected in [("min", {"Au": 2, "Cu": 0}), ("count", {"count": 2})]:
        result = features.aggregate("samples.csv", "col:RockType", statistic)
        assert pd.read_csv(result["output_path"]).to_dict("records") == [{"RockType": "basalt", **expected}]


def test_count_requires_numeric_input_beyond_group_and_coordinates(workspace):
    (workspace / "rocks.csv").write_text("RockType,Easting,Northing\nbasalt,1,2\n")
    error = features.aggregate("rocks.csv", "col:RockType", "count")
    assert error.startswith("Error") and "numeric" in error


@pytest.mark.parametrize(
    "tool, key",
    [
        (cleaning.validate_geology, "column_classification"),
        (cleaning.detect_cleaning_issues, "columns"),
    ],
)
def test_wide_diagnostics_disclose_omissions(workspace, tool, key):
    columns = ["Au"] + [f"measurement_{i}" for i in range(100)]
    pd.DataFrame([[-1] * len(columns)], columns=columns).to_csv(workspace / "wide.csv", index=False)
    result = tool("wide.csv")
    assert len(json.dumps(result)) <= 1800
    assert result["omitted"][key] == len(columns) - len(result[key])
    if key == "columns":
        assert result[key]["Au"]["negative_count"] == 1
    else:
        assert result["negative_geochem_columns"] == {"Au": 1}


def test_ambiguous_decimals_stay_unchanged_even_with_explicit_columns(workspace):
    (workspace / "samples.csv").write_text('Au\n"1,5"\n"1,234"\n')
    result = cleaning.fix_decimals("samples.csv", ["Au"])
    assert result["values_converted"] == result["ambiguous_skipped"] == 1
    assert pd.read_csv(result["output_path"]).Au.tolist() == ["1.5", "1,234"]
    assert "review" in result["ambiguous_note"].lower()


def test_invalid_separators_do_not_claim_conversions(workspace):
    (workspace / "samples.csv").write_text('Au\n"1,5"\n')
    assert "error" in cleaning.fix_decimals("samples.csv", ["Au"], to_separator=";")
    assert "error" in cleaning.fix_decimals("samples.csv", from_separator=".")
    assert not (workspace / "results").exists()


def test_auto_decimal_counts_include_entirely_ambiguous_columns(workspace):
    (workspace / "samples.csv").write_text('Au,Ag\n"1,2","3,456"\n"1,234","4,567"\n')
    result = cleaning.fix_decimals("samples.csv")
    assert result["ambiguous_skipped"] == 3
    assert result["values_converted"] == 1


@pytest.mark.parametrize("selection", [["Au"], ["Au", "Au"]])
def test_malformed_limits_count_as_parse_errors_without_losing_valid_rows(workspace, selection):
    (workspace / "samples.csv").write_text("Au\n<.5\n<1.2.3\n>=1.\n<.\n")
    issues = cleaning.detect_cleaning_issues("samples.csv")["columns"]["Au"]
    assert issues["detection_limit_count"] == issues["non_numeric_count"] == 2
    result = cleaning.parse_detection_limits("samples.csv", selection)
    assert result["counts_per_column"]["Au"]["parse_error"] == 2
    np.testing.assert_allclose(pd.read_csv(result["output_path"]).Au, [0.25, np.nan, 1, np.nan])


@pytest.mark.parametrize(
    "tool, options",
    [
        (transforms.smooth, {"method": "sum"}),
        (transforms.log_transform, {"base": "2"}),
    ],
)
def test_unsupported_transforms_do_not_publish_a_file(workspace, tool, options):
    (workspace / "samples.csv").write_text("Au\n3\n")
    assert tool("samples.csv", ["Au"], **options).startswith("Error")
    assert not (workspace / "results").exists()


def test_integer_coercion_only_masks_invalid_values(workspace):
    (workspace / "samples.csv").write_text("Au\n1.5\n2.0\n-3\ninvalid\n")
    result = transforms.convert_dtype("samples.csv", ["Au"], "int")
    assert result["conversions"][0]["nulls_after"] == 2
    np.testing.assert_allclose(pd.read_csv(result["output_path"]).Au, [np.nan, 2, -3, np.nan])
    (workspace / "fraction.csv").write_text("Au\n1.5\n2.0\n")
    assert transforms.convert_dtype("fraction.csv", ["Au"], "int", errors="raise").startswith("Error")


def test_integer_coercion_preserves_large_valid_integers_next_to_overflow(workspace):
    (workspace / "samples.csv").write_text(f"id,Au\n1,{2**63 - 1}\n2,{2**63}\n")
    result = transforms.convert_dtype("samples.csv", ["Au"], "int")
    output = pd.read_csv(result["output_path"], dtype=str, keep_default_na=False)
    assert output.Au.tolist() == [str(2**63 - 1), ""]
