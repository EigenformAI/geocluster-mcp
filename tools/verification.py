# NOTE: All heavy imports (pandas, numpy) are deferred to function bodies
# for fast MCP server startup (<2s). After the first call, Python's
# sys.modules cache makes repeated imports free.

import math

from .config import resolve_path
from .dataframe_cache import load


def verify_claims(
    claims: list[dict],
    path: str,
) -> dict:
    """
    Verify AI-generated numeric claims against source data.

    Purely deterministic — loads the dataset and checks each claim
    against the actual data. Does NOT modify the source file.

    Args:
        claims: List of claim dicts, each with:
            - "value": number, or text for an exact match in a string column
            - "column": str — column name in the dataset
            - "operation": "exact"|"mean"|"min"|"max"|"count"|"sum"|"median"|"std"
              "count" counts nonmissing values in the selected column and row range.
            - "rows": optional [start, end] — 0-indexed row range (inclusive)
            - "tolerance": optional float — relative tolerance, default 0.01 (1%)
        path: Path to the source data file

    Returns:
        dict with keys:
            - "verified": list of claims that matched within tolerance
            - "failed": list of claims that did not match (includes actual value)
            - "not_found": missing data, malformed claims, or invalid operations
            - "source_file": the resolved path
            - "total_rows": number of rows in the dataset
    """
    from pandas.api.types import is_string_dtype

    resolved = resolve_path(path)
    df = load(resolved)

    verified = []
    failed = []
    not_found = []

    valid_operations = {"exact", "mean", "min", "max", "count", "sum", "median", "std"}

    for claim in claims:
        column = claim.get("column")
        operation = claim.get("operation", "exact")
        claimed_value = claim.get("value")
        row_range = claim.get("rows")
        tolerance = claim.get("tolerance", 0.01)

        if column is None or claimed_value is None:
            not_found.append({
                **claim,
                "reason": "missing required field 'column' or 'value'",
            })
            continue

        if not isinstance(column, str) or column not in df.columns:
            not_found.append({
                **claim,
                "reason": f"column '{column}' not found in dataset",
                "available_columns": list(df.columns[:20]),
            })
            continue

        if not isinstance(operation, str) or operation not in valid_operations:
            not_found.append({
                **claim,
                "reason": f"unknown operation '{operation}', must be one of {sorted(valid_operations)}",
            })
            continue

        series = df[column]
        if "rows" in claim:
            if (not isinstance(row_range, (list, tuple)) or len(row_range) != 2
                    or not all(type(index) is int for index in row_range)):
                not_found.append({**claim, "reason": "rows must be an inclusive pair of integers"})
                continue
            start, end = row_range
            if start < 0 or end >= len(df) or start > end:
                not_found.append({
                    **claim,
                    "reason": f"row range [{start}, {end}] out of bounds (dataset has {len(df)} rows)",
                })
                continue
            series = series.iloc[start:end + 1]

        try:
            if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
                raise ValueError("tolerance must be a finite, nonnegative number")
            if type(claimed_value) not in (str, int, float):
                raise ValueError("value must be a number or text")
            non_null = series.dropna()
            if operation == "exact" and is_string_dtype(series.dtype):
                if str(claimed_value) in non_null.values:
                    verified.append({**claim, "actual": claimed_value, "match": True})
                else:
                    failed.append({**claim, "actual": None, "reason": "value not found in column"})
                continue

            claimed_float = float(claimed_value)
            if not math.isfinite(claimed_float):
                raise ValueError("value must be finite")
            if operation == "count":
                actual = float(len(non_null))
            elif operation == "exact":
                numeric_series = non_null.astype(float)
                if len(numeric_series) == 0:
                    not_found.append({**claim, "reason": "no non-null values in range"})
                    continue
                closest = numeric_series.iloc[(numeric_series - claimed_float).abs().argmin()]
                actual = float(closest)
            else:
                numeric_series = non_null.astype(float)
                if len(numeric_series) == 0:
                    not_found.append({**claim, "reason": "no non-null numeric values in range"})
                    continue
                actual = float(getattr(numeric_series, operation)())
            if not math.isfinite(actual):
                raise ValueError("operation returned a non-finite value")
        except (ValueError, TypeError, OverflowError) as e:
            not_found.append({
                **claim,
                "reason": f"computation error: {str(e)}",
            })
            continue

        if claimed_float == 0 and actual == 0:
            match = True
        elif claimed_float == 0:
            match = abs(actual) < tolerance
        else:
            relative_error = abs(actual - claimed_float) / abs(claimed_float)
            match = relative_error <= tolerance

        result = {
            **claim,
            "actual": round(actual, 6),
            "match": match,
        }
        if not match:
            result["relative_error"] = round(
                abs(actual - claimed_float) / abs(claimed_float) if claimed_float != 0 else abs(actual),
                4,
            )
            failed.append(result)
        else:
            verified.append(result)

    return {
        "verified": verified,
        "failed": failed,
        "not_found": not_found,
        "source_file": resolved,
        "total_rows": len(df),
        "summary": f"{len(verified)} verified, {len(failed)} failed, {len(not_found)} not found",
    }
