from tools.hygiene import inspect_dataset


def test_inspect_legacy_excel_workbook(workspace):
    # A BIFF2 worksheet with a header and one measurement. No Excel writer required.
    (workspace / "assay.xls").write_bytes(bytes.fromhex(
        "0900 0400 0700 1000"                 # Begin worksheet
        "0400 0a00 0000 0000 000000 02 4375"  # A1: Cu
        "0200 0900 0100 0000 000000 2a00"     # A2: 42
        "0a00 0000"                           # End worksheet
    ))
    summary = inspect_dataset("assay.xls")
    assert isinstance(summary, dict), summary
    assert summary["columns"]["Cu"]["mean"] == 42
