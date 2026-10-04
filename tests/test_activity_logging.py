import pandas as pd

from activity_logging import build_processing_activity


def test_build_processing_activity_records_profile_and_type_changes_only():
    payload = build_processing_activity(
        selected_profile={
            "id": "finance-ledger",
            "name": "Finance Ledger",
            "version": 4,
            "columns": [{"name": "amount", "type": "FLOAT64"}],
        },
        file_extension=".xlsx",
        processed_sheet_names=["Ledger"],
        raw_dataframes={"Ledger": pd.DataFrame({"amount": ["12.50"], "memo": ["private value"]})},
        inferred_schemas={
            "Ledger": {
                "amount": {"type": "FLOAT64", "sample_values": ["12.50"]},
                "memo": {"type": "STRING", "sample_values": ["private value"]},
            },
        },
        selected_types={"Ledger": {"amount": "STRING", "memo": "STRING"}},
        column_renames={"Ledger": {"amount": "transaction_amount", "memo": "memo"}},
    )

    assert payload["profile_name"] == "Finance Ledger"
    assert payload["file_type"] == "excel"
    assert payload["sheet_count"] == 1
    assert payload["row_count"] == 1
    assert payload["column_count"] == 2
    assert payload["validation_performed"] is True
    assert payload["type_changes"] == [{
        "sheet": "Ledger",
        "column": "transaction_amount",
        "from_type": "FLOAT64",
        "to_type": "STRING",
    }]
    assert "private value" not in str(payload)


def test_build_processing_activity_marks_profiles_without_validation():
    payload = build_processing_activity(
        selected_profile={"id": "new-business", "name": "New Business", "version": 1, "columns": []},
        file_extension="csv",
        processed_sheet_names=["upload"],
        raw_dataframes={"upload": pd.DataFrame({"id": []})},
        inferred_schemas={"upload": {"id": {"type": "STRING"}}},
        selected_types={"upload": {"id": "STRING"}},
        column_renames={"upload": {"id": "id"}},
    )

    assert payload["file_type"] == "csv"
    assert payload["validation_performed"] is False
    assert payload["type_change_count"] == 0
