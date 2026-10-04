from collections import Counter


TYPE_ALIASES = {
    "BOOL": "BOOLEAN",
    "BOOLEAN": "BOOLEAN",
    "FLOAT": "FLOAT",
    "FLOAT64": "FLOAT",
    "INT64": "INTEGER",
    "INTEGER": "INTEGER",
    "STRING": "STRING",
    "DATE": "DATE",
    "TIMESTAMP": "TIMESTAMP",
}


def _unique_in_order(values):
    return list(dict.fromkeys(values))


def canonical_data_type(value):
    """Normalize admin and cleaner type names to a shared vocabulary."""
    normalized = str(value or "").strip().upper()
    return TYPE_ALIASES.get(normalized, normalized)


def _types_are_compatible(expected_type, inferred_type):
    """Require the selected profile type after normalizing equivalent names."""
    return expected_type == inferred_type


def validate_data_types(inferred_schema, schema_columns):
    """Compare inferred uploaded values with the selected profile's data types."""
    mismatches = []
    unverifiable_columns = []

    for column in schema_columns:
        if not isinstance(column, dict):
            continue

        column_name = str(column.get("name", "")).strip()
        if not column_name or column_name not in inferred_schema:
            # Column-name validation reports missing columns separately.
            continue

        inferred_info = inferred_schema[column_name]
        expected_raw = str(column.get("type", "") or "").strip().upper()
        inferred_raw = str(inferred_info.get("type", "") or "").strip().upper()
        expected_type = canonical_data_type(expected_raw)
        inferred_type = canonical_data_type(inferred_raw)

        total_count = int(inferred_info.get("total_count", 0) or 0)
        if "source_non_null_count" in inferred_info:
            non_null_count = int(inferred_info.get("source_non_null_count", 0) or 0)
        else:
            null_count = int(inferred_info.get("null_count", 0) or 0)
            non_null_count = max(total_count - null_count, 0)

        if total_count == 0 or non_null_count == 0:
            unverifiable_columns.append({
                "column": column_name,
                "expected_type": expected_raw or "Not configured",
            })
            continue

        if not expected_type:
            reason = "No data type is configured in the selected profile."
        elif not inferred_type:
            reason = "The uploaded data type could not be inferred."
        elif _types_are_compatible(expected_type, inferred_type):
            continue
        else:
            reason = "The inferred data type is incompatible with the profile."

        mismatches.append({
            "column": column_name,
            "expected_type": expected_raw or "Not configured",
            "inferred_type": inferred_raw or "Unknown",
            "reason": reason,
        })

    return {
        "type_mismatches": mismatches,
        "unverifiable_type_columns": unverifiable_columns,
        "is_compatible": not mismatches,
    }


def validate_column_names(
    uploaded_headers,
    schema_columns,
    *,
    normalizer,
    extra_column_policy="block",
    duplicate_column_policy="block",
    allow_renames=True,
):
    """Compare uploaded headers with a schema using the app's header normalizer."""
    expected_columns = [
        str(column.get("name", "")).strip()
        for column in schema_columns
        if isinstance(column, dict) and str(column.get("name", "")).strip()
    ]
    actual_columns = [normalizer(header) for header in uploaded_headers]

    expected_counts = Counter(expected_columns)
    actual_counts = Counter(column for column in actual_columns if column)
    expected_duplicates = [
        column for column in expected_columns if expected_counts[column] > 1
    ]
    duplicate_columns = [
        column for column in actual_columns if column and actual_counts[column] > 1
    ]

    expected_set = set(expected_columns)
    actual_set = set(actual_columns)
    missing_columns = [
        column for column in expected_columns if column not in actual_set
    ]
    unexpected_columns = _unique_in_order(
        column for column in actual_columns if column and column not in expected_set
    )
    empty_column_count = sum(not column for column in actual_columns)

    unexpected_by_casefold = {
        column.casefold(): column for column in unexpected_columns
    }
    case_mismatches = [
        {
            "expected": column,
            "uploaded": unexpected_by_casefold[column.casefold()],
        }
        for column in missing_columns
        if column.casefold() in unexpected_by_casefold
    ]

    normalized_extra_policy = (
        extra_column_policy if extra_column_policy in {"allow", "warn", "block"} else "block"
    )
    normalized_duplicate_policy = (
        duplicate_column_policy if duplicate_column_policy in {"warn", "block"} else "block"
    )

    renameable_count = min(len(missing_columns), len(unexpected_columns)) if allow_renames else 0
    renameable_missing_columns = missing_columns[:renameable_count]
    renameable_uploaded_columns = unexpected_columns[:renameable_count]
    absent_column_count = (
        max(len(missing_columns) - len(unexpected_columns), 0)
        if allow_renames
        else len(missing_columns)
    )
    unmatched_unexpected_columns = (
        unexpected_columns[renameable_count:]
        if allow_renames
        else unexpected_columns
    )

    blocking_reasons = []
    if not expected_columns:
        blocking_reasons.append("The selected profile has no expected columns.")
    if expected_duplicates:
        blocking_reasons.append("The selected profile contains duplicate column names.")
    if absent_column_count:
        blocking_reasons.append(
            "The file does not contain enough columns to provide every required column."
        )
    if empty_column_count:
        blocking_reasons.append("One or more uploaded columns have an empty name.")
    if unmatched_unexpected_columns and normalized_extra_policy == "block":
        blocking_reasons.append("The file contains unexpected columns.")
    if duplicate_columns and normalized_duplicate_policy == "block":
        blocking_reasons.append("The file contains duplicate columns.")

    warning_reasons = []
    if renameable_count:
        warning_reasons.append(
            "Some column names do not match the profile and must be corrected in Schema Review."
        )
    if unmatched_unexpected_columns and normalized_extra_policy == "warn":
        warning_reasons.append("The file contains unexpected columns allowed with a warning.")
    if duplicate_columns and normalized_duplicate_policy == "warn":
        warning_reasons.append("The file contains duplicate columns allowed with a warning.")

    return {
        "expected_columns": expected_columns,
        "actual_columns": actual_columns,
        "missing_columns": _unique_in_order(missing_columns),
        "unexpected_columns": unexpected_columns,
        "duplicate_columns": _unique_in_order(duplicate_columns),
        "expected_duplicate_columns": _unique_in_order(expected_duplicates),
        "case_mismatches": case_mismatches,
        "renameable_missing_columns": _unique_in_order(renameable_missing_columns),
        "renameable_uploaded_columns": _unique_in_order(renameable_uploaded_columns),
        "unmatched_unexpected_columns": _unique_in_order(unmatched_unexpected_columns),
        "absent_column_count": absent_column_count,
        "rename_required": bool(renameable_count),
        "empty_column_count": empty_column_count,
        "extra_column_policy": normalized_extra_policy,
        "duplicate_column_policy": normalized_duplicate_policy,
        "blocking_reasons": blocking_reasons,
        "warning_reasons": warning_reasons,
        "can_process": not blocking_reasons,
    }
