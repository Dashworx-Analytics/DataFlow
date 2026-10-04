"""Privacy-conscious activity logging for successful DataFlow processing runs."""

from __future__ import annotations

import json
from urllib import request as urllib_request


def build_processing_activity(
    selected_profile,
    file_extension,
    processed_sheet_names,
    raw_dataframes,
    inferred_schemas,
    selected_types,
    column_renames,
):
    """Build activity metadata without including filenames, file contents, or cell values."""
    sheet_names = [str(name)[:200] for name in processed_sheet_names]
    type_changes = []

    for sheet_name in processed_sheet_names:
        inferred_columns = inferred_schemas.get(sheet_name, {})
        sheet_types = selected_types.get(sheet_name, {})
        sheet_renames = column_renames.get(sheet_name, {})

        for original_name, selected_type in sheet_types.items():
            inferred_type = inferred_columns.get(original_name, {}).get("type")
            if not inferred_type or not selected_type or selected_type == inferred_type:
                continue

            final_name = str(sheet_renames.get(original_name, original_name)).strip() or str(original_name)
            type_changes.append({
                "sheet": str(sheet_name)[:200],
                "column": final_name[:200],
                "from_type": str(inferred_type)[:50],
                "to_type": str(selected_type)[:50],
            })

    row_count = sum(len(raw_dataframes[name]) for name in processed_sheet_names if name in raw_dataframes)
    column_count = sum(
        len(raw_dataframes[name].columns)
        for name in processed_sheet_names
        if name in raw_dataframes
    )
    normalized_extension = str(file_extension).lower().lstrip(".")

    return {
        "profile_id": selected_profile.get("id"),
        "profile_name": str(selected_profile.get("name", "")).strip()[:200],
        "schema_version": selected_profile.get("version"),
        "file_type": "csv" if normalized_extension == "csv" else "excel",
        "sheet_names": sheet_names,
        "sheet_count": len(sheet_names),
        "row_count": int(row_count),
        "column_count": int(column_count),
        "validation_performed": bool(selected_profile.get("columns")),
        "type_changes": type_changes,
        "type_change_count": len(type_changes),
    }


def record_processing_activity(project_url, publishable_key, payload, timeout=5):
    """Record a successful processing event; return False if logging is unavailable."""
    if not project_url or not publishable_key or not payload.get("profile_name"):
        return False

    endpoint = f"{project_url.rstrip('/')}/rest/v1/dataflow_processing_activity"
    activity_request = urllib_request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Prefer": "return=minimal",
            "apikey": publishable_key,
            "Authorization": f"Bearer {publishable_key}",
        },
        method="POST",
    )

    try:
        with urllib_request.urlopen(activity_request, timeout=timeout) as response:
            return 200 <= response.status < 300
    except Exception as exc:
        # Activity telemetry must never interrupt or invalidate successful data processing.
        print(f"DataFlow activity logging failed: {type(exc).__name__}")
        return False
