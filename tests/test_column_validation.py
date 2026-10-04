import unittest

from column_validation import (
    canonical_data_type,
    validate_column_names,
    validate_data_types,
)
from main import simple_header


SCHEMA = [
    {"name": "product_id", "type": "STRING"},
    {"name": "Product", "type": "STRING"},
    {"name": "Qty", "type": "FLOAT"},
]


class ColumnValidationTests(unittest.TestCase):
    def validate(self, headers, *, extra="block", duplicate="block"):
        return validate_column_names(
            headers,
            SCHEMA,
            normalizer=simple_header,
            extra_column_policy=extra,
            duplicate_column_policy=duplicate,
        )

    def test_exact_columns_pass_and_order_is_ignored(self):
        result = self.validate(["Qty", "product_id", "Product"])

        self.assertTrue(result["can_process"])
        self.assertEqual(result["missing_columns"], [])
        self.assertEqual(result["unexpected_columns"], [])

    def test_headers_are_compared_after_cleaner_normalization(self):
        result = self.validate(["product id", "Product", "Qty"])

        self.assertTrue(result["can_process"])
        self.assertEqual(result["actual_columns"][0], "product_id")

    def test_renameable_name_mismatch_reaches_schema_review(self):
        result = self.validate(["product_id", "product"])

        self.assertFalse(result["can_process"])
        self.assertIn("Qty", result["missing_columns"])
        self.assertEqual(
            result["case_mismatches"],
            [{"expected": "Product", "uploaded": "product"}],
        )

        renameable = self.validate(["product_id", "product", "Qty"])
        self.assertTrue(renameable["can_process"])
        self.assertTrue(renameable["rename_required"])

    def test_genuinely_absent_column_blocks(self):
        result = self.validate(["product_id", "Product"])

        self.assertFalse(result["can_process"])
        self.assertEqual(result["absent_column_count"], 1)

    def test_final_review_requires_exact_corrected_names(self):
        result = validate_column_names(
            ["product_id", "product", "Qty"],
            SCHEMA,
            normalizer=simple_header,
            allow_renames=False,
        )

        self.assertFalse(result["can_process"])
        self.assertFalse(result["rename_required"])
        self.assertIn("Product", result["missing_columns"])

    def test_unexpected_column_uses_profile_policy(self):
        blocking = self.validate(["product_id", "Product", "Qty", "Notes"])
        warning = self.validate(
            ["product_id", "Product", "Qty", "Notes"],
            extra="warn",
        )
        allowed = self.validate(
            ["product_id", "Product", "Qty", "Notes"],
            extra="allow",
        )

        self.assertFalse(blocking["can_process"])
        self.assertTrue(warning["can_process"])
        self.assertTrue(warning["warning_reasons"])
        self.assertTrue(allowed["can_process"])
        self.assertFalse(allowed["warning_reasons"])

    def test_duplicate_and_empty_headers_are_detected(self):
        duplicate = self.validate(["product_id", "Product", "Qty", "Qty"])
        empty = self.validate(["product_id", "Product", "Qty", ""])

        self.assertFalse(duplicate["can_process"])
        self.assertEqual(duplicate["duplicate_columns"], ["Qty"])
        self.assertFalse(empty["can_process"])
        self.assertEqual(empty["empty_column_count"], 1)


class DataTypeValidationTests(unittest.TestCase):
    def inferred(self, column_types, *, non_null_count=3):
        return {
            name: {
                "type": data_type,
                "total_count": 3,
                "source_non_null_count": non_null_count,
            }
            for name, data_type in column_types.items()
        }

    def test_internal_and_schema_type_names_are_equivalent(self):
        inferred = self.inferred({
            "product_id": "STRING",
            "Product": "STRING",
            "Qty": "FLOAT64",
        })

        result = validate_data_types(inferred, SCHEMA)

        self.assertTrue(result["is_compatible"])
        self.assertEqual(result["type_mismatches"], [])
        self.assertEqual(canonical_data_type("BOOL"), "BOOLEAN")
        self.assertEqual(canonical_data_type("INT64"), "INTEGER")

    def test_integer_to_float_difference_is_reported_for_review(self):
        inferred = self.inferred({
            "product_id": "STRING",
            "Product": "STRING",
            "Qty": "INT64",
        })

        result = validate_data_types(inferred, SCHEMA)

        self.assertFalse(result["is_compatible"])
        self.assertEqual(result["type_mismatches"][0]["column"], "Qty")

    def test_incompatible_type_is_reported_for_schema_review(self):
        inferred = self.inferred({
            "product_id": "STRING",
            "Product": "STRING",
            "Qty": "STRING",
        })

        result = validate_data_types(inferred, SCHEMA)

        self.assertFalse(result["is_compatible"])
        self.assertEqual(result["type_mismatches"][0]["column"], "Qty")
        self.assertEqual(result["type_mismatches"][0]["expected_type"], "FLOAT")
        self.assertEqual(result["type_mismatches"][0]["inferred_type"], "STRING")

    def test_empty_column_is_unverifiable_without_false_failure(self):
        inferred = self.inferred({
            "product_id": "STRING",
            "Product": "STRING",
            "Qty": "STRING",
        })
        inferred["Qty"]["source_non_null_count"] = 0

        result = validate_data_types(inferred, SCHEMA)

        self.assertTrue(result["is_compatible"])
        self.assertEqual(
            result["unverifiable_type_columns"],
            [{"column": "Qty", "expected_type": "FLOAT"}],
        )

    def test_date_to_timestamp_difference_is_reported_for_review(self):
        timestamp_schema = [{"name": "Ordered", "type": "TIMESTAMP"}]
        inferred = self.inferred({"Ordered": "DATE"})

        result = validate_data_types(inferred, timestamp_schema)

        self.assertFalse(result["is_compatible"])


if __name__ == "__main__":
    unittest.main()
