import copy
import unittest

import matplotlib

matplotlib.use("Agg")

from src.visualization import (
    format_percentage,
    build_metrics_summary
)


def make_record():

    return {
        "requested_grasp_count": 5,
        "returned_grasp_count": 5,
        "valid_grasp_count": 4,
        "invalid_grasp_count": 1,
        "count_compliant": True,
        "structural_validity": 0.8,
        "valid_grasp_yield": 0.8,
        "latency_sec": 12.5,
        "total_tokens": 2500,
        "diversity": {
            "unique_grasp_count": 3,
            "duplicate_grasp_count": 1,
            "duplicate_rate": 0.25,
            "unique_grasp_rate": 0.75,
            "unique_grasp_yield": 0.6
        }
    }


class TestPercentageFormatting(unittest.TestCase):

    def test_standard_percentage(self):

        self.assertEqual(
            format_percentage(0.75),
            "75.0%"
        )

    def test_zero_percentage(self):

        self.assertEqual(
            format_percentage(0),
            "0.0%"
        )

    def test_full_percentage(self):

        self.assertEqual(
            format_percentage(1),
            "100.0%"
        )

    def test_excess_percentage(self):

        self.assertEqual(
            format_percentage(1.25),
            "125.0%"
        )

    def test_undefined_percentage(self):

        self.assertEqual(
            format_percentage(None),
            "N/A"
        )

    def test_custom_precision(self):

        self.assertEqual(
            format_percentage(2 / 3, decimals=2),
            "66.67%"
        )


class TestMetricsSummary(unittest.TestCase):

    def test_count_metrics(self):

        summary = build_metrics_summary(
            make_record()
        )

        for expected in [
            "Requested: 5",
            "Returned: 5",
            "Valid: 4",
            "Invalid: 1"
        ]:

            with self.subTest(expected=expected):

                self.assertIn(expected, summary)

    def test_count_compliant(self):

        summary = build_metrics_summary(
            make_record()
        )

        self.assertIn(
            "Count compliant: Yes",
            summary
        )

    def test_count_noncompliant(self):

        record = make_record()

        record["count_compliant"] = False

        summary = build_metrics_summary(record)

        self.assertIn(
            "Count compliant: No",
            summary
        )

    def test_unknown_compliance(self):

        record = make_record()

        record["count_compliant"] = None

        summary = build_metrics_summary(record)

        self.assertIn(
            "Count compliant: N/A",
            summary
        )

    def test_structural_metrics(self):

        summary = build_metrics_summary(
            make_record()
        )

        self.assertIn(
            "Structural validity: 80.0%",
            summary
        )

        self.assertIn(
            "Valid grasp yield: 80.0%",
            summary
        )

    def test_diversity_metrics(self):

        summary = build_metrics_summary(
            make_record()
        )

        for expected in [
            "Unique: 3",
            "Duplicates: 1",
            "Duplicate rate: 25.0%",
            "Unique grasp rate: 75.0%",
            "Unique grasp yield: 60.0%"
        ]:

            with self.subTest(expected=expected):

                self.assertIn(expected, summary)

    def test_efficiency_metrics(self):

        summary = build_metrics_summary(
            make_record()
        )

        self.assertIn(
            "Latency: 12.50 s",
            summary
        )

        self.assertIn(
            "Tokens: 2,500",
            summary
        )

    def test_missing_diversity(self):

        record = make_record()

        del record["diversity"]

        summary = build_metrics_summary(record)

        self.assertIn(
            "Unique: N/A",
            summary
        )

        self.assertIn(
            "Duplicate rate: N/A",
            summary
        )

    def test_null_diversity(self):

        record = make_record()

        record["diversity"] = None

        summary = build_metrics_summary(record)

        self.assertIn(
            "Unique: N/A",
            summary
        )

    def test_undefined_structural_validity(self):

        record = make_record()

        record["structural_validity"] = None

        summary = build_metrics_summary(record)

        self.assertIn(
            "Structural validity: N/A",
            summary
        )

    def test_zero_structural_validity(self):

        record = make_record()

        record["structural_validity"] = 0

        summary = build_metrics_summary(record)

        self.assertIn(
            "Structural validity: 0.0%",
            summary
        )

    def test_missing_efficiency_metrics(self):

        record = make_record()

        del record["latency_sec"]
        del record["total_tokens"]

        summary = build_metrics_summary(record)

        self.assertIn(
            "Latency: N/A",
            summary
        )

        self.assertIn(
            "Tokens: N/A",
            summary
        )

    def test_zero_efficiency_metrics(self):

        record = make_record()

        record["latency_sec"] = 0
        record["total_tokens"] = 0

        summary = build_metrics_summary(record)

        self.assertIn(
            "Latency: 0.00 s",
            summary
        )

        self.assertIn(
            "Tokens: 0",
            summary
        )

    def test_empty_record(self):

        summary = build_metrics_summary({})

        self.assertIn(
            "Requested: N/A",
            summary
        )

        self.assertIn(
            "Structural validity: N/A",
            summary
        )

    def test_invalid_record_type(self):

        for record in [None, [], "invalid", 123]:

            with self.subTest(record=record):

                with self.assertRaises(ValueError):

                    build_metrics_summary(record)

    def test_input_preservation(self):

        record = make_record()

        original = copy.deepcopy(record)

        build_metrics_summary(record)

        self.assertEqual(
            record,
            original
        )


if __name__ == "__main__":

    unittest.main()
    