import copy
import unittest
import json

import matplotlib
import numpy as np

from src.prediction import (standardize_multi_grasp_prediction)

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.visualization import (
    prediction_title,
    format_percentage,
    build_metrics_summary,
    build_invalid_grasp_summary,
    draw_metrics_summary,
    draw_invalid_grasp_summary,
    plot_multi_grasp_prediction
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
        "unique_grasp_yield": 0.6,
        "latency_sec": 12.5,
        "total_tokens": 2500,
        "diversity": {
            "unique_grasp_count": 3,
            "duplicate_grasp_count": 1,
            "duplicate_rate": 0.25,
            "unique_grasp_rate": 0.75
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

    def test_saved_match_pair(self):
        record = make_record()
        record["accuracy"] = {
            "image_success": True,
            "successful_grasp_count": 2,
            "grasp_precision": 0.5,
            "annotation_coverage": 0.25,
            "mean_best_iou": 0.71,
            "mean_angular_error_deg": 53.2,
            "grasps": [
                {"evaluation": None},
                {"evaluation": {"best_successful_match": None}},
                {"evaluation": {"best_successful_match": {
                    "iou": 0.42, "angular_error_deg": 12.0
                }}},
                {"evaluation": {"best_successful_match": {
                    "iou": 0.56, "angular_error_deg": 24.0
                }}}
            ]
        }
        summary = build_metrics_summary(record)
        for line in [
            "Successful grasps: 2",
            "Grasp precision: 50.0%",
            "Image success: Yes",
            "Mean best IoU: 0.710",
            "Mean angle error at best IoU: 53.2°",
            "Best successful IoU: 0.560",
            "Same match angle error: 24.0°",
            "Annotation coverage: 25.0%"
        ]:
            self.assertIn(line, summary.splitlines())

    def test_missing_evaluation_and_miss(self):
        record = dict(make_record(), status="success", accuracy=None)
        self.assertIn("4 structurally valid | Benchmark: N/A", prediction_title(record))
        self.assertIn("Image success: N/A", build_metrics_summary(record))
        record["accuracy"] = {"image_success": False, "grasp_precision": None}
        self.assertIn("Benchmark: no match", prediction_title(record))
        self.assertIn("Grasp precision: N/A", build_metrics_summary(record))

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

class TestMetricsPipelineIntegration(unittest.TestCase):

    @staticmethod
    def make_candidate(x, y):

        return {
            "corners": [
                {"x": x, "y": y},
                {"x": x + 20, "y": y},
                {"x": x + 20, "y": y + 30},
                {"x": x, "y": y + 30}
            ]
        }

    def test_standardized_prediction_summary(self):

        candidates = [
            self.make_candidate(200, 200),
            self.make_candidate(-10, 200),
            self.make_candidate(202, 202),
            self.make_candidate(350, 250),
            self.make_candidate(400, 300)
        ]

        record = standardize_multi_grasp_prediction(
            raw_response=json.dumps({
                "grasps": candidates
            }),
            image_width=640,
            image_height=480,
            requested_grasp_count=5
        )

        summary = build_metrics_summary(record)

        expected_lines = [
            "Requested: 5",
            "Returned: 5",
            "Valid: 4",
            "Invalid: 1",
            "Count compliant: Yes",
            "Structural validity: 80.0%",
            "Valid grasp yield: 80.0%",
            "Unique: 3",
            "Duplicates: 1",
            "Duplicate rate: 25.0%",
            "Unique grasp rate: 75.0%",
            "Unique grasp yield: 60.0%"
        ]

        for expected in expected_lines:

            with self.subTest(expected=expected):

                self.assertIn(
                    expected,
                    summary.splitlines()
                )

    def test_empty_prediction_summary(self):

        record = standardize_multi_grasp_prediction(
            raw_response=json.dumps({
                "grasps": []
            }),
            image_width=640,
            image_height=480,
            requested_grasp_count=5
        )

        summary = build_metrics_summary(record)

        expected_lines = [
            "Requested: 5",
            "Returned: 0",
            "Valid: 0",
            "Invalid: 0",
            "Count compliant: No",
            "Structural validity: N/A",
            "Valid grasp yield: 0.0%",
            "Unique: 0",
            "Duplicates: 0",
            "Duplicate rate: N/A",
            "Unique grasp rate: N/A",
            "Unique grasp yield: 0.0%"
        ]

        for expected in expected_lines:

            with self.subTest(expected=expected):

                self.assertIn(
                    expected,
                    summary.splitlines()
                )

class TestInvalidGraspSummary(unittest.TestCase):

    @staticmethod
    def make_candidate(
        grasp_id,
        valid=False,
        error="Invalid geometry"
    ):

        return {
            "grasp_id": grasp_id,
            "valid": valid,
            "error": error
        }

    def test_single_invalid_grasp(self):

        record = {
            "grasps": [
                self.make_candidate(
                    2,
                    error="Corner 1: x out of bounds"
                )
            ]
        }

        summary = build_invalid_grasp_summary(record)

        self.assertEqual(
            summary,
            "Invalid predictions (1)\n"
            "G2: Corner 1: x out of bounds"
        )

    def test_multiple_invalid_grasps(self):

        record = {
            "grasps": [
                self.make_candidate(2),
                self.make_candidate(4)
            ]
        }

        summary = build_invalid_grasp_summary(record)

        self.assertEqual(
            summary.splitlines(),
            [
                "Invalid predictions (2)",
                "G2: Invalid geometry",
                "G4: Invalid geometry"
            ]
        )

    def test_valid_grasps_excluded(self):

        record = {
            "grasps": [
                self.make_candidate(1, valid=True),
                self.make_candidate(2),
                self.make_candidate(3, valid=True)
            ]
        }

        summary = build_invalid_grasp_summary(record)

        self.assertIn(
            "G2: Invalid geometry",
            summary
        )

        self.assertNotIn("G1:", summary)
        self.assertNotIn("G3:", summary)

    def test_original_ids_preserved(self):

        record = {
            "grasps": [
                self.make_candidate(3),
                self.make_candidate(7)
            ]
        }

        summary = build_invalid_grasp_summary(record)

        self.assertIn("G3:", summary)
        self.assertIn("G7:", summary)

        self.assertNotIn("G1:", summary)
        self.assertNotIn("G2:", summary)

    def test_all_valid(self):

        record = {
            "grasps": [
                self.make_candidate(1, valid=True),
                self.make_candidate(2, valid=True)
            ]
        }

        self.assertIsNone(
            build_invalid_grasp_summary(record)
        )

    def test_empty_prediction(self):

        self.assertIsNone(
            build_invalid_grasp_summary({
                "grasps": []
            })
        )

    def test_legacy_record(self):

        record = {
            "valid": False,
            "error": "Invalid prediction"
        }

        self.assertIsNone(
            build_invalid_grasp_summary(record)
        )

    def test_missing_error_message(self):

        record = {
            "grasps": [
                {
                    "grasp_id": 2,
                    "valid": False
                }
            ]
        }

        summary = build_invalid_grasp_summary(record)

        self.assertIn(
            "G2: Unknown validation error",
            summary
        )

    def test_null_error_message(self):

        record = {
            "grasps": [
                self.make_candidate(2, error=None)
            ]
        }

        summary = build_invalid_grasp_summary(record)

        self.assertIn(
            "G2: Unknown validation error",
            summary
        )

    def test_missing_grasp_id(self):

        record = {
            "grasps": [
                {
                    "valid": False,
                    "error": "Invalid geometry"
                }
            ]
        }

        summary = build_invalid_grasp_summary(record)

        self.assertIn(
            "G?: Invalid geometry",
            summary
        )

    def test_unknown_validity_excluded(self):

        record = {
            "grasps": [
                self.make_candidate(1, valid=None),
                self.make_candidate(2)
            ]
        }

        summary = build_invalid_grasp_summary(record)

        self.assertNotIn("G1:", summary)
        self.assertIn("G2:", summary)

    def test_error_truncation(self):

        record = {
            "grasps": [
                self.make_candidate(i)
                for i in range(1, 9)
            ]
        }

        summary = build_invalid_grasp_summary(
            record,
            max_errors=3
        )

        self.assertEqual(
            summary.splitlines(),
            [
                "Invalid predictions (8)",
                "G1: Invalid geometry",
                "G2: Invalid geometry",
                "G3: Invalid geometry",
                "... and 5 more"
            ]
        )

    def test_exact_error_limit(self):

        record = {
            "grasps": [
                self.make_candidate(i)
                for i in range(1, 4)
            ]
        }

        summary = build_invalid_grasp_summary(
            record,
            max_errors=3
        )

        self.assertNotIn("more", summary)

    def test_default_error_limit(self):

        record = {
            "grasps": [
                self.make_candidate(i)
                for i in range(1, 8)
            ]
        }

        summary = build_invalid_grasp_summary(record)

        self.assertIn("G5:", summary)
        self.assertNotIn("G6:", summary)
        self.assertIn("... and 2 more", summary)

    def test_invalid_error_limit(self):

        for limit in [0, -1, True, 2.5, None, "3"]:

            with self.subTest(limit=limit):

                with self.assertRaises(ValueError):

                    build_invalid_grasp_summary(
                        {},
                        max_errors=limit
                    )

    def test_invalid_record_type(self):

        for record in [None, [], "invalid", 123]:

            with self.subTest(record=record):

                with self.assertRaises(ValueError):

                    build_invalid_grasp_summary(record)

    def test_invalid_grasps_structure(self):

        for grasps in [None, {}, "invalid", 123]:

            with self.subTest(grasps=grasps):

                with self.assertRaises(ValueError):

                    build_invalid_grasp_summary({
                        "grasps": grasps
                    })

    def test_input_preservation(self):

        record = {
            "grasps": [
                self.make_candidate(1),
                self.make_candidate(2)
            ]
        }

        original = copy.deepcopy(record)

        build_invalid_grasp_summary(record)

        self.assertEqual(record, original)

    def test_pipeline_integration(self):

        record = standardize_multi_grasp_prediction(
            raw_response=json.dumps({
                "grasps": [
                    {
                        "corners": [
                            {"x": -10, "y": 200},
                            {"x": 10, "y": 200},
                            {"x": 10, "y": 230},
                            {"x": -10, "y": 230}
                        ]
                    }
                ]
            }),
            image_width=640,
            image_height=480,
            requested_grasp_count=1
        )

        summary = build_invalid_grasp_summary(record)

        self.assertEqual(
            summary.splitlines(),
            [
                "Invalid predictions (1)",
                "G1: Corner 1: x out of bounds"
            ]
        )

class TestSummaryRendering(unittest.TestCase):

    def setUp(self):

        self.fig, self.ax = plt.subplots()

        self.addCleanup(
            plt.close,
            self.fig
        )

    def test_metrics_rendering(self):

        artist = draw_metrics_summary(
            self.ax,
            make_record()
        )

        self.assertIn(
            "Structural validity: 80.0%",
            artist.get_text()
        )

        self.assertIn(
            artist,
            self.ax.texts
        )

    def test_metrics_position(self):

        artist = draw_metrics_summary(
            self.ax,
            make_record()
        )

        self.assertEqual(
            artist.get_position(),
            (0.02, 0.98)
        )

    def test_metrics_coordinate_system(self):

        artist = draw_metrics_summary(
            self.ax,
            make_record()
        )

        self.assertIs(
            artist.get_transform(),
            self.ax.transAxes
        )

    def test_metrics_alignment(self):

        artist = draw_metrics_summary(
            self.ax,
            make_record()
        )

        self.assertEqual(
            artist.get_horizontalalignment(),
            "left"
        )

        self.assertEqual(
            artist.get_verticalalignment(),
            "top"
        )

    def test_metrics_rendering_order(self):

        artist = draw_metrics_summary(
            self.ax,
            make_record()
        )

        self.assertEqual(
            artist.get_zorder(),
            10
        )

    def test_metrics_background(self):

        artist = draw_metrics_summary(
            self.ax,
            make_record()
        )

        self.assertIsNotNone(
            artist.get_bbox_patch()
        )

    def test_invalid_summary_rendering(self):

        record = {
            "grasps": [
                {
                    "grasp_id": 2,
                    "valid": False,
                    "error": "Invalid geometry"
                }
            ]
        }

        artist = draw_invalid_grasp_summary(
            self.ax,
            record
        )

        self.assertIn(
            "G2: Invalid geometry",
            artist.get_text()
        )

        self.assertIn(
            artist,
            self.ax.texts
        )

    def test_invalid_summary_position(self):

        record = {
            "grasps": [
                {
                    "grasp_id": 1,
                    "valid": False
                }
            ]
        }

        artist = draw_invalid_grasp_summary(
            self.ax,
            record
        )

        self.assertEqual(
            artist.get_position(),
            (0.02, 0.02)
        )

        self.assertEqual(
            artist.get_verticalalignment(),
            "bottom"
        )

        self.assertIs(
            artist.get_transform(),
            self.ax.transAxes
        )

    def test_no_invalid_summary(self):

        record = {
            "grasps": [
                {
                    "grasp_id": 1,
                    "valid": True
                }
            ]
        }

        artist = draw_invalid_grasp_summary(
            self.ax,
            record
        )

        self.assertIsNone(artist)

        self.assertEqual(
            len(self.ax.texts),
            0
        )

    def test_empty_prediction(self):

        artist = draw_invalid_grasp_summary(
            self.ax,
            {"grasps": []}
        )

        self.assertIsNone(artist)

    def test_error_limit_forwarding(self):

        record = {
            "grasps": [
                {
                    "grasp_id": i,
                    "valid": False,
                    "error": "Invalid geometry"
                }
                for i in range(1, 6)
            ]
        }

        artist = draw_invalid_grasp_summary(
            self.ax,
            record,
            max_errors=2
        )

        self.assertIn(
            "... and 3 more",
            artist.get_text()
        )

        self.assertNotIn(
            "G3:",
            artist.get_text()
        )

    def test_both_summaries(self):

        record = make_record()

        record["grasps"] = [
            {
                "grasp_id": 2,
                "valid": False,
                "error": "Invalid geometry"
            }
        ]

        metrics = draw_metrics_summary(
            self.ax,
            record
        )

        errors = draw_invalid_grasp_summary(
            self.ax,
            record
        )

        self.assertEqual(
            len(self.ax.texts),
            2
        )

        self.assertIsNot(
            metrics,
            errors
        )

    def test_input_preservation(self):

        record = make_record()

        record["grasps"] = [
            {
                "grasp_id": 2,
                "valid": False,
                "error": "Invalid geometry"
            }
        ]

        original = copy.deepcopy(record)

        draw_metrics_summary(
            self.ax,
            record
        )

        draw_invalid_grasp_summary(
            self.ax,
            record
        )

        self.assertEqual(
            record,
            original
        )

class TestMetricsVisualizationIntegration(unittest.TestCase):

    def setUp(self):

        self.fig, self.ax = plt.subplots(
            figsize=(12, 9)
        )

        self.addCleanup(
            plt.close,
            self.fig
        )

        self.image = np.zeros(
            (480, 640, 3),
            dtype=np.uint8
        )

    @staticmethod
    def make_candidate(x, y):

        return {
            "corners": [
                {"x": x, "y": y},
                {"x": x + 20, "y": y},
                {"x": x + 20, "y": y + 30},
                {"x": x, "y": y + 30}
            ]
        }

    def make_prediction(self, candidates):

        return standardize_multi_grasp_prediction(
            raw_response=json.dumps({
                "grasps": candidates
            }),
            image_width=640,
            image_height=480,
            requested_grasp_count=3
        )

    def make_partial_prediction(self):

        return self.make_prediction([
            self.make_candidate(200, 200),
            self.make_candidate(-10, 200),
            self.make_candidate(350, 250)
        ])

    def get_texts(self):

        return [
            artist.get_text()
            for artist in self.ax.texts
        ]

    def test_metrics_enabled(self):

        record = self.make_partial_prediction()

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_metrics=True
        )

        self.assertTrue(
            any(
                "Experimental summary" in text
                for text in self.get_texts()
            )
        )

    def test_metrics_disabled(self):

        record = self.make_partial_prediction()

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_metrics=False
        )

        self.assertFalse(
            any(
                "Experimental summary" in text
                for text in self.get_texts()
            )
        )

    def test_invalid_summary_enabled(self):

        record = self.make_partial_prediction()

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_invalid=True
        )

        self.assertTrue(
            any(
                "G2: Corner 1: x out of bounds" in text
                for text in self.get_texts()
            )
        )

    def test_invalid_summary_disabled(self):

        record = self.make_partial_prediction()

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_invalid=False
        )

        self.assertFalse(
            any(
                "Invalid predictions" in text
                for text in self.get_texts()
            )
        )

    def test_both_summaries_enabled(self):

        record = self.make_partial_prediction()

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_metrics=True,
            show_invalid=True
        )

        texts = self.get_texts()

        self.assertTrue(
            any(
                "Experimental summary" in text
                for text in texts
            )
        )

        self.assertTrue(
            any(
                "Invalid predictions (1)" in text
                for text in texts
            )
        )

    def test_default_backward_compatibility(self):

        record = self.make_partial_prediction()

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record
        )

        texts = self.get_texts()

        self.assertFalse(
            any(
                "Experimental summary" in text
                or "Invalid predictions" in text
                for text in texts
            )
        )

        self.assertEqual(
            len(self.ax.patches),
            2
        )

    def test_all_invalid_with_error_summary(self):

        record = self.make_prediction([
            self.make_candidate(-10, 200),
            self.make_candidate(-20, 200),
            self.make_candidate(-30, 200)
        ])

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_invalid=True
        )

        texts = self.get_texts()

        self.assertTrue(
            any(
                "Invalid predictions (3)" in text
                for text in texts
            )
        )

        self.assertNotIn(
            "No valid grasp available",
            texts
        )

        self.assertEqual(
            len(self.ax.patches),
            0
        )

    def test_all_invalid_without_error_summary(self):

        record = self.make_prediction([
            self.make_candidate(-10, 200),
            self.make_candidate(-20, 200),
            self.make_candidate(-30, 200)
        ])

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_invalid=False
        )

        self.assertIn(
            "No valid grasp available",
            self.get_texts()
        )

    def test_empty_prediction_fallback(self):

        record = self.make_prediction([])

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_metrics=True,
            show_invalid=True
        )

        texts = self.get_texts()

        self.assertIn(
            "No valid grasp available",
            texts
        )

        self.assertFalse(
            any(
                "Invalid predictions" in text
                for text in texts
            )
        )

    def test_all_valid_no_error_summary(self):

        record = self.make_prediction([
            self.make_candidate(100, 100),
            self.make_candidate(200, 200),
            self.make_candidate(300, 300)
        ])

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_invalid=True
        )

        self.assertFalse(
            any(
                "Invalid predictions" in text
                for text in self.get_texts()
            )
        )

        self.assertEqual(
            len(self.ax.patches),
            3
        )

    def test_error_limit_forwarding(self):

        record = self.make_prediction([
            self.make_candidate(-10, 200),
            self.make_candidate(-20, 200),
            self.make_candidate(-30, 200)
        ])

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_invalid=True,
            max_errors=1
        )

        summary = next(
            text
            for text in self.get_texts()
            if "Invalid predictions" in text
        )

        self.assertIn(
            "... and 2 more",
            summary
        )

        self.assertNotIn(
            "G2:",
            summary
        )

    def test_geometry_preservation(self):

        record = self.make_partial_prediction()

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_metrics=True,
            show_invalid=True
        )

        self.assertEqual(
            len(self.ax.patches),
            2
        )

    def test_input_preservation(self):

        record = self.make_partial_prediction()

        original = copy.deepcopy(record)

        plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_metrics=True,
            show_invalid=True
        )

        self.assertEqual(
            record,
            original
        )

    def test_returned_axes(self):

        record = self.make_partial_prediction()

        result = plot_multi_grasp_prediction(
            self.ax,
            self.image,
            record,
            show_metrics=True,
            show_invalid=True
        )

        self.assertIs(
            result,
            self.ax
        )
        
if __name__ == "__main__":

    unittest.main()
