import json
import unittest

from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.prediction import (
    standardize_multi_grasp_prediction
)

from src.visualization import (
    detect_prediction_format,
    plot_experiment_prediction
)


def make_candidate(x=100, y=100):

    return {
        "corners": [
            {"x": x, "y": y},
            {"x": x + 20, "y": y},
            {"x": x + 20, "y": y + 30},
            {"x": x, "y": y + 30}
        ]
    }


def make_single_record():

    return {
        "prompt_id": "SP01",
        "status": "success",
        "valid": True,
        "corners": make_candidate()["corners"]
    }


def make_multi_record(candidates, requested=3):

    record = standardize_multi_grasp_prediction(
        raw_response=json.dumps({
            "grasps": candidates
        }),
        image_width=640,
        image_height=480,
        requested_grasp_count=requested
    )

    record["prompt_id"] = "SP04"

    return record


class TestPredictionDispatch(unittest.TestCase):

    def setUp(self):

        self.fig, self.ax = plt.subplots()

        self.image = np.full(
            (480, 640, 3),
            220,
            dtype=np.uint8
        )

    def tearDown(self):

        plt.close(self.fig)

    def test_single_grasp_detection(self):

        self.assertEqual(
            detect_prediction_format(
                make_single_record()
            ),
            "single_grasp"
        )

    def test_multi_grasp_detection(self):

        record = make_multi_record([
            make_candidate(100),
            make_candidate(200),
            make_candidate(300)
        ])

        self.assertEqual(
            detect_prediction_format(record),
            "multi_grasp"
        )

    def test_empty_multi_grasp_detection(self):

        self.assertEqual(
            detect_prediction_format({
                "grasps": []
            }),
            "multi_grasp"
        )

    def test_single_candidate_multi_format(self):

        record = make_multi_record([
            make_candidate()
        ], requested=1)

        self.assertEqual(
            detect_prediction_format(record),
            "multi_grasp"
        )

    def test_invalid_record_type(self):

        for record in [None, [], "invalid", 123]:

            with self.subTest(record=record):

                with self.assertRaises(ValueError):

                    detect_prediction_format(record)

    def test_invalid_grasps_structure(self):

        for value in [None, {}, "invalid", 123]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    detect_prediction_format({
                        "grasps": value
                    })

    def test_legacy_failed_prediction(self):

        record = {
            "status": "inference_error",
            "valid": None,
            "error": "Synthetic inference failure"
        }

        self.assertEqual(
            detect_prediction_format(record),
            "single_grasp"
        )

    def test_single_grasp_rendering(self):

        result = plot_experiment_prediction(
            ax=self.ax,
            image=self.image,
            record=make_single_record()
        )

        self.assertIs(result, self.ax)

        self.assertEqual(
            len(self.ax.patches),
            1
        )

    def test_multi_grasp_rendering(self):

        record = make_multi_record([
            make_candidate(100),
            make_candidate(200),
            make_candidate(300)
        ])

        result = plot_experiment_prediction(
            ax=self.ax,
            image=self.image,
            record=record
        )

        self.assertIs(result, self.ax)

        self.assertEqual(
            len(self.ax.patches),
            3
        )

    def test_partially_valid_rendering(self):

        record = make_multi_record([
            make_candidate(100),
            make_candidate(-10),
            make_candidate(300)
        ])

        plot_experiment_prediction(
            ax=self.ax,
            image=self.image,
            record=record
        )

        self.assertEqual(
            len(self.ax.patches),
            2
        )

    def test_empty_multi_grasp_rendering(self):

        record = make_multi_record([])

        plot_experiment_prediction(
            ax=self.ax,
            image=self.image,
            record=record
        )

        self.assertEqual(
            len(self.ax.patches),
            0
        )

        messages = [
            text.get_text()
            for text in self.ax.texts
        ]

        self.assertIn(
            "No valid grasp available",
            messages
        )

    def test_ground_truth_forwarding(self):

        ground_truth = [
            make_candidate(200)["corners"]
        ]

        plot_experiment_prediction(
            ax=self.ax,
            image=self.image,
            record=make_single_record(),
            ground_truth=ground_truth
        )

        self.assertEqual(
            len(self.ax.patches),
            2
        )

    def test_hide_ground_truth(self):

        plot_experiment_prediction(
            ax=self.ax,
            image=self.image,
            record=make_single_record(),
            ground_truth=[
                make_candidate(200)["corners"]
            ],
            show_ground_truth=False
        )

        self.assertEqual(
            len(self.ax.patches),
            1
        )

    def test_disable_diversity(self):

        record = make_multi_record([
            make_candidate(100),
            make_candidate(102)
        ], requested=2)

        plot_experiment_prediction(
            ax=self.ax,
            image=self.image,
            record=record,
            show_diversity=False
        )

        _, labels = (
            self.ax.get_legend_handles_labels()
        )

        self.assertEqual(
            labels,
            ["VLM prediction"]
        )

    def test_hide_labels(self):

        record = make_multi_record([
            make_candidate(100),
            make_candidate(200)
        ], requested=2)

        plot_experiment_prediction(
            ax=self.ax,
            image=self.image,
            record=record,
            show_labels=False
        )

        labels = [
            text.get_text()
            for text in self.ax.texts
        ]

        self.assertNotIn("G1", labels)
        self.assertNotIn("G2", labels)

    @patch("src.visualization.plot_multi_grasp_prediction")
    @patch("src.visualization.plot_prediction")
    def test_single_renderer_selection(
        self,
        mock_single,
        mock_multi
    ):

        plot_experiment_prediction(
            ax=self.ax,
            image=self.image,
            record=make_single_record()
        )

        mock_single.assert_called_once()
        mock_multi.assert_not_called()

    @patch("src.visualization.plot_multi_grasp_prediction")
    @patch("src.visualization.plot_prediction")
    def test_multi_renderer_selection(
        self,
        mock_single,
        mock_multi
    ):

        record = make_multi_record([
            make_candidate()
        ], requested=1)

        plot_experiment_prediction(
            ax=self.ax,
            image=self.image,
            record=record
        )

        mock_multi.assert_called_once()
        mock_single.assert_not_called()

class TestSummaryConfigurationDispatch(unittest.TestCase):

    def setUp(self):

        self.fig, self.ax = plt.subplots()

        self.addCleanup(
            plt.close,
            self.fig
        )

        self.image = np.zeros(
            (480, 640, 3),
            dtype=np.uint8
        )

        self.multi_record = {
            "grasps": [],
            "status": "empty_prediction"
        }

        self.single_record = {
            "valid": False,
            "status": "invalid_prediction"
        }

    @patch("src.visualization.plot_multi_grasp_prediction")
    def test_metrics_forwarding(self, mock_plot):

        plot_experiment_prediction(
            self.ax,
            self.image,
            self.multi_record,
            show_metrics=True
        )

        self.assertTrue(
            mock_plot.call_args.kwargs["show_metrics"]
        )

    @patch("src.visualization.plot_multi_grasp_prediction")
    def test_invalid_forwarding(self, mock_plot):

        plot_experiment_prediction(
            self.ax,
            self.image,
            self.multi_record,
            show_invalid=True
        )

        self.assertTrue(
            mock_plot.call_args.kwargs["show_invalid"]
        )

    @patch("src.visualization.plot_multi_grasp_prediction")
    def test_error_limit_forwarding(self, mock_plot):

        plot_experiment_prediction(
            self.ax,
            self.image,
            self.multi_record,
            max_errors=2
        )

        self.assertEqual(
            mock_plot.call_args.kwargs["max_errors"],
            2
        )

    @patch("src.visualization.plot_multi_grasp_prediction")
    def test_default_summary_configuration(self, mock_plot):

        plot_experiment_prediction(
            self.ax,
            self.image,
            self.multi_record
        )

        kwargs = mock_plot.call_args.kwargs

        self.assertFalse(kwargs["show_metrics"])
        self.assertFalse(kwargs["show_invalid"])
        self.assertEqual(kwargs["max_errors"], 5)

    @patch("src.visualization.plot_multi_grasp_prediction")
    def test_combined_configuration(self, mock_plot):

        plot_experiment_prediction(
            self.ax,
            self.image,
            self.multi_record,
            show_ground_truth=False,
            show_labels=False,
            show_diversity=False,
            show_metrics=True,
            show_invalid=True,
            max_errors=3
        )

        kwargs = mock_plot.call_args.kwargs

        self.assertFalse(kwargs["show_ground_truth"])
        self.assertFalse(kwargs["show_labels"])
        self.assertFalse(kwargs["show_diversity"])
        self.assertTrue(kwargs["show_metrics"])
        self.assertTrue(kwargs["show_invalid"])
        self.assertEqual(kwargs["max_errors"], 3)

    @patch("src.visualization.plot_prediction")
    def test_single_grasp_compatibility(self, mock_plot):

        plot_experiment_prediction(
            self.ax,
            self.image,
            self.single_record,
            show_metrics=True,
            show_invalid=True,
            max_errors=2
        )

        kwargs = mock_plot.call_args.kwargs

        self.assertNotIn("show_metrics", kwargs)
        self.assertNotIn("show_invalid", kwargs)
        self.assertNotIn("max_errors", kwargs)

        mock_plot.assert_called_once()

    @patch("src.visualization.plot_multi_grasp_prediction")
    def test_return_value_forwarding(self, mock_plot):

        mock_plot.return_value = self.ax

        result = plot_experiment_prediction(
            self.ax,
            self.image,
            self.multi_record
        )

        self.assertIs(
            result,
            self.ax
        )

    def test_real_metrics_rendering(self):

        plot_experiment_prediction(
            self.ax,
            self.image,
            self.multi_record,
            show_metrics=True
        )

        texts = [
            artist.get_text()
            for artist in self.ax.texts
        ]

        self.assertTrue(
            any(
                "Experimental summary" in text
                for text in texts
            )
        )

    def test_real_invalid_rendering(self):

        record = {
            "grasps": [
                {
                    "grasp_id": 2,
                    "valid": False,
                    "error": "Invalid geometry"
                }
            ],
            "status": "invalid_prediction"
        }

        plot_experiment_prediction(
            self.ax,
            self.image,
            record,
            show_invalid=True
        )

        texts = [
            artist.get_text()
            for artist in self.ax.texts
        ]

        self.assertTrue(
            any(
                "G2: Invalid geometry" in text
                for text in texts
            )
        )
        
if __name__ == "__main__":

    unittest.main()
