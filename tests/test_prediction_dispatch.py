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


if __name__ == "__main__":

    unittest.main()
