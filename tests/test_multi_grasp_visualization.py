import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.prediction import (
    standardize_multi_grasp_prediction
)

from src.visualization import (
    draw_grasp_label,
    draw_multi_grasp_prediction,
    plot_multi_grasp_prediction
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


def make_record(candidates, requested=3):

    result = standardize_multi_grasp_prediction(
        raw_response=json.dumps({
            "grasps": candidates
        }),
        image_width=640,
        image_height=480,
        requested_grasp_count=requested
    )

    result["prompt_id"] = "SP04"

    return result


class TestMultiGraspVisualization(unittest.TestCase):

    def setUp(self):

        self.fig, self.ax = plt.subplots()

        self.image = np.full(
            (480, 640, 3),
            220,
            dtype=np.uint8
        )

    def tearDown(self):

        plt.close(self.fig)

    def test_draw_grasp_label(self):

        corners = make_candidate()["corners"]

        text = draw_grasp_label(
            self.ax,
            corners,
            grasp_id=1
        )

        self.assertEqual(
            text.get_text(),
            "G1"
        )

    def test_label_position(self):

        text = draw_grasp_label(
            self.ax,
            make_candidate()["corners"],
            grasp_id=1
        )

        self.assertEqual(
            text.get_position(),
            (110, 92)
        )

    def test_label_boundary(self):

        text = draw_grasp_label(
            self.ax,
            make_candidate(y=2)["corners"],
            grasp_id=1
        )

        self.assertEqual(
            text.get_position()[1],
            0
        )

    def test_multiple_valid_grasps(self):

        record = make_record([
            make_candidate(100),
            make_candidate(200),
            make_candidate(300)
        ])

        drawn_ids = draw_multi_grasp_prediction(
            self.ax,
            record
        )

        self.assertEqual(
            drawn_ids,
            [1, 2, 3]
        )

        self.assertEqual(
            len(self.ax.patches),
            3
        )

    def test_invalid_grasps_skipped(self):

        record = make_record([
            make_candidate(100),
            make_candidate(-10),
            make_candidate(300)
        ])

        drawn_ids = draw_multi_grasp_prediction(
            self.ax,
            record
        )

        self.assertEqual(
            drawn_ids,
            [1, 3]
        )

        self.assertEqual(
            len(self.ax.patches),
            2
        )

    def test_original_grasp_labels(self):

        record = make_record([
            make_candidate(100),
            make_candidate(-10),
            make_candidate(300)
        ])

        draw_multi_grasp_prediction(
            self.ax,
            record
        )

        labels = [
            text.get_text()
            for text in self.ax.texts
        ]

        self.assertEqual(
            labels,
            ["G1", "G3"]
        )

    def test_all_invalid(self):

        record = make_record([
            make_candidate(-10),
            make_candidate(-20),
            make_candidate(-30)
        ])

        drawn_ids = draw_multi_grasp_prediction(
            self.ax,
            record
        )

        self.assertEqual(drawn_ids, [])

        self.assertEqual(
            len(self.ax.patches),
            0
        )

    def test_empty_prediction(self):

        record = make_record([])

        drawn_ids = draw_multi_grasp_prediction(
            self.ax,
            record
        )

        self.assertEqual(drawn_ids, [])

    def test_hide_labels(self):

        record = make_record([
            make_candidate(100),
            make_candidate(200)
        ], requested=2)

        draw_multi_grasp_prediction(
            self.ax,
            record,
            show_labels=False
        )

        self.assertEqual(
            len(self.ax.texts),
            0
        )

        self.assertEqual(
            len(self.ax.patches),
            2
        )

    def test_original_corner_preservation(self):

        candidate = make_candidate()

        record = make_record(
            [candidate],
            requested=1
        )

        draw_multi_grasp_prediction(
            self.ax,
            record
        )

        expected = np.array([
            [point["x"], point["y"]]
            for point in candidate["corners"]
        ])

        actual = (
            self.ax.patches[0].get_xy()[:4]
        )

        self.assertTrue(
            np.allclose(actual, expected)
        )

    def test_grasp_parameter_fallback(self):

        record = make_record(
            [make_candidate()],
            requested=1
        )

        record["grasps"][0]["corners"] = None

        drawn_ids = draw_multi_grasp_prediction(
            self.ax,
            record
        )

        self.assertEqual(drawn_ids, [1])

        self.assertEqual(
            len(self.ax.patches),
            1
        )

    def test_duplicate_predictions_preserved(self):

        record = make_record([
            make_candidate(),
            make_candidate(),
            make_candidate()
        ])

        drawn_ids = draw_multi_grasp_prediction(
            self.ax,
            record
        )

        self.assertEqual(
            drawn_ids,
            [1, 2, 3]
        )

        self.assertEqual(
            len(self.ax.patches),
            3
        )

        labels = [
            text.get_text()
            for text in self.ax.texts
        ]

        self.assertEqual(
            labels,
            ["G1, G2, G3"]
        )

    def test_legend_not_repeated(self):

        record = make_record([
            make_candidate(100),
            make_candidate(200),
            make_candidate(300)
        ])

        draw_multi_grasp_prediction(
            self.ax,
            record
        )

        handles, labels = (
            self.ax.get_legend_handles_labels()
        )

        self.assertEqual(
            labels,
            ["Unique representative"]
        )

    def test_full_image_visualization(self):

        record = make_record([
            make_candidate(100),
            make_candidate(200),
            make_candidate(300)
        ])

        plot_multi_grasp_prediction(
            ax=self.ax,
            image=self.image,
            record=record
        )

        self.assertEqual(
            len(self.ax.images),
            1
        )

        self.assertEqual(
            len(self.ax.patches),
            3
        )

        self.assertIn(
            "SP04",
            self.ax.get_title()
        )

    def test_ground_truth_overlay(self):

        record = make_record([
            make_candidate(100),
            make_candidate(200),
            make_candidate(300)
        ])

        ground_truth = [
            make_candidate(150)["corners"],
            make_candidate(250)["corners"]
        ]

        plot_multi_grasp_prediction(
            ax=self.ax,
            image=self.image,
            record=record,
            ground_truth=ground_truth
        )

        self.assertEqual(
            len(self.ax.patches),
            5
        )

    def test_hide_ground_truth(self):

        record = make_record([
            make_candidate(100),
            make_candidate(200),
            make_candidate(300)
        ])

        plot_multi_grasp_prediction(
            ax=self.ax,
            image=self.image,
            record=record,
            ground_truth=[
                make_candidate(150)["corners"]
            ],
            show_ground_truth=False
        )

        self.assertEqual(
            len(self.ax.patches),
            3
        )

    def test_image_coordinate_limits(self):

        record = make_record([])

        plot_multi_grasp_prediction(
            ax=self.ax,
            image=self.image,
            record=record
        )

        self.assertEqual(
            self.ax.get_xlim(),
            (0, 640)
        )

        self.assertEqual(
            self.ax.get_ylim(),
            (480, 0)
        )

    def test_no_valid_grasp_message(self):

        record = make_record([])

        plot_multi_grasp_prediction(
            ax=self.ax,
            image=self.image,
            record=record
        )

        messages = [
            text.get_text()
            for text in self.ax.texts
        ]

        self.assertIn(
            "No valid grasp available",
            messages
        )

    def test_figure_export(self):

        record = make_record([
            make_candidate(100),
            make_candidate(200),
            make_candidate(300)
        ])

        plot_multi_grasp_prediction(
            ax=self.ax,
            image=self.image,
            record=record
        )

        with TemporaryDirectory() as temp_dir:

            output_path = (
                Path(temp_dir) / "multi_grasp.png"
            )

            self.fig.savefig(output_path)

            self.assertTrue(
                output_path.is_file()
            )

            self.assertGreater(
                output_path.stat().st_size,
                0
            )


if __name__ == "__main__":

    unittest.main()
    