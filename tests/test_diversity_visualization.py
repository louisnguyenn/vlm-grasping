import json
import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.colors import to_rgba

from src.prediction import (
    standardize_multi_grasp_prediction
)

from src.visualization import (
    PREDICTION_COLOR,
    DUPLICATE_COLOR,
    build_grasp_style_lookup,
    draw_grasp_label,
    draw_multi_grasp_prediction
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


def make_record(candidates):

    return standardize_multi_grasp_prediction(
        raw_response=json.dumps({
            "grasps": candidates
        }),
        image_width=640,
        image_height=480,
        requested_grasp_count=len(candidates)
    )


class TestDiversityVisualization(unittest.TestCase):

    def setUp(self):

        self.fig, self.ax = plt.subplots()

    def tearDown(self):

        plt.close(self.fig)

    def test_representative_classification(self):

        record = make_record([
            make_candidate(100),
            make_candidate(200)
        ])

        styles = build_grasp_style_lookup(record)

        self.assertEqual(
            styles[1]["classification"],
            "representative"
        )

        self.assertEqual(
            styles[1]["color"],
            PREDICTION_COLOR
        )

    def test_near_duplicate_classification(self):

        record = make_record([
            make_candidate(100),
            make_candidate(102)
        ])

        styles = build_grasp_style_lookup(record)

        self.assertEqual(
            styles[2]["classification"],
            "near_duplicate"
        )

        self.assertEqual(
            styles[2]["linestyle"],
            "--"
        )

    def test_exact_duplicate_classification(self):

        record = make_record([
            make_candidate(),
            make_candidate()
        ])

        styles = build_grasp_style_lookup(record)

        self.assertEqual(
            styles[2]["classification"],
            "exact_duplicate"
        )

        self.assertEqual(
            styles[2]["linestyle"],
            ":"
        )

    def test_original_ids_preserved(self):

        record = make_record([
            make_candidate(100),
            make_candidate(-10),
            make_candidate(102)
        ])

        styles = build_grasp_style_lookup(record)

        self.assertEqual(
            set(styles),
            {1, 3}
        )

        self.assertEqual(
            styles[3]["representative_id"],
            1
        )

    def test_missing_diversity(self):

        self.assertEqual(
            build_grasp_style_lookup({}),
            {}
        )

    def test_custom_label(self):

        text = draw_grasp_label(
            self.ax,
            make_candidate()["corners"],
            grasp_id=1,
            label_text="G1, G3"
        )

        self.assertEqual(
            text.get_text(),
            "G1, G3"
        )

    def test_representative_color(self):

        record = make_record([
            make_candidate(100),
            make_candidate(200)
        ])

        draw_multi_grasp_prediction(
            self.ax,
            record
        )

        self.assertEqual(
            self.ax.patches[0].get_edgecolor(),
            to_rgba(PREDICTION_COLOR)
        )

    def test_duplicate_color(self):

        record = make_record([
            make_candidate(100),
            make_candidate(102)
        ])

        draw_multi_grasp_prediction(
            self.ax,
            record
        )

        self.assertEqual(
            self.ax.patches[1].get_edgecolor(),
            to_rgba(DUPLICATE_COLOR)
        )

    def test_duplicate_line_styles(self):

        record = make_record([
            make_candidate(100),
            make_candidate(100),
            make_candidate(102)
        ])

        draw_multi_grasp_prediction(
            self.ax,
            record
        )

        styles = [
            patch.get_linestyle()
            for patch in self.ax.patches
        ]

        self.assertEqual(
            styles,
            ["-", ":", "--"]
        )

    def test_combined_group_label(self):

        record = make_record([
            make_candidate(100),
            make_candidate(-10),
            make_candidate(102),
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
            ["G1, G3", "G4"]
        )

    def test_all_rectangles_preserved(self):

        record = make_record([
            make_candidate(100),
            make_candidate(100),
            make_candidate(102)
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

    def test_legend_categories(self):

        record = make_record([
            make_candidate(100),
            make_candidate(100),
            make_candidate(102),
            make_candidate(300)
        ])

        draw_multi_grasp_prediction(
            self.ax,
            record
        )

        _, labels = (
            self.ax.get_legend_handles_labels()
        )

        self.assertEqual(
            labels,
            [
                "Unique representative",
                "Exact duplicate",
                "Near duplicate"
            ]
        )

    def test_disable_diversity(self):

        record = make_record([
            make_candidate(100),
            make_candidate(102)
        ])

        draw_multi_grasp_prediction(
            self.ax,
            record,
            show_diversity=False
        )

        for patch in self.ax.patches:

            self.assertEqual(
                patch.get_edgecolor(),
                to_rgba(PREDICTION_COLOR)
            )

        labels = [
            text.get_text()
            for text in self.ax.texts
        ]

        self.assertEqual(
            labels,
            ["G1", "G2"]
        )

    def test_unclassified_fallback(self):

        record = make_record([
            make_candidate()
        ])

        del record["diversity"]

        draw_multi_grasp_prediction(
            self.ax,
            record
        )

        _, labels = (
            self.ax.get_legend_handles_labels()
        )

        self.assertEqual(
            labels,
            ["VLM prediction"]
        )

    def test_hide_labels(self):

        record = make_record([
            make_candidate(100),
            make_candidate(102)
        ])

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


if __name__ == "__main__":

    unittest.main()
    