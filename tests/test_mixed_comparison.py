import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from experiments.visualize_run import (
    create_comparison
)

from src.prediction import (
    standardize_multi_grasp_prediction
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
        "image_id": "test-image",
        "prompt_id": "SP01",
        "trial": 1,
        "model": "test-model",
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

    record.update({
        "image_id": "test-image",
        "prompt_id": "SP04",
        "trial": 1,
        "model": "test-model"
    })

    return record


class TestMixedComparison(unittest.TestCase):

    def setUp(self):

        self.temp_dir = TemporaryDirectory()

        self.addCleanup(
            self.temp_dir.cleanup
        )

        self.output_path = (
            Path(self.temp_dir.name)
            / "comparison.png"
        )

        self.image = np.full(
            (480, 640, 3),
            220,
            dtype=np.uint8
        )

        self.single = make_single_record()

        self.multi = make_multi_record([
            make_candidate(100),
            make_candidate(200),
            make_candidate(300)
        ])

    def create(self, records, **kwargs):

        return create_comparison(
            image=self.image,
            records=records,
            ground_truth=None,
            output_path=self.output_path,
            **kwargs
        )

    def test_single_grasp_export(self):

        result = self.create([
            self.single
        ])

        self.assertEqual(
            result,
            self.output_path
        )

        self.assertTrue(
            result.is_file()
        )

    def test_multi_grasp_export(self):

        result = self.create([
            self.multi
        ])

        self.assertTrue(
            result.is_file()
        )

        self.assertGreater(
            result.stat().st_size,
            0
        )

    def test_mixed_format_export(self):

        result = self.create([
            self.single,
            self.multi
        ])

        self.assertTrue(
            result.is_file()
        )

    def test_mixed_subplot_contents(self):

        with patch(
            "matplotlib.figure.Figure.savefig",
            autospec=True
        ) as mock_save:

            self.create([
                self.single,
                self.multi
            ])

            figure = mock_save.call_args.args[0]

            self.assertEqual(
                len(figure.axes),
                2
            )

            self.assertEqual(
                len(figure.axes[0].patches),
                1
            )

            self.assertEqual(
                len(figure.axes[1].patches),
                3
            )

    def test_partially_valid_comparison(self):

        record = make_multi_record([
            make_candidate(100),
            make_candidate(-10),
            make_candidate(300)
        ])

        with patch(
            "matplotlib.figure.Figure.savefig",
            autospec=True
        ) as mock_save:

            self.create([
                self.single,
                record
            ])

            figure = mock_save.call_args.args[0]

            self.assertEqual(
                len(figure.axes[1].patches),
                2
            )

    def test_empty_multi_grasp_comparison(self):

        record = make_multi_record([])

        with patch(
            "matplotlib.figure.Figure.savefig",
            autospec=True
        ) as mock_save:

            self.create([
                self.single,
                record
            ])

            figure = mock_save.call_args.args[0]

            self.assertEqual(
                len(figure.axes[1].patches),
                0
            )

            messages = [
                text.get_text()
                for text in figure.axes[1].texts
            ]

            self.assertIn(
                "No valid grasp available",
                messages
            )

    def test_hide_labels(self):

        with patch(
            "matplotlib.figure.Figure.savefig",
            autospec=True
        ) as mock_save:

            self.create(
                [self.multi],
                show_labels=False
            )

            figure = mock_save.call_args.args[0]

            labels = [
                text.get_text()
                for text in figure.axes[0].texts
            ]

            self.assertNotIn("G1", labels)
            self.assertNotIn("G2", labels)
            self.assertNotIn("G3", labels)

    def test_hide_diversity(self):

        with patch(
            "matplotlib.figure.Figure.savefig",
            autospec=True
        ) as mock_save:

            self.create(
                [self.multi],
                show_diversity=False
            )

            figure = mock_save.call_args.args[0]

            _, labels = (
                figure.axes[0]
                .get_legend_handles_labels()
            )

            self.assertEqual(
                labels,
                ["VLM prediction"]
            )

    def test_incomplete_subplot_grid(self):

        with patch(
            "matplotlib.figure.Figure.savefig",
            autospec=True
        ) as mock_save:

            self.create(
                [
                    self.single,
                    self.multi,
                    self.single
                ],
                columns=2
            )

            figure = mock_save.call_args.args[0]

            self.assertEqual(
                len(figure.axes),
                4
            )

            self.assertFalse(
                figure.axes[3].get_visible()
            )

    def test_empty_records_rejected(self):

        with self.assertRaises(ValueError):

            self.create([])

    def test_invalid_columns_rejected(self):

        with self.assertRaises(ValueError):

            self.create(
                [self.single],
                columns=0
            )

    def test_figure_closed_after_export(self):

        before = set(
            plt.get_fignums()
        )

        self.create([
            self.single,
            self.multi
        ])

        after = set(
            plt.get_fignums()
        )

        self.assertEqual(
            before,
            after
        )

    def test_figure_closed_after_failure(self):

        before = set(
            plt.get_fignums()
        )

        with patch(
            "matplotlib.figure.Figure.savefig",
            side_effect=OSError(
                "Synthetic export failure"
            )
        ):

            with self.assertRaises(OSError):

                self.create([
                    self.single,
                    self.multi
                ])

        after = set(
            plt.get_fignums()
        )

        self.assertEqual(
            before,
            after
        )

    def test_record_preservation(self):

        records = [
            self.single,
            self.multi
        ]

        original = json.dumps(
            records,
            sort_keys=True
        )

        self.create(records)

        self.assertEqual(
            json.dumps(
                records,
                sort_keys=True
            ),
            original
        )


if __name__ == "__main__":

    unittest.main()
    