import json
import tempfile
from tempfile import TemporaryDirectory
import unittest

from pathlib import Path
from unittest.mock import patch

import numpy as np
import matplotlib.pyplot as plt

from src.prediction import (
    standardize_multi_grasp_prediction
)

from experiments.visualize_run import (
    create_comparison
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

class TestComparisonSummaryConfiguration(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()

        self.addCleanup(
            self.temp_dir.cleanup
        )

        self.output_path = (
            Path(self.temp_dir.name)
            / "comparison.png"
        )

        self.image = np.zeros(
            (480, 640, 3),
            dtype=np.uint8
        )

        self.record = standardize_multi_grasp_prediction(
            raw_response=json.dumps({
                "grasps": [
                    self.make_candidate(200, 200),
                    self.make_candidate(-10, 200),
                    self.make_candidate(350, 250)
                ]
            }),
            image_width=640,
            image_height=480,
            requested_grasp_count=3
        )

        self.record.update({
            "image_id": "synthetic",
            "prompt_id": "SP01",
            "trial": 1,
            "model": "synthetic-test"
        })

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

    @patch(
        "experiments.visualize_run.plot_experiment_prediction"
    )
    def test_metrics_forwarding(self, mock_plot):

        create_comparison(
            self.image,
            [self.record],
            [],
            self.output_path,
            show_metrics=True
        )

        self.assertTrue(
            mock_plot.call_args.kwargs["show_metrics"]
        )

    @patch(
        "experiments.visualize_run.plot_experiment_prediction"
    )
    def test_invalid_forwarding(self, mock_plot):

        create_comparison(
            self.image,
            [self.record],
            [],
            self.output_path,
            show_invalid=True
        )

        self.assertTrue(
            mock_plot.call_args.kwargs["show_invalid"]
        )

    @patch(
        "experiments.visualize_run.plot_experiment_prediction"
    )
    def test_error_limit_forwarding(self, mock_plot):

        create_comparison(
            self.image,
            [self.record],
            [],
            self.output_path,
            max_errors=2
        )

        self.assertEqual(
            mock_plot.call_args.kwargs["max_errors"],
            2
        )

    @patch(
        "experiments.visualize_run.plot_experiment_prediction"
    )
    def test_default_configuration(self, mock_plot):

        create_comparison(
            self.image,
            [self.record],
            [],
            self.output_path
        )

        kwargs = mock_plot.call_args.kwargs

        self.assertFalse(kwargs["show_metrics"])
        self.assertFalse(kwargs["show_invalid"])
        self.assertEqual(kwargs["max_errors"], 5)

    @patch(
        "experiments.visualize_run.plot_experiment_prediction"
    )
    def test_configuration_for_every_panel(self, mock_plot):

        records = [
            {
                **self.record,
                "prompt_id": prompt_id
            }
            for prompt_id in ["SP01", "SP02", "SP03", "SP04"]
        ]

        create_comparison(
            self.image,
            records,
            [],
            self.output_path,
            show_ground_truth=False,
            show_labels=False,
            show_diversity=False,
            show_metrics=True,
            show_invalid=True,
            max_errors=2
        )

        self.assertEqual(
            mock_plot.call_count,
            4
        )

        for call in mock_plot.call_args_list:

            kwargs = call.kwargs

            self.assertFalse(kwargs["show_ground_truth"])
            self.assertFalse(kwargs["show_labels"])
            self.assertFalse(kwargs["show_diversity"])
            self.assertTrue(kwargs["show_metrics"])
            self.assertTrue(kwargs["show_invalid"])
            self.assertEqual(kwargs["max_errors"], 2)

    @patch(
        "matplotlib.figure.Figure.savefig",
        autospec=True
    )
    def test_real_summary_rendering(self, mock_save):

        create_comparison(
            self.image,
            [self.record],
            [],
            self.output_path,
            show_metrics=True,
            show_invalid=True
        )

        figure = mock_save.call_args.args[0]

        texts = [
            artist.get_text()
            for artist in figure.axes[0].texts
        ]

        self.assertTrue(
            any(
                "Experimental summary" in text
                for text in texts
            )
        )

        self.assertTrue(
            any(
                "G2: Corner 1: x out of bounds" in text
                for text in texts
            )
        )

    @patch(
        "matplotlib.figure.Figure.savefig",
        autospec=True
    )
    def test_summaries_in_multiple_panels(self, mock_save):

        records = [
            {
                **self.record,
                "prompt_id": "SP01"
            },
            {
                **self.record,
                "prompt_id": "SP04"
            }
        ]

        create_comparison(
            self.image,
            records,
            [],
            self.output_path,
            show_metrics=True,
            show_invalid=True
        )

        figure = mock_save.call_args.args[0]

        self.assertEqual(
            len(figure.axes),
            2
        )

        for ax in figure.axes:

            texts = [
                artist.get_text()
                for artist in ax.texts
            ]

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

    @patch(
        "matplotlib.figure.Figure.savefig",
        autospec=True
    )
    def test_mixed_format_compatibility(self, mock_save):

        single_record = {
            "image_id": "synthetic",
            "prompt_id": "SP01",
            "trial": 1,
            "model": "synthetic-test",
            "valid": False,
            "status": "invalid_prediction",
            "error": "Invalid geometry"
        }

        create_comparison(
            self.image,
            [single_record, self.record],
            [],
            self.output_path,
            show_metrics=True,
            show_invalid=True
        )

        figure = mock_save.call_args.args[0]

        single_texts = [
            artist.get_text()
            for artist in figure.axes[0].texts
        ]

        multi_texts = [
            artist.get_text()
            for artist in figure.axes[1].texts
        ]

        self.assertFalse(
            any(
                "Experimental summary" in text
                for text in single_texts
            )
        )

        self.assertTrue(
            any(
                "Experimental summary" in text
                for text in multi_texts
            )
        )

    def test_actual_file_export(self):

        result = create_comparison(
            self.image,
            [self.record],
            [],
            self.output_path,
            show_metrics=True,
            show_invalid=True
        )

        self.assertEqual(
            result,
            self.output_path
        )

        self.assertTrue(
            self.output_path.is_file()
        )

        self.assertGreater(
            self.output_path.stat().st_size,
            0
        )

    def test_figure_closed_after_export(self):

        figures_before = set(
            plt.get_fignums()
        )

        create_comparison(
            self.image,
            [self.record],
            [],
            self.output_path,
            show_metrics=True,
            show_invalid=True
        )

        figures_after = set(
            plt.get_fignums()
        )

        self.assertEqual(
            figures_before,
            figures_after
        )

if __name__ == "__main__":

    unittest.main()
    