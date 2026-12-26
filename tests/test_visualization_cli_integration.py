import io
import json
import tempfile
import unittest

from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image

from src.prediction import (
    standardize_multi_grasp_prediction
)

from experiments.visualize_run import main


class TestVisualizationCLIIntegration(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()

        self.addCleanup(
            self.temp_dir.cleanup
        )

        self.root = Path(self.temp_dir.name)

        self.dataset_dir = self.root / "dataset"
        self.run_dir = self.root / "experiment"

        self.dataset_dir.mkdir()
        self.run_dir.mkdir()

        self.image_ids = [
            "pcd0001",
            "pcd0002"
        ]

        self.create_dataset()
        self.create_saved_run()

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

    def create_dataset(self):

        for image_id in self.image_ids:

            image = Image.new(
                "RGB",
                (640, 480),
                color=(220, 220, 220)
            )

            image.save(
                self.dataset_dir / f"{image_id}r.png"
            )

            annotation_path = (
                self.dataset_dir
                / f"{image_id}cpos.txt"
            )

            annotation_path.write_text(
                "300 200\n"
                "320 200\n"
                "320 230\n"
                "300 230\n",
                encoding="utf-8"
            )

    def make_record(
        self,
        image_id,
        prompt_id,
        candidates
    ):

        record = standardize_multi_grasp_prediction(
            raw_response=json.dumps({
                "grasps": candidates
            }),
            image_width=640,
            image_height=480,
            requested_grasp_count=3
        )

        record.update({
            "image_id": image_id,
            "prompt_id": prompt_id,
            "trial": 1,
            "model": "synthetic-test",
            "latency_sec": 1.5,
            "total_tokens": 500
        })

        return record

    def create_saved_run(self):

        config = {
            "run_id": "synthetic-integration",
            "dataset": str(self.dataset_dir),
            "model": "synthetic-test"
        }

        config_path = self.run_dir / "config.json"

        config_path.write_text(
            json.dumps(config, indent=4),
            encoding="utf-8"
        )

        records = []

        for image_id in self.image_ids:

            records.append(
                self.make_record(
                    image_id,
                    "SP01",
                    [
                        self.make_candidate(200, 200),
                        self.make_candidate(250, 250),
                        self.make_candidate(350, 300)
                    ]
                )
            )

            records.append(
                self.make_record(
                    image_id,
                    "SP04",
                    [
                        self.make_candidate(200, 200),
                        self.make_candidate(-10, 200),
                        self.make_candidate(202, 202)
                    ]
                )
            )

        predictions_path = (
            self.run_dir / "predictions.jsonl"
        )

        with predictions_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            for record in records:

                file.write(
                    json.dumps(record) + "\n"
                )

    def run_cli(self, *extra_args):

        arguments = [
            "--run-dir",
            str(self.run_dir),
            *extra_args
        ]

        with redirect_stdout(io.StringIO()):

            main(arguments)

    def get_output_files(self):

        output_dir = (
            self.run_dir / "visualizations"
        )

        return sorted(
            output_dir.glob("*.png")
        )

    def test_complete_pipeline(self):

        self.run_cli()

        files = self.get_output_files()

        self.assertEqual(
            len(files),
            2
        )

        for path in files:

            self.assertGreater(
                path.stat().st_size,
                0
            )

    def test_expected_output_names(self):

        self.run_cli()

        names = {
            path.name
            for path in self.get_output_files()
        }

        self.assertEqual(
            names,
            {
                "pcd0001_trial_01.png",
                "pcd0002_trial_01.png"
            }
        )

    def test_valid_png_exports(self):

        self.run_cli()

        files = self.get_output_files()

        self.assertEqual(len(files), 2)

        for path in files:

            with Image.open(path) as image:

                self.assertEqual(
                    image.format,
                    "PNG"
                )

                self.assertGreater(
                    image.width,
                    0
                )

                self.assertGreater(
                    image.height,
                    0
                )

                image.verify()

    def test_image_filter(self):

        self.run_cli(
            "--image-ids",
            "pcd0001"
        )

        files = self.get_output_files()

        self.assertEqual(
            len(files),
            1
        )

        self.assertEqual(
            files[0].name,
            "pcd0001_trial_01.png"
        )

    @patch(
        "matplotlib.figure.Figure.savefig",
        autospec=True
    )
    def test_prompt_filter(self, mock_save):

        self.run_cli(
            "--image-ids",
            "pcd0001",
            "--prompts",
            "sp04"
        )

        mock_save.assert_called_once()

        figure = mock_save.call_args.args[0]

        self.assertEqual(
            len(figure.axes),
            1
        )

        self.assertIn(
            "SP04",
            figure.axes[0].get_title()
        )

    @patch(
        "matplotlib.figure.Figure.savefig",
        autospec=True
    )
    def test_metrics_enabled(self, mock_save):

        self.run_cli(
            "--image-ids",
            "pcd0001",
            "--show-metrics"
        )

        figure = mock_save.call_args.args[0]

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

    @patch(
        "matplotlib.figure.Figure.savefig",
        autospec=True
    )
    def test_invalid_summary_enabled(self, mock_save):

        self.run_cli(
            "--image-ids",
            "pcd0001",
            "--show-invalid"
        )

        figure = mock_save.call_args.args[0]

        texts = [
            artist.get_text()
            for ax in figure.axes
            for artist in ax.texts
        ]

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
    def test_default_summaries_disabled(self, mock_save):

        self.run_cli(
            "--image-ids",
            "pcd0001"
        )

        figure = mock_save.call_args.args[0]

        texts = [
            artist.get_text()
            for ax in figure.axes
            for artist in ax.texts
        ]

        self.assertFalse(
            any(
                "Experimental summary" in text
                or "Invalid predictions" in text
                for text in texts
            )
        )

    @patch(
        "matplotlib.figure.Figure.savefig",
        autospec=True
    )
    def test_hide_ground_truth(self, mock_save):

        self.run_cli(
            "--image-ids",
            "pcd0001",
            "--hide-ground-truth"
        )

        figure = mock_save.call_args.args[0]

        patch_counts = [
            len(ax.patches)
            for ax in figure.axes
        ]

        self.assertEqual(
            patch_counts,
            [3, 2]
        )

    @patch(
        "matplotlib.figure.Figure.savefig",
        autospec=True
    )
    def test_hide_labels(self, mock_save):

        self.run_cli(
            "--image-ids",
            "pcd0001",
            "--hide-labels"
        )

        figure = mock_save.call_args.args[0]

        texts = [
            artist.get_text()
            for ax in figure.axes
            for artist in ax.texts
        ]

        self.assertFalse(
            any(
                text.startswith("G")
                for text in texts
            )
        )

    @patch(
        "matplotlib.figure.Figure.savefig",
        autospec=True
    )
    def test_hide_diversity(self, mock_save):

        self.run_cli(
            "--image-ids",
            "pcd0001",
            "--hide-diversity"
        )

        figure = mock_save.call_args.args[0]

        for ax in figure.axes:

            _, labels = ax.get_legend_handles_labels()

            self.assertNotIn(
                "Near duplicate",
                labels
            )

            self.assertIn(
                "VLM prediction",
                labels
            )

    def test_combined_configuration_export(self):

        self.run_cli(
            "--image-ids",
            "pcd0001",
            "--columns", "1",
            "--hide-ground-truth",
            "--hide-labels",
            "--hide-diversity",
            "--show-metrics",
            "--show-invalid",
            "--max-errors", "2"
        )

        files = self.get_output_files()

        self.assertEqual(
            len(files),
            1
        )

        self.assertGreater(
            files[0].stat().st_size,
            0
        )

    def test_saved_data_preservation(self):

        config_path = self.run_dir / "config.json"

        predictions_path = (
            self.run_dir / "predictions.jsonl"
        )

        config_before = config_path.read_bytes()

        predictions_before = (
            predictions_path.read_bytes()
        )

        self.run_cli(
            "--show-metrics",
            "--show-invalid"
        )

        self.assertEqual(
            config_path.read_bytes(),
            config_before
        )

        self.assertEqual(
            predictions_path.read_bytes(),
            predictions_before
        )

    def test_figure_cleanup(self):

        figures_before = set(
            plt.get_fignums()
        )

        self.run_cli(
            "--show-metrics",
            "--show-invalid"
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
    