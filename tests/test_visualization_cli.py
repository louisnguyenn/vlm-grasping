import io
import unittest

from contextlib import redirect_stderr
from pathlib import Path

from experiments.visualize_run import parse_args


class TestVisualizationCLI(unittest.TestCase):

    def setUp(self):

        self.base_args = [
            "--run-dir",
            "results/synthetic"
        ]

    def parse(self, *extra_args):

        return parse_args(
            self.base_args + list(extra_args)
        )

    def assert_parser_error(self, arguments):

        with redirect_stderr(io.StringIO()):

            with self.assertRaises(SystemExit) as context:

                parse_args(arguments)

        self.assertEqual(
            context.exception.code,
            2
        )

    def test_run_directory(self):

        args = self.parse()

        self.assertEqual(
            args.run_dir,
            Path("results/synthetic")
        )

    def test_default_columns(self):

        self.assertEqual(
            self.parse().columns,
            2
        )

    def test_default_visibility(self):

        args = self.parse()

        self.assertFalse(args.hide_ground_truth)
        self.assertFalse(args.hide_labels)
        self.assertFalse(args.hide_diversity)

    def test_default_summaries(self):

        args = self.parse()

        self.assertFalse(args.show_metrics)
        self.assertFalse(args.show_invalid)

    def test_default_error_limit(self):

        self.assertEqual(
            self.parse().max_errors,
            5
        )

    def test_hide_ground_truth(self):

        self.assertTrue(
            self.parse("--hide-ground-truth")
            .hide_ground_truth
        )

    def test_hide_labels(self):

        self.assertTrue(
            self.parse("--hide-labels")
            .hide_labels
        )

    def test_hide_diversity(self):

        self.assertTrue(
            self.parse("--hide-diversity")
            .hide_diversity
        )

    def test_show_metrics(self):

        self.assertTrue(
            self.parse("--show-metrics")
            .show_metrics
        )

    def test_show_invalid(self):

        self.assertTrue(
            self.parse("--show-invalid")
            .show_invalid
        )

    def test_custom_error_limit(self):

        self.assertEqual(
            self.parse("--max-errors", "2")
            .max_errors,
            2
        )

    def test_custom_columns(self):

        self.assertEqual(
            self.parse("--columns", "4")
            .columns,
            4
        )

    def test_image_filter(self):

        args = self.parse(
            "--image-ids",
            "pcd0816",
            "pcd0312"
        )

        self.assertEqual(
            args.image_ids,
            ["pcd0816", "pcd0312"]
        )

    def test_prompt_filter(self):

        args = self.parse(
            "--prompts",
            "sp01",
            "sp04"
        )

        self.assertEqual(
            args.prompts,
            ["SP01", "SP04"]
        )

    def test_combined_configuration(self):

        args = self.parse(
            "--hide-ground-truth",
            "--hide-labels",
            "--hide-diversity",
            "--show-metrics",
            "--show-invalid",
            "--max-errors", "2",
            "--columns", "3"
        )

        self.assertTrue(args.hide_ground_truth)
        self.assertTrue(args.hide_labels)
        self.assertTrue(args.hide_diversity)
        self.assertTrue(args.show_metrics)
        self.assertTrue(args.show_invalid)

        self.assertEqual(args.max_errors, 2)
        self.assertEqual(args.columns, 3)

    def test_missing_run_directory(self):

        self.assert_parser_error([])

    def test_zero_columns(self):

        self.assert_parser_error(
            self.base_args + ["--columns", "0"]
        )

    def test_negative_columns(self):

        self.assert_parser_error(
            self.base_args + ["--columns", "-1"]
        )

    def test_noninteger_columns(self):

        self.assert_parser_error(
            self.base_args + ["--columns", "1.5"]
        )

    def test_zero_error_limit(self):

        self.assert_parser_error(
            self.base_args + ["--max-errors", "0"]
        )

    def test_negative_error_limit(self):

        self.assert_parser_error(
            self.base_args + ["--max-errors", "-1"]
        )

    def test_noninteger_error_limit(self):

        self.assert_parser_error(
            self.base_args + ["--max-errors", "2.5"]
        )

    def test_unknown_argument(self):

        self.assert_parser_error(
            self.base_args + ["--unknown-option"]
        )


if __name__ == "__main__":

    unittest.main()
    