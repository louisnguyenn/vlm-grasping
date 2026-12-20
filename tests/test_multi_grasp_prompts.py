import unittest

from src.prompts import (
    load_prompt,
    validate_grasp_count
)


class TestMultiGraspPrompts(unittest.TestCase):

    def test_valid_grasp_counts(self):

        for count in [1, 2, 3, 5]:

            with self.subTest(count=count):

                self.assertEqual(
                    validate_grasp_count(count),
                    count
                )

    def test_invalid_grasp_counts(self):

        for count in [
            0, -1, 2.5, "3", None, True
        ]:

            with self.subTest(count=count):

                with self.assertRaises(ValueError):

                    validate_grasp_count(count)

    def test_default_single_grasp(self):

        prompt = load_prompt(
            "SP01", 640, 480, "mango"
        )

        self.assertIn(
            "Generate a grasp for the mango.",
            prompt
        )

        self.assertIn('"grasp":', prompt)

    def test_explicit_single_grasp(self):

        default = load_prompt(
            "SP01", 640, 480, "mango"
        )

        explicit = load_prompt(
            "SP01", 640, 480, "mango", 1
        )

        self.assertEqual(default, explicit)

    def test_multiple_grasp_instruction(self):

        prompt = load_prompt(
            "SP01", 640, 480, "mango", 3
        )

        self.assertIn(
            "Generate 3 distinct grasps for the mango.",
            prompt
        )

    def test_multiple_grasp_output_schema(self):

        prompt = load_prompt(
            "SP01", 640, 480, "cup", 3
        )

        self.assertIn('"grasps": [', prompt)

    def test_grasp_count_substitution(self):

        prompt = load_prompt(
            "SP01", 640, 480, "cup", 5
        )

        self.assertIn(
            "Return exactly 5 distinct grasp rectangles",
            prompt
        )

        self.assertNotIn(
            "{grasp_count}",
            prompt
        )

    def test_image_dimensions(self):

        prompt = load_prompt(
            "SP01", 640, 480, "cup", 3
        )

        self.assertIn("640 pixels wide", prompt)

        self.assertIn("480 pixels high", prompt)

    def test_cumulative_instruction_preservation(self):

        prompt = load_prompt(
            "SP04", 640, 480, "spatula", 3
        )

        self.assertIn(
            "Estimate the pixel point of the gravitational center of the spatula.",
            prompt
        )

        self.assertIn(
            "Identify contact points for the spatula.",
            prompt
        )

        self.assertIn(
            "Identify a graspable region of the spatula.",
            prompt
        )

    def test_all_objects_and_strategies(self):

        objects = [
            "cup",
            "mango",
            "scissor",
            "spatula"
        ]

        strategies = [
            "SP01",
            "SP02",
            "SP03",
            "SP04"
        ]

        for object_name in objects:

            for prompt_id in strategies:

                with self.subTest(
                    object_name=object_name,
                    prompt_id=prompt_id
                ):

                    prompt = load_prompt(
                        prompt_id,
                        640,
                        480,
                        object_name,
                        3
                    )

                    self.assertIn(
                        "Generate 3 distinct grasps",
                        prompt
                    )

                    self.assertNotIn(
                        "{object_name}",
                        prompt
                    )

    def test_common_output_consistency(self):

        baseline = load_prompt(
            "SP01", 640, 480, "mango", 3
        )

        comparison = load_prompt(
            "SP04", 640, 480, "mango", 3
        )

        self.assertEqual(
            baseline.split("\n\n", 1)[1],
            comparison.split("\n\n", 1)[1]
        )

    def test_legacy_multiple_grasp_rejection(self):

        with self.assertRaises(ValueError):

            load_prompt(
                "P1", 640, 480,
                grasp_count=3
            )


if __name__ == "__main__":

    unittest.main()
    