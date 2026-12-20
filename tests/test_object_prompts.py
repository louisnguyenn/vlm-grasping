import unittest

from src.prompts import (
    load_prompt,
    get_prompt_ids,
    get_prompt_config,
    normalize_object_name
)


class TestObjectPrompts(unittest.TestCase):

    def test_prompt_ids(self):

        self.assertEqual(
            get_prompt_ids(),
            [
                "P1", "P2", "P3", "P4",
                "SP01", "SP02", "SP03", "SP04"
            ]
        )

    def test_object_normalization(self):

        self.assertEqual(
            normalize_object_name("scissor"),
            "pair of scissors"
        )

        self.assertEqual(
            normalize_object_name(" MANGO "),
            "mango"
        )

    def test_invalid_object_name(self):

        for value in [None, 123, "", "   "]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    normalize_object_name(value)

    def test_all_object_categories(self):

        objects = {
            "cup": "cup",
            "mango": "mango",
            "scissor": "pair of scissors",
            "spatula": "spatula"
        }

        for label, expected in objects.items():

            with self.subTest(label=label):

                prompt = load_prompt(
                    "SP01",
                    640,
                    480,
                    object_name=label
                )

                self.assertIn(
                    f"Generate a grasp for the {expected}.",
                    prompt
                )

                self.assertNotIn(
                    "{object_name}",
                    prompt
                )

    def test_missing_object_name(self):

        with self.assertRaises(ValueError):

            load_prompt("SP01", 640, 480)

    def test_image_dimensions(self):

        prompt = load_prompt(
            "SP01", 640, 480, "cup"
        )

        self.assertIn("640 pixels wide", prompt)
        self.assertIn("480 pixels high", prompt)

        self.assertNotIn("{image_width}", prompt)
        self.assertNotIn("{image_height}", prompt)

    def test_cumulative_instructions(self):

        for index in range(1, 4):

            previous = get_prompt_config(
                f"SP{index:02d}"
            )["instructions"]

            current = get_prompt_config(
                f"SP{index + 1:02d}"
            )["instructions"]

            self.assertEqual(
                current[:-1],
                previous
            )

            self.assertEqual(
                len(current),
                len(previous) + 1
            )

    def test_contact_point_instruction(self):

        prompt = load_prompt(
            "SP03", 640, 480, "spatula"
        )

        self.assertIn(
            "Identify contact points for the spatula.",
            prompt
        )

    def test_common_output_consistency(self):

        baseline = load_prompt(
            "SP01", 640, 480, "mango"
        )

        for index in range(2, 5):

            comparison = load_prompt(
                f"SP{index:02d}",
                640,
                480,
                "mango"
            )

            self.assertEqual(
                baseline.split("\n\n", 1)[1],
                comparison.split("\n\n", 1)[1]
            )

    def test_legacy_compatibility(self):

        for prompt_id in ["P1", "P2", "P3", "P4"]:

            with self.subTest(prompt_id=prompt_id):

                prompt = load_prompt(
                    prompt_id, 640, 480
                )

                self.assertTrue(prompt.strip())

if __name__ == "__main__":

    unittest.main()
