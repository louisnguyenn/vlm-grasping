import json
import unittest

from src.prediction import (
    standardize_multi_grasp_prediction,
    standardize_corner_prediction
)


IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480


def make_candidate(x=280, y=260):

    return {
        "corners": [
            {"x": x, "y": y},
            {"x": x + 20, "y": y},
            {"x": x + 20, "y": y + 30},
            {"x": x, "y": y + 30}
        ]
    }


def make_response(candidates):

    return json.dumps({
        "grasps": candidates
    })


class TestMultiGraspPrediction(unittest.TestCase):

    def standardize(self, candidates, requested=3):

        return standardize_multi_grasp_prediction(
            raw_response=make_response(candidates),
            image_width=IMAGE_WIDTH,
            image_height=IMAGE_HEIGHT,
            requested_grasp_count=requested
        )

    def test_all_valid(self):

        result = self.standardize([
            make_candidate(100, 100),
            make_candidate(200, 200),
            make_candidate(300, 300)
        ])

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["valid_grasp_count"], 3)
        self.assertEqual(result["invalid_grasp_count"], 0)
        self.assertTrue(result["count_compliant"])
        self.assertEqual(result["structural_validity"], 1.0)
        self.assertEqual(result["valid_grasp_yield"], 1.0)

    def test_partially_valid(self):

        result = self.standardize([
            make_candidate(100, 100),
            make_candidate(-10, 100),
            make_candidate(300, 300)
        ])

        self.assertEqual(
            result["status"],
            "partially_valid"
        )

        self.assertEqual(result["valid_grasp_count"], 2)
        self.assertEqual(result["invalid_grasp_count"], 1)

        self.assertTrue(result["grasps"][0]["valid"])
        self.assertFalse(result["grasps"][1]["valid"])
        self.assertTrue(result["grasps"][2]["valid"])

        self.assertAlmostEqual(
            result["structural_validity"],
            2 / 3
        )

    def test_insufficient_grasps(self):

        result = self.standardize([
            make_candidate(),
            make_candidate(300, 300)
        ])

        self.assertEqual(
            result["status"],
            "count_mismatch"
        )

        self.assertFalse(result["count_compliant"])
        self.assertEqual(result["missing_grasp_count"], 1)
        self.assertEqual(result["returned_grasp_count"], 2)

    def test_excess_grasps(self):

        result = self.standardize([
            make_candidate(100, 100),
            make_candidate(200, 200),
            make_candidate(300, 300),
            make_candidate(400, 400)
        ])

        self.assertEqual(result["returned_grasp_count"], 4)
        self.assertEqual(result["excess_grasp_count"], 1)
        self.assertFalse(result["count_compliant"])

        self.assertAlmostEqual(
            result["valid_grasp_yield"],
            4 / 3
        )

    def test_all_invalid(self):

        result = self.standardize([
            make_candidate(-10, 100),
            make_candidate(-20, 100),
            make_candidate(-30, 100)
        ])

        self.assertEqual(
            result["status"],
            "invalid_prediction"
        )

        self.assertEqual(result["valid_grasp_count"], 0)
        self.assertEqual(result["structural_validity"], 0)

    def test_empty_prediction(self):

        result = self.standardize([])

        self.assertEqual(
            result["status"],
            "empty_prediction"
        )

        self.assertEqual(result["returned_grasp_count"], 0)
        self.assertEqual(result["missing_grasp_count"], 3)
        self.assertIsNone(result["structural_validity"])
        self.assertEqual(result["valid_grasp_yield"], 0)

    def test_invalid_candidate_structure(self):

        result = self.standardize([
            None,
            {},
            make_candidate()
        ])

        self.assertEqual(result["valid_grasp_count"], 1)
        self.assertEqual(result["invalid_grasp_count"], 2)

    def test_original_corner_preservation(self):

        candidate = make_candidate()

        result = self.standardize(
            [candidate],
            requested=1
        )

        self.assertEqual(
            result["grasps"][0]["corners"],
            candidate["corners"]
        )

    def test_raw_invalid_candidate_preservation(self):

        candidate = make_candidate(-10, 100)

        result = self.standardize(
            [candidate],
            requested=1
        )

        self.assertEqual(
            result["grasps"][0]["raw_candidate"],
            candidate
        )

        self.assertIsNotNone(
            result["grasps"][0]["error"]
        )

    def test_geometry_reconstruction(self):

        result = self.standardize(
            [make_candidate()],
            requested=1
        )

        grasp = result["grasps"][0]["grasp"]

        self.assertAlmostEqual(grasp["x"], 290)
        self.assertAlmostEqual(grasp["y"], 275)
        self.assertAlmostEqual(grasp["angle_deg"], -90)
        self.assertAlmostEqual(grasp["width_px"], 30)
        self.assertAlmostEqual(grasp["height_px"], 20)

    def test_grasp_ids(self):

        result = self.standardize([
            make_candidate(),
            make_candidate(-10, 100),
            make_candidate(300, 300)
        ])

        grasp_ids = [
            grasp["grasp_id"]
            for grasp in result["grasps"]
        ]

        self.assertEqual(grasp_ids, [1, 2, 3])

    def test_malformed_json(self):

        with self.assertRaises(ValueError):

            standardize_multi_grasp_prediction(
                "Invalid JSON",
                IMAGE_WIDTH,
                IMAGE_HEIGHT,
                3
            )

    def test_invalid_response_structure(self):

        for response in [
            "{}",
            "null",
            "[]",
            '{"grasps": null}',
            '{"grasps": {}}'
        ]:

            with self.subTest(response=response):

                with self.assertRaises(ValueError):

                    standardize_multi_grasp_prediction(
                        response,
                        IMAGE_WIDTH,
                        IMAGE_HEIGHT,
                        3
                    )

    def test_markdown_response(self):

        response = make_response([
            make_candidate()
        ])

        fenced = "```json\n" + response + "\n```"

        result = standardize_multi_grasp_prediction(
            fenced,
            IMAGE_WIDTH,
            IMAGE_HEIGHT,
            1
        )

        self.assertEqual(result["status"], "success")

    def test_invalid_requested_count(self):

        for count in [0, -1, True, 2.5, "3"]:

            with self.subTest(count=count):

                with self.assertRaises(ValueError):

                    self.standardize(
                        [make_candidate()],
                        requested=count
                    )

    def test_single_grasp_compatibility(self):

        candidate = make_candidate()

        single = standardize_corner_prediction(
            json.dumps({"grasp": candidate}),
            IMAGE_WIDTH,
            IMAGE_HEIGHT
        )

        multiple = self.standardize(
            [candidate],
            requested=1
        )

        self.assertEqual(
            single["grasp"],
            multiple["grasps"][0]["grasp"]
        )

        self.assertEqual(
            single["corners"],
            multiple["grasps"][0]["corners"]
        )

    def test_count_mismatch_with_invalid_candidate(self):

        result = self.standardize([
            make_candidate(),
            make_candidate(-10, 100)
        ])

        self.assertEqual(
            result["status"],
            "partially_valid"
        )

        self.assertFalse(result["count_compliant"])
        self.assertEqual(result["missing_grasp_count"], 1)

    def test_invalid_image_dimensions(self):

        with self.assertRaises(ValueError):

            standardize_multi_grasp_prediction(
                make_response([make_candidate()]),
                0,
                IMAGE_HEIGHT,
                1
            )


if __name__ == "__main__":

    unittest.main()
