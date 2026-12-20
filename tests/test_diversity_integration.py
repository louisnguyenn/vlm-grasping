import json
import unittest

from src.diversity import DuplicateThresholds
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


def standardize(
    candidates,
    requested=3,
    thresholds=None
):

    return standardize_multi_grasp_prediction(
        raw_response=json.dumps({
            "grasps": candidates
        }),
        image_width=640,
        image_height=480,
        requested_grasp_count=requested,
        duplicate_thresholds=thresholds
    )


class TestDiversityIntegration(unittest.TestCase):

    def test_all_distinct(self):

        result = standardize([
            make_candidate(100),
            make_candidate(200),
            make_candidate(300)
        ])

        diversity = result["diversity"]

        self.assertEqual(
            diversity["unique_grasp_count"], 3
        )

        self.assertEqual(
            diversity["duplicate_grasp_count"], 0
        )

        self.assertEqual(
            result["unique_grasp_yield"], 1
        )

    def test_all_identical(self):

        result = standardize([
            make_candidate(),
            make_candidate(),
            make_candidate()
        ])

        diversity = result["diversity"]

        self.assertEqual(
            diversity["unique_grasp_count"], 1
        )

        self.assertEqual(
            diversity["duplicate_grasp_count"], 2
        )

        self.assertAlmostEqual(
            result["unique_grasp_yield"], 1 / 3
        )

    def test_invalid_grasps_excluded(self):

        result = standardize([
            make_candidate(100),
            make_candidate(-10),
            make_candidate(200)
        ])

        diversity = result["diversity"]

        self.assertEqual(
            result["valid_grasp_count"], 2
        )

        self.assertEqual(
            diversity["valid_grasp_count"], 2
        )

        self.assertEqual(
            diversity["pairwise_comparison_count"], 1
        )

    def test_original_ids_preserved(self):

        result = standardize([
            make_candidate(100),
            make_candidate(-10),
            make_candidate(102),
            make_candidate(-20),
            make_candidate(300)
        ], requested=5)

        diversity = result["diversity"]

        self.assertEqual(
            diversity["valid_grasp_ids"],
            [1, 3, 5]
        )

        pairs = [
            (
                comparison["grasp_id_a"],
                comparison["grasp_id_b"]
            )
            for comparison
            in diversity["pairwise_comparisons"]
        ]

        self.assertEqual(
            pairs,
            [(1, 3), (1, 5), (3, 5)]
        )

    def test_original_group_ids_preserved(self):

        result = standardize([
            make_candidate(-10),
            make_candidate(100),
            make_candidate(-20),
            make_candidate(102),
            make_candidate(300)
        ], requested=5)

        groups = result["diversity"]["groups"]

        self.assertEqual(
            groups[0]["representative_id"], 2
        )

        self.assertEqual(
            groups[0]["member_ids"], [2, 4]
        )

        self.assertEqual(
            groups[0]["duplicates"][0]["grasp_id"],
            4
        )

        self.assertEqual(
            groups[1]["representative_id"], 5
        )

    def test_all_invalid(self):

        result = standardize([
            make_candidate(-10),
            make_candidate(-20),
            make_candidate(-30)
        ])

        diversity = result["diversity"]

        self.assertEqual(
            diversity["unique_grasp_count"], 0
        )

        self.assertIsNone(
            diversity["duplicate_rate"]
        )

        self.assertEqual(
            result["unique_grasp_yield"], 0
        )

    def test_empty_prediction(self):

        result = standardize([])

        self.assertEqual(
            result["diversity"]["unique_grasp_count"],
            0
        )

        self.assertEqual(
            result["unique_grasp_yield"], 0
        )

    def test_single_valid_grasp(self):

        result = standardize([
            make_candidate(100),
            make_candidate(-10),
            make_candidate(-20)
        ])

        diversity = result["diversity"]

        self.assertEqual(
            diversity["unique_grasp_count"], 1
        )

        self.assertIsNone(
            diversity["duplicate_pair_rate"]
        )

        self.assertAlmostEqual(
            result["unique_grasp_yield"], 1 / 3
        )

    def test_custom_thresholds(self):

        candidates = [
            make_candidate(100),
            make_candidate(104)
        ]

        default = standardize(
            candidates,
            requested=2
        )

        strict = standardize(
            candidates,
            requested=2,
            thresholds=DuplicateThresholds(
                center_distance_px=2
            )
        )

        self.assertEqual(
            default["diversity"]["unique_grasp_count"],
            1
        )

        self.assertEqual(
            strict["diversity"]["unique_grasp_count"],
            2
        )

    def test_excess_unique_grasps(self):

        result = standardize([
            make_candidate(100),
            make_candidate(200),
            make_candidate(300)
        ], requested=2)

        self.assertAlmostEqual(
            result["unique_grasp_yield"], 1.5
        )

        self.assertFalse(
            result["count_compliant"]
        )

    def test_duplicate_predictions_preserved(self):

        result = standardize([
            make_candidate(),
            make_candidate(),
            make_candidate()
        ])

        self.assertEqual(
            len(result["grasps"]), 3
        )

        self.assertEqual(
            result["valid_grasp_count"], 3
        )

        self.assertEqual(
            result["diversity"]["unique_grasp_count"],
            1
        )

    def test_unique_yield_relationship(self):

        result = standardize([
            make_candidate(100),
            make_candidate(100),
            make_candidate(-10),
            make_candidate(200),
            make_candidate(-20)
        ], requested=5)

        expected = (
            result["valid_grasp_yield"]
            * result["diversity"]["unique_grasp_rate"]
        )

        self.assertAlmostEqual(
            result["unique_grasp_yield"],
            expected
        )

    def test_json_serialization(self):

        result = standardize([
            make_candidate(100),
            make_candidate(102),
            make_candidate(300)
        ])

        serialized = json.dumps(
            result,
            allow_nan=False
        )

        restored = json.loads(serialized)

        self.assertEqual(result, restored)


if __name__ == "__main__":

    unittest.main()
    