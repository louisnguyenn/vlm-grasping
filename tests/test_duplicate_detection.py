import unittest

from src.diversity import (
    DuplicateThresholds,
    classify_grasp_pair
)


def make_grasp(
    x=280,
    y=260,
    angle=30,
    width=40,
    height=20
):

    return {
        "x": x,
        "y": y,
        "angle_deg": angle,
        "width_px": width,
        "height_px": height
    }


class TestDuplicateDetection(unittest.TestCase):

    def test_default_thresholds(self):

        thresholds = DuplicateThresholds()

        self.assertEqual(
            thresholds.center_distance_px,
            5.0
        )

        self.assertEqual(
            thresholds.angular_difference_deg,
            5.0
        )

        self.assertEqual(
            thresholds.relative_width_difference,
            0.10
        )

        self.assertEqual(
            thresholds.relative_height_difference,
            0.10
        )

    def test_exact_duplicate(self):

        grasp = make_grasp()

        result = classify_grasp_pair(
            grasp,
            grasp
        )

        self.assertEqual(
            result["classification"],
            "exact_duplicate"
        )

        self.assertTrue(result["is_duplicate"])

    def test_parallel_jaw_exact_duplicate(self):

        grasp_a = make_grasp(angle=-90)
        grasp_b = make_grasp(angle=90)

        result = classify_grasp_pair(
            grasp_a,
            grasp_b
        )

        self.assertEqual(
            result["classification"],
            "exact_duplicate"
        )

    def test_near_duplicate(self):

        grasp_a = make_grasp()

        grasp_b = make_grasp(
            x=282,
            y=261,
            angle=32,
            width=41,
            height=20
        )

        result = classify_grasp_pair(
            grasp_a,
            grasp_b
        )

        self.assertEqual(
            result["classification"],
            "near_duplicate"
        )

        self.assertTrue(result["is_duplicate"])

    def test_distinct_grasps(self):

        grasp_a = make_grasp()

        grasp_b = make_grasp(
            x=350,
            y=310,
            angle=75,
            width=55,
            height=25
        )

        result = classify_grasp_pair(
            grasp_a,
            grasp_b
        )

        self.assertEqual(
            result["classification"],
            "distinct"
        )

        self.assertFalse(result["is_duplicate"])

    def test_center_threshold_exceeded(self):

        result = classify_grasp_pair(
            make_grasp(),
            make_grasp(x=286)
        )

        self.assertFalse(result["is_duplicate"])

    def test_angle_threshold_exceeded(self):

        result = classify_grasp_pair(
            make_grasp(),
            make_grasp(angle=36)
        )

        self.assertFalse(result["is_duplicate"])

    def test_width_threshold_exceeded(self):

        result = classify_grasp_pair(
            make_grasp(),
            make_grasp(width=50)
        )

        self.assertFalse(result["is_duplicate"])

    def test_height_threshold_exceeded(self):

        result = classify_grasp_pair(
            make_grasp(),
            make_grasp(height=25)
        )

        self.assertFalse(result["is_duplicate"])

    def test_same_center_different_orientation(self):

        result = classify_grasp_pair(
            make_grasp(angle=0),
            make_grasp(angle=90)
        )

        self.assertFalse(result["is_duplicate"])

    def test_threshold_boundary(self):

        grasp_a = make_grasp(
            width=40,
            height=20
        )

        grasp_b = make_grasp(
            x=283,
            y=264,
            angle=35,
            width=36,
            height=18
        )

        result = classify_grasp_pair(
            grasp_a,
            grasp_b
        )

        self.assertEqual(
            result["classification"],
            "near_duplicate"
        )

    def test_custom_strict_thresholds(self):

        thresholds = DuplicateThresholds(
            center_distance_px=1.0
        )

        result = classify_grasp_pair(
            make_grasp(),
            make_grasp(x=282),
            thresholds
        )

        self.assertFalse(result["is_duplicate"])

    def test_custom_relaxed_thresholds(self):

        thresholds = DuplicateThresholds(
            center_distance_px=10.0
        )

        result = classify_grasp_pair(
            make_grasp(),
            make_grasp(x=288),
            thresholds
        )

        self.assertTrue(result["is_duplicate"])

    def test_zero_thresholds(self):

        thresholds = DuplicateThresholds(
            center_distance_px=0,
            angular_difference_deg=0,
            relative_width_difference=0,
            relative_height_difference=0
        )

        grasp = make_grasp()

        exact = classify_grasp_pair(
            grasp,
            grasp,
            thresholds
        )

        different = classify_grasp_pair(
            grasp,
            make_grasp(x=281),
            thresholds
        )

        self.assertTrue(exact["is_duplicate"])
        self.assertFalse(different["is_duplicate"])

    def test_classification_symmetry(self):

        grasp_a = make_grasp()
        grasp_b = make_grasp(x=282, angle=32)

        self.assertEqual(
            classify_grasp_pair(grasp_a, grasp_b),
            classify_grasp_pair(grasp_b, grasp_a)
        )

    def test_invalid_threshold_values(self):

        invalid_configs = [
            {"center_distance_px": -1},
            {"center_distance_px": float("nan")},
            {"center_distance_px": float("inf")},
            {"center_distance_px": True},
            {"angular_difference_deg": 91},
            {"angular_difference_deg": -1},
            {"relative_width_difference": 1.1},
            {"relative_height_difference": -0.1},
            {"relative_height_difference": "0.1"}
        ]

        for config in invalid_configs:

            with self.subTest(config=config):

                with self.assertRaises(ValueError):

                    DuplicateThresholds(**config)

    def test_invalid_threshold_structure(self):

        with self.assertRaises(ValueError):

            classify_grasp_pair(
                make_grasp(),
                make_grasp(),
                thresholds={}
            )

    def test_invalid_grasp(self):

        with self.assertRaises(ValueError):

            classify_grasp_pair(
                make_grasp(),
                make_grasp(width=-10)
            )

    def test_difference_preservation(self):

        result = classify_grasp_pair(
            make_grasp(),
            make_grasp(x=283, y=264)
        )

        self.assertEqual(
            result["differences"]["center_distance_px"],
            5
        )


if __name__ == "__main__":

    unittest.main()
