import math
import unittest
import json

from src.evaluation import (
    calculate_ground_truth_angle,
    evaluate_grasp_pair,
    evaluate_grasp,
    evaluate_multi_grasp_prediction
)

from src.prediction import (
    standardize_multi_grasp_prediction
)

from src.evaluation import (
    corners_to_polygon,
    calculate_iou
)


def make_rectangle(x, y, width, height):

    return [
        {"x": x, "y": y},
        {"x": x + width, "y": y},
        {"x": x + width, "y": y + height},
        {"x": x, "y": y + height}
    ]


class TestGraspIoU(unittest.TestCase):

    def test_polygon_area(self):

        corners = make_rectangle(10, 10, 30, 20)

        self.assertAlmostEqual(
            corners_to_polygon(corners).area,
            600.0
        )

    def test_identical_rectangles(self):

        corners = make_rectangle(0, 0, 20, 20)

        self.assertAlmostEqual(
            calculate_iou(corners, corners),
            1.0
        )

    def test_no_overlap(self):

        first = make_rectangle(0, 0, 20, 20)
        second = make_rectangle(30, 0, 20, 20)

        self.assertAlmostEqual(
            calculate_iou(first, second),
            0.0
        )

    def test_partial_overlap(self):

        first = make_rectangle(0, 0, 20, 20)
        second = make_rectangle(10, 0, 20, 20)

        self.assertAlmostEqual(
            calculate_iou(first, second),
            1 / 3
        )

    def test_containment(self):

        first = make_rectangle(0, 0, 20, 20)
        second = make_rectangle(5, 5, 10, 10)

        self.assertAlmostEqual(
            calculate_iou(first, second),
            0.25
        )

    def test_rotated_overlap(self):

        square = make_rectangle(-10, -10, 20, 20)

        radius = 10 * math.sqrt(2)

        rotated = [
            {"x": 0, "y": -radius},
            {"x": radius, "y": 0},
            {"x": 0, "y": radius},
            {"x": -radius, "y": 0}
        ]

        expected = 1 / math.sqrt(2)

        self.assertAlmostEqual(
            calculate_iou(square, rotated),
            expected
        )

    def test_iou_symmetry(self):

        first = make_rectangle(0, 0, 20, 20)
        second = make_rectangle(5, 5, 30, 10)

        self.assertAlmostEqual(
            calculate_iou(first, second),
            calculate_iou(second, first)
        )

    def test_invalid_polygon(self):

        corners = [
            {"x": 0, "y": 0},
            {"x": 20, "y": 20},
            {"x": 0, "y": 20},
            {"x": 20, "y": 0}
        ]

        with self.assertRaises(ValueError):

            corners_to_polygon(corners)

class TestGraspAccuracy(unittest.TestCase):

    def setUp(self):

        self.gt = make_rectangle(
            100, 100, 40, 20
        )

    def test_ground_truth_orientation(self):

        self.assertAlmostEqual(
            calculate_ground_truth_angle(self.gt),
            0.0
        )

        rotated = [
            {"x": 100, "y": 100},
            {"x": 140, "y": 140},
            {"x": 120, "y": 160},
            {"x": 80, "y": 120}
        ]

        self.assertAlmostEqual(
            calculate_ground_truth_angle(rotated),
            45.0
        )

    def test_success_and_angular_symmetry(self):

        for angle in (0, 180, -180, 30):

            with self.subTest(angle=angle):

                result = evaluate_grasp_pair(
                    self.gt,
                    angle,
                    self.gt
                )

                self.assertTrue(
                    result["success"]
                )

                self.assertAlmostEqual(
                    result["iou"],
                    1.0
                )

    def test_orientation_failure(self):

        result = evaluate_grasp_pair(
            self.gt,
            90,
            self.gt
        )

        self.assertFalse(result["success"])

        self.assertAlmostEqual(
            result["iou"],
            1.0
        )

    def test_iou_failure(self):

        prediction = make_rectangle(
            300, 300, 40, 20
        )

        result = evaluate_grasp_pair(
            prediction,
            0,
            self.gt
        )

        self.assertFalse(result["success"])

        self.assertAlmostEqual(
            result["iou"],
            0.0
        )

    def test_same_annotation_matching(self):

        wrong_orientation = [
            self.gt[1],
            self.gt[2],
            self.gt[3],
            self.gt[0]
        ]

        correct_orientation = make_rectangle(
            110, 100, 40, 20
        )

        result = evaluate_grasp(
            self.gt,
            0,
            [
                wrong_orientation,
                correct_orientation
            ]
        )

        self.assertTrue(result["success"])

        self.assertEqual(
            result["best_iou_ground_truth_id"],
            1
        )

        self.assertEqual(
            result["matched_ground_truth_ids"],
            [2]
        )

        # Neither annotation satisfies both conditions.
        distant = make_rectangle(
            300, 300, 40, 20
        )

        result = evaluate_grasp(
            self.gt,
            0,
            [wrong_orientation, distant]
        )

        self.assertFalse(result["success"])

    def test_multiple_grasp_metrics(self):

        prediction = [
            self.gt[0],
            self.gt[3],
            self.gt[2],
            self.gt[1]
        ]

        invalid = make_rectangle(
            -20, 100, 40, 20
        )

        distant = make_rectangle(
            300, 300, 40, 20
        )

        record = standardize_multi_grasp_prediction(
            raw_response=json.dumps({
                "grasps": [
                    {"corners": prediction},
                    {"corners": invalid},
                    {"corners": prediction},
                    {"corners": distant}
                ]
            }),
            image_width=640,
            image_height=480,
            requested_grasp_count=4
        )

        result = evaluate_multi_grasp_prediction(
            record,
            [self.gt]
        )

        self.assertEqual(
            result["valid_grasp_count"],
            3
        )

        self.assertEqual(
            result["successful_grasp_count"],
            2
        )

        self.assertAlmostEqual(
            result["grasp_precision"],
            2 / 3
        )

        self.assertAlmostEqual(
            result["successful_grasp_yield"],
            0.5
        )

        self.assertAlmostEqual(
            result["annotation_coverage"],
            1.0
        )

        self.assertEqual(
            result["matched_ground_truth_count"],
            1
        )

        self.assertTrue(result["image_success"])
        self.assertTrue(result["top_1_success"])
        
if __name__ == "__main__":
    unittest.main()
