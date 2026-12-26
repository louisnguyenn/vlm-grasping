import math
import unittest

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


if __name__ == "__main__":
    unittest.main()
    