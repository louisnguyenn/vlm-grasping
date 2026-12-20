import math
import unittest

from src.diversity import (
    validate_grasp_parameters,
    center_distance,
    relative_difference,
    compare_grasps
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


class TestGraspDiversity(unittest.TestCase):

    def test_identical_centers(self):

        grasp_a = make_grasp()
        grasp_b = make_grasp()

        self.assertEqual(
            center_distance(grasp_a, grasp_b),
            0
        )

    def test_horizontal_distance(self):

        grasp_a = make_grasp(x=100, y=100)
        grasp_b = make_grasp(x=150, y=100)

        self.assertEqual(
            center_distance(grasp_a, grasp_b),
            50
        )

    def test_vertical_distance(self):

        grasp_a = make_grasp(x=100, y=100)
        grasp_b = make_grasp(x=100, y=150)

        self.assertEqual(
            center_distance(grasp_a, grasp_b),
            50
        )

    def test_diagonal_distance(self):

        grasp_a = make_grasp(x=100, y=100)
        grasp_b = make_grasp(x=103, y=104)

        self.assertEqual(
            center_distance(grasp_a, grasp_b),
            5
        )

    def test_identical_dimensions(self):

        self.assertEqual(
            relative_difference(40, 40),
            0
        )

    def test_relative_difference(self):

        self.assertAlmostEqual(
            relative_difference(40, 50),
            0.2
        )

    def test_relative_difference_symmetry(self):

        self.assertEqual(
            relative_difference(40, 50),
            relative_difference(50, 40)
        )

    def test_invalid_dimensions(self):

        for value in [
            0,
            -10,
            float("nan"),
            float("inf"),
            True,
            "40"
        ]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    relative_difference(value, 40)

    def test_identical_grasps(self):

        grasp = make_grasp()

        result = compare_grasps(grasp, grasp)

        self.assertEqual(
            result,
            {
                "center_distance_px": 0,
                "angular_difference_deg": 0,
                "relative_width_difference": 0,
                "relative_height_difference": 0
            }
        )

    def test_near_identical_grasps(self):

        grasp_a = make_grasp()

        grasp_b = make_grasp(
            x=282,
            y=261,
            angle=32,
            width=41,
            height=20
        )

        result = compare_grasps(grasp_a, grasp_b)

        self.assertAlmostEqual(
            result["center_distance_px"],
            math.sqrt(5)
        )

        self.assertAlmostEqual(
            result["angular_difference_deg"],
            2
        )

        self.assertAlmostEqual(
            result["relative_width_difference"],
            1 / 41
        )

        self.assertEqual(
            result["relative_height_difference"],
            0
        )

    def test_different_grasps(self):

        grasp_a = make_grasp()

        grasp_b = make_grasp(
            x=350,
            y=310,
            angle=75,
            width=55,
            height=25
        )

        result = compare_grasps(grasp_a, grasp_b)

        self.assertAlmostEqual(
            result["center_distance_px"],
            math.sqrt(7400)
        )

        self.assertAlmostEqual(
            result["angular_difference_deg"],
            45
        )

        self.assertAlmostEqual(
            result["relative_width_difference"],
            15 / 55
        )

        self.assertAlmostEqual(
            result["relative_height_difference"],
            0.2
        )

    def test_parallel_jaw_symmetry(self):

        grasp_a = make_grasp(angle=85)
        grasp_b = make_grasp(angle=-85)

        result = compare_grasps(grasp_a, grasp_b)

        self.assertEqual(
            result["angular_difference_deg"],
            10
        )

    def test_comparison_symmetry(self):

        grasp_a = make_grasp()

        grasp_b = make_grasp(
            x=300,
            y=290,
            angle=-45,
            width=50,
            height=30
        )

        self.assertEqual(
            compare_grasps(grasp_a, grasp_b),
            compare_grasps(grasp_b, grasp_a)
        )

    def test_missing_grasp_parameter(self):

        grasp = make_grasp()

        del grasp["width_px"]

        with self.assertRaises(ValueError):

            validate_grasp_parameters(grasp)

    def test_nonfinite_grasp_parameter(self):

        grasp = make_grasp(
            x=float("nan")
        )

        with self.assertRaises(ValueError):

            validate_grasp_parameters(grasp)

    def test_invalid_grasp_width(self):

        grasp = make_grasp(width=0)

        with self.assertRaises(ValueError):

            validate_grasp_parameters(grasp)

    def test_invalid_grasp_height(self):

        grasp = make_grasp(height=-10)

        with self.assertRaises(ValueError):

            validate_grasp_parameters(grasp)

    def test_invalid_grasp_structure(self):

        with self.assertRaises(ValueError):

            validate_grasp_parameters(None)


if __name__ == "__main__":

    unittest.main()
    