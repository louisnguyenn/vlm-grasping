import unittest

from src.diversity import (
    DuplicateThresholds,
    calculate_pairwise_comparisons,
    group_duplicate_grasps,
    analyze_grasp_diversity
)


def make_grasp(
    x=100,
    y=100,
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


class TestDiversityAnalysis(unittest.TestCase):

    def test_empty_grasps(self):

        result = analyze_grasp_diversity([])

        self.assertEqual(
            result["valid_grasp_count"], 0
        )

        self.assertEqual(
            result["unique_grasp_count"], 0
        )

        self.assertIsNone(result["duplicate_rate"])
        self.assertIsNone(result["unique_grasp_rate"])
        self.assertIsNone(result["duplicate_pair_rate"])

    def test_single_grasp(self):

        result = analyze_grasp_diversity([
            make_grasp()
        ])

        self.assertEqual(
            result["unique_grasp_count"], 1
        )

        self.assertEqual(
            result["duplicate_grasp_count"], 0
        )

        self.assertEqual(
            result["duplicate_rate"], 0
        )

        self.assertEqual(
            result["pairwise_comparison_count"], 0
        )

        self.assertIsNone(
            result["duplicate_pair_rate"]
        )

        for value in result[
            "mean_pairwise_differences"
        ].values():

            self.assertIsNone(value)

    def test_all_distinct(self):

        result = analyze_grasp_diversity([
            make_grasp(x=100),
            make_grasp(x=200),
            make_grasp(x=300)
        ])

        self.assertEqual(
            result["unique_grasp_count"], 3
        )

        self.assertEqual(
            result["duplicate_grasp_count"], 0
        )

        self.assertEqual(
            result["duplicate_rate"], 0
        )

        self.assertEqual(
            result["unique_grasp_rate"], 1
        )

    def test_all_identical(self):

        result = analyze_grasp_diversity([
            make_grasp(),
            make_grasp(),
            make_grasp()
        ])

        self.assertEqual(
            result["unique_grasp_count"], 1
        )

        self.assertEqual(
            result["duplicate_grasp_count"], 2
        )

        self.assertAlmostEqual(
            result["duplicate_rate"], 2 / 3
        )

        self.assertEqual(
            result["exact_duplicate_pair_count"], 3
        )

        self.assertEqual(
            result["duplicate_pair_rate"], 1
        )

    def test_mixed_grasps(self):

        result = analyze_grasp_diversity([
            make_grasp(x=100),
            make_grasp(x=100),
            make_grasp(x=102),
            make_grasp(x=200),
            make_grasp(x=300)
        ])

        self.assertEqual(
            result["unique_grasp_count"], 3
        )

        self.assertEqual(
            result["duplicate_grasp_count"], 2
        )

        self.assertAlmostEqual(
            result["duplicate_rate"], 0.4
        )

        self.assertEqual(
            result["duplicate_pair_count"], 3
        )

        self.assertAlmostEqual(
            result["duplicate_pair_rate"], 0.3
        )

    def test_pairwise_comparison_count(self):

        for n in range(1, 11):

            with self.subTest(grasp_count=n):

                grasps = [
                    make_grasp(x=10 * i)
                    for i in range(n)
                ]

                comparisons = (
                    calculate_pairwise_comparisons(
                        grasps
                    )
                )

                expected = n * (n - 1) // 2

                self.assertEqual(
                    len(comparisons),
                    expected
                )

    def test_pairwise_ids(self):

        comparisons = (
            calculate_pairwise_comparisons([
                make_grasp(),
                make_grasp(),
                make_grasp()
            ])
        )

        pairs = [
            (
                comparison["grasp_id_a"],
                comparison["grasp_id_b"]
            )
            for comparison in comparisons
        ]

        self.assertEqual(
            pairs,
            [(1, 2), (1, 3), (2, 3)]
        )

    def test_mean_center_distance(self):

        result = analyze_grasp_diversity([
            make_grasp(x=100),
            make_grasp(x=110),
            make_grasp(x=130)
        ])

        self.assertAlmostEqual(
            result[
                "mean_pairwise_differences"
            ]["center_distance_px"],
            (10 + 30 + 20) / 3
        )

    def test_mean_angular_difference(self):

        result = analyze_grasp_diversity([
            make_grasp(angle=0),
            make_grasp(angle=30),
            make_grasp(angle=60)
        ])

        self.assertAlmostEqual(
            result[
                "mean_pairwise_differences"
            ]["angular_difference_deg"],
            40
        )

    def test_mean_relative_dimensions(self):

        result = analyze_grasp_diversity([
            make_grasp(width=40, height=20),
            make_grasp(width=50, height=25)
        ])

        differences = result[
            "mean_pairwise_differences"
        ]

        self.assertAlmostEqual(
            differences["relative_width_difference"],
            0.2
        )

        self.assertAlmostEqual(
            differences["relative_height_difference"],
            0.2
        )

    def test_nontransitive_duplicates(self):

        result = analyze_grasp_diversity([
            make_grasp(x=100),
            make_grasp(x=104),
            make_grasp(x=108)
        ])

        self.assertEqual(
            result["unique_grasp_count"], 2
        )

        self.assertEqual(
            result["duplicate_grasp_count"], 1
        )

        self.assertEqual(
            result["duplicate_pair_count"], 2
        )

    def test_prediction_order_effect(self):

        original = [
            make_grasp(x=100),
            make_grasp(x=104),
            make_grasp(x=108)
        ]

        reordered = [
            original[1],
            original[0],
            original[2]
        ]

        first = analyze_grasp_diversity(original)
        second = analyze_grasp_diversity(reordered)

        self.assertEqual(
            first["unique_grasp_count"], 2
        )

        self.assertEqual(
            second["unique_grasp_count"], 1
        )

        self.assertEqual(
            first["duplicate_pair_count"],
            second["duplicate_pair_count"]
        )

    def test_group_membership(self):

        groups = group_duplicate_grasps([
            make_grasp(x=100),
            make_grasp(x=102),
            make_grasp(x=200)
        ])

        self.assertEqual(
            groups[0]["member_ids"],
            [1, 2]
        )

        self.assertEqual(
            groups[1]["member_ids"],
            [3]
        )

    def test_custom_thresholds(self):

        grasps = [
            make_grasp(x=100),
            make_grasp(x=104)
        ]

        default = analyze_grasp_diversity(
            grasps
        )

        strict = analyze_grasp_diversity(
            grasps,
            DuplicateThresholds(
                center_distance_px=2
            )
        )

        self.assertEqual(
            default["unique_grasp_count"], 1
        )

        self.assertEqual(
            strict["unique_grasp_count"], 2
        )

    def test_threshold_metadata(self):

        result = analyze_grasp_diversity(
            [make_grasp()],
            DuplicateThresholds(
                center_distance_px=3
            )
        )

        self.assertEqual(
            result["thresholds"][
                "center_distance_px"
            ],
            3
        )

    def test_invalid_grasp(self):

        with self.assertRaises(ValueError):

            analyze_grasp_diversity([
                make_grasp(width=-10)
            ])

    def test_invalid_thresholds(self):

        with self.assertRaises(ValueError):

            analyze_grasp_diversity(
                [],
                thresholds={}
            )

    def test_input_preservation(self):

        grasps = [
            make_grasp(x=100),
            make_grasp(x=102)
        ]

        original = [
            grasp.copy()
            for grasp in grasps
        ]

        analyze_grasp_diversity(grasps)

        self.assertEqual(
            grasps,
            original
        )


if __name__ == "__main__":

    unittest.main()
