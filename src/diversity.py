import math

from src.geometry import angular_error
from dataclasses import dataclass, asdict
from itertools import combinations
from statistics import mean


def validate_grasp_parameters(grasp):
    """Validate parameters required for grasp comparison."""

    if not isinstance(grasp, dict):
        raise ValueError("Grasp must be a dictionary")

    for key in (
        "x",
        "y",
        "angle_deg",
        "width_px",
        "height_px"
    ):

        value = grasp.get(key)

        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            raise ValueError(
                f"{key} must be numeric"
            )

        if not math.isfinite(value):
            raise ValueError(
                f"{key} must be finite"
            )

    if grasp["width_px"] <= 0:
        raise ValueError(
            "Grasp width must be positive"
        )

    if grasp["height_px"] <= 0:
        raise ValueError(
            "Grasp height must be positive"
        )


def center_distance(grasp_a, grasp_b):
    """Calculate Euclidean distance between grasp centres."""

    dx = grasp_b["x"] - grasp_a["x"]
    dy = grasp_b["y"] - grasp_a["y"]

    return math.hypot(dx, dy)


def relative_difference(value_a, value_b):
    """Calculate symmetric relative difference."""

    if (
        isinstance(value_a, bool)
        or isinstance(value_b, bool)
        or not isinstance(value_a, (int, float))
        or not isinstance(value_b, (int, float))
    ):
        raise ValueError(
            "Values must be numeric"
        )

    if not all(
        math.isfinite(value)
        for value in (value_a, value_b)
    ):
        raise ValueError(
            "Values must be finite"
        )

    if value_a <= 0 or value_b <= 0:
        raise ValueError(
            "Values must be positive"
        )

    return (
        abs(value_a - value_b)
        / max(value_a, value_b)
    )


def compare_grasps(grasp_a, grasp_b):
    """Calculate geometric differences between two grasps."""

    validate_grasp_parameters(grasp_a)
    validate_grasp_parameters(grasp_b)

    return {
        "center_distance_px": center_distance(
            grasp_a,
            grasp_b
        ),

        "angular_difference_deg": angular_error(
            grasp_a["angle_deg"],
            grasp_b["angle_deg"]
        ),

        "relative_width_difference": relative_difference(
            grasp_a["width_px"],
            grasp_b["width_px"]
        ),

        "relative_height_difference": relative_difference(
            grasp_a["height_px"],
            grasp_b["height_px"]
        )
    }

@dataclass(frozen=True)
class DuplicateThresholds:
    """Configurable thresholds for grasp duplicate detection."""

    center_distance_px: float = 5.0
    angular_difference_deg: float = 5.0
    relative_width_difference: float = 0.10
    relative_height_difference: float = 0.10

    def __post_init__(self):

        limits = {
            "center_distance_px": (
                self.center_distance_px,
                None
            ),
            "angular_difference_deg": (
                self.angular_difference_deg,
                90.0
            ),
            "relative_width_difference": (
                self.relative_width_difference,
                1.0
            ),
            "relative_height_difference": (
                self.relative_height_difference,
                1.0
            )
        }

        for name, (value, upper_limit) in limits.items():

            if isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise ValueError(
                    f"{name} must be numeric"
                )

            if not math.isfinite(value):
                raise ValueError(
                    f"{name} must be finite"
                )

            if value < 0:
                raise ValueError(
                    f"{name} must be non-negative"
                )

            if upper_limit is not None:

                if value > upper_limit:

                    raise ValueError(
                        f"{name} exceeds its upper limit"
                    )

def classify_grasp_pair(
    grasp_a,
    grasp_b,
    thresholds=None
):
    """Classify two grasps using geometric similarity."""

    if thresholds is None:

        thresholds = DuplicateThresholds()

    if not isinstance(thresholds, DuplicateThresholds):

        raise ValueError(
            "thresholds must be DuplicateThresholds"
        )

    differences = compare_grasps(
        grasp_a,
        grasp_b
    )

    exact_duplicate = all(
        math.isclose(
            value,
            0.0,
            rel_tol=0.0,
            abs_tol=1e-9
        )
        for value in differences.values()
    )

    if exact_duplicate:

        classification = "exact_duplicate"

    else:

        near_duplicate = all([
            differences["center_distance_px"]
            <= thresholds.center_distance_px,

            differences["angular_difference_deg"]
            <= thresholds.angular_difference_deg,

            differences["relative_width_difference"]
            <= thresholds.relative_width_difference,

            differences["relative_height_difference"]
            <= thresholds.relative_height_difference
        ])

        if near_duplicate:

            classification = "near_duplicate"

        else:

            classification = "distinct"

    return {
        "classification": classification,
        "is_duplicate": classification in (
            "exact_duplicate",
            "near_duplicate"
        ),
        "differences": differences
    }

def calculate_pairwise_comparisons(
    grasps,
    thresholds=None
):
    """Compare every unique pair of grasps."""

    if thresholds is None:
        thresholds = DuplicateThresholds()

    if not isinstance(thresholds, DuplicateThresholds):
        raise ValueError(
            "thresholds must be DuplicateThresholds"
        )

    for grasp in grasps:
        validate_grasp_parameters(grasp)

    comparisons = []

    indexed_grasps = enumerate(
        grasps,
        start=1
    )

    for first, second in combinations(
        indexed_grasps,
        2
    ):

        grasp_id_a, grasp_a = first
        grasp_id_b, grasp_b = second

        comparison = classify_grasp_pair(
            grasp_a,
            grasp_b,
            thresholds
        )

        comparisons.append({
            "grasp_id_a": grasp_id_a,
            "grasp_id_b": grasp_id_b,
            **comparison
        })

    return comparisons

def group_duplicate_grasps(
    grasps,
    thresholds=None
):
    """Group grasps using greedy representative selection."""

    if thresholds is None:
        thresholds = DuplicateThresholds()

    if not isinstance(thresholds, DuplicateThresholds):
        raise ValueError(
            "thresholds must be DuplicateThresholds"
        )

    groups = []

    for grasp_id, grasp in enumerate(
        grasps,
        start=1
    ):

        validate_grasp_parameters(grasp)

        matched_group = None

        for group in groups:

            comparison = classify_grasp_pair(
                group["representative_grasp"],
                grasp,
                thresholds
            )

            if comparison["is_duplicate"]:

                matched_group = group

                break

        if matched_group is None:

            groups.append({
                "representative_id": grasp_id,
                "representative_grasp": grasp,
                "member_ids": [grasp_id],
                "duplicates": []
            })

        else:

            matched_group["member_ids"].append(
                grasp_id
            )

            matched_group["duplicates"].append({
                "grasp_id": grasp_id,
                "classification": (
                    comparison["classification"]
                ),
                "differences": (
                    comparison["differences"]
                )
            })

    return groups

def analyze_grasp_diversity(
    grasps,
    thresholds=None
):
    """Calculate aggregate diversity metrics."""

    if thresholds is None:
        thresholds = DuplicateThresholds()

    if not isinstance(thresholds, DuplicateThresholds):
        raise ValueError(
            "thresholds must be DuplicateThresholds"
        )

    grasps = list(grasps)

    comparisons = calculate_pairwise_comparisons(
        grasps,
        thresholds
    )

    groups = group_duplicate_grasps(
        grasps,
        thresholds
    )

    grasp_count = len(grasps)

    unique_count = len(groups)

    duplicate_count = (
        grasp_count - unique_count
    )

    pairwise_count = len(comparisons)

    exact_duplicate_pairs = sum(
        comparison["classification"]
        == "exact_duplicate"
        for comparison in comparisons
    )

    near_duplicate_pairs = sum(
        comparison["classification"]
        == "near_duplicate"
        for comparison in comparisons
    )

    duplicate_pair_count = (
        exact_duplicate_pairs
        + near_duplicate_pairs
    )

    metric_names = (
        "center_distance_px",
        "angular_difference_deg",
        "relative_width_difference",
        "relative_height_difference"
    )

    mean_differences = {}

    for metric in metric_names:

        mean_differences[metric] = (
            mean(
                comparison["differences"][metric]
                for comparison in comparisons
            )
            if comparisons
            else None
        )

    return {
        "thresholds": asdict(thresholds),

        "valid_grasp_count": grasp_count,

        "unique_grasp_count": unique_count,

        "duplicate_grasp_count": duplicate_count,

        "duplicate_rate": (
            duplicate_count / grasp_count
            if grasp_count > 0
            else None
        ),

        "unique_grasp_rate": (
            unique_count / grasp_count
            if grasp_count > 0
            else None
        ),

        "pairwise_comparison_count": pairwise_count,

        "exact_duplicate_pair_count": (
            exact_duplicate_pairs
        ),

        "near_duplicate_pair_count": (
            near_duplicate_pairs
        ),

        "duplicate_pair_count": (
            duplicate_pair_count
        ),

        "duplicate_pair_rate": (
            duplicate_pair_count / pairwise_count
            if pairwise_count > 0
            else None
        ),

        "mean_pairwise_differences": (
            mean_differences
        ),

        "groups": groups,

        "pairwise_comparisons": comparisons
    }

def analyze_prediction_diversity(
    candidates,
    thresholds=None
):
    """Analyze valid candidates while preserving original grasp IDs."""

    valid_candidates = [
        candidate
        for candidate in candidates
        if candidate["valid"] is True
    ]

    grasps = [
        candidate["grasp"]
        for candidate in valid_candidates
    ]

    id_map = {
        local_id: candidate["grasp_id"]
        for local_id, candidate in enumerate(
            valid_candidates,
            start=1
        )
    }

    result = analyze_grasp_diversity(
        grasps,
        thresholds
    )

    for comparison in result["pairwise_comparisons"]:

        comparison["grasp_id_a"] = id_map[
            comparison["grasp_id_a"]
        ]

        comparison["grasp_id_b"] = id_map[
            comparison["grasp_id_b"]
        ]

    for group in result["groups"]:

        group["representative_id"] = id_map[
            group["representative_id"]
        ]

        group["member_ids"] = [
            id_map[local_id]
            for local_id in group["member_ids"]
        ]

        for duplicate in group["duplicates"]:

            duplicate["grasp_id"] = id_map[
                duplicate["grasp_id"]
            ]

    result["valid_grasp_ids"] = [
        candidate["grasp_id"]
        for candidate in valid_candidates
    ]

    return result
