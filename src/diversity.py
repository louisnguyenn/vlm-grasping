import math

from src.geometry import angular_error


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
