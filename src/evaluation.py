import math

from shapely.geometry import Polygon


def corners_to_polygon(corners):
    """Convert four ordered grasp corners into a valid polygon."""

    if not isinstance(corners, (list, tuple)):
        raise ValueError("Corners must be a list or tuple")

    if len(corners) != 4:
        raise ValueError("Exactly four corners are required")

    coordinates = []

    for corner in corners:

        if not isinstance(corner, dict):
            raise ValueError("Each corner must be a dictionary")

        x = corner.get("x")
        y = corner.get("y")

        for value in (x, y):

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    "Corner coordinates must be finite numbers"
                )

        coordinates.append((x, y))

    if len(set(coordinates)) != 4:
        raise ValueError("Grasp corners must be distinct")

    polygon = Polygon(coordinates)

    if not polygon.is_valid:
        raise ValueError("Invalid grasp polygon")

    if polygon.area <= 0:
        raise ValueError("Polygon area must be positive")

    return polygon


def calculate_iou(predicted_corners, ground_truth_corners):
    """Calculate IoU between two grasp polygons."""

    predicted = corners_to_polygon(
        predicted_corners
    )

    ground_truth = corners_to_polygon(
        ground_truth_corners
    )

    intersection_area = predicted.intersection(
        ground_truth
    ).area

    union_area = predicted.union(
        ground_truth
    ).area

    if union_area <= 0:
        raise ValueError("Union area must be positive")

    return intersection_area / union_area
