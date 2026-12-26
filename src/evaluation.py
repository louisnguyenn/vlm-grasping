import math
from statistics import mean

from src.geometry import (
    angular_error,
    corners_to_grasp
)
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

def calculate_ground_truth_angle(corners):
    """Calculate Cornell orientation in image coordinates."""

    corners_to_polygon(corners)

    first = corners[0]
    second = corners[1]

    dx = second["x"] - first["x"]
    dy = second["y"] - first["y"]

    angle = math.degrees(
        math.atan2(dy, dx)
    )

    return (angle + 90) % 180 - 90

def evaluate_grasp_pair(
    predicted_corners,
    predicted_angle,
    ground_truth_corners,
    iou_threshold=0.25,
    angle_threshold=30.0
):
    """Evaluate one predicted grasp against one annotation."""

    iou = calculate_iou(
        predicted_corners,
        ground_truth_corners
    )

    ground_truth_angle = calculate_ground_truth_angle(
        ground_truth_corners
    )

    angle_error = angular_error(
        predicted_angle,
        ground_truth_angle
    )

    success = (
        iou > iou_threshold
        and angle_error <= angle_threshold
    )

    return {
        "iou": iou,
        "predicted_angle_deg": predicted_angle,
        "ground_truth_angle_deg": ground_truth_angle,
        "angular_error_deg": angle_error,
        "success": success
    }

def evaluate_grasp(
    predicted_corners,
    predicted_angle,
    ground_truth_grasps,
    iou_threshold=0.25,
    angle_threshold=30.0
):
    """Evaluate a prediction against all positive annotations."""

    if not ground_truth_grasps:
        raise ValueError(
            "At least one ground-truth grasp is required"
        )

    comparisons = []

    for gt_id, ground_truth in enumerate(
        ground_truth_grasps,
        start=1
    ):

        comparison = evaluate_grasp_pair(
            predicted_corners=predicted_corners,
            predicted_angle=predicted_angle,
            ground_truth_corners=ground_truth,
            iou_threshold=iou_threshold,
            angle_threshold=angle_threshold
        )

        comparison["ground_truth_id"] = gt_id

        comparisons.append(comparison)

    best_overlap = max(
        comparisons,
        key=lambda item: item["iou"]
    )

    successful_matches = [
        item
        for item in comparisons
        if item["success"]
    ]

    best_successful_match = (
        max(
            successful_matches,
            key=lambda item: item["iou"]
        )
        if successful_matches
        else None
    )

    return {
        "success": bool(successful_matches),

        "best_iou": best_overlap["iou"],

        "best_iou_angular_error_deg":
            best_overlap["angular_error_deg"],

        "best_iou_ground_truth_id":
            best_overlap["ground_truth_id"],

        "best_successful_match":
            best_successful_match,

        "matched_ground_truth_ids": [
            item["ground_truth_id"]
            for item in successful_matches
        ],

        "comparisons": comparisons
    }

def evaluate_multi_grasp_prediction(
    record,
    ground_truth_grasps,
    iou_threshold=0.25,
    angle_threshold=30.0
):
    """Evaluate all valid candidates in a standardized record."""

    if not ground_truth_grasps:
        raise ValueError(
            "At least one ground-truth grasp is required"
        )

    requested_count = record["requested_grasp_count"]

    if requested_count < 1:
        raise ValueError(
            "Requested grasp count must be positive"
        )

    evaluations = []
    matched_ground_truth_ids = set()

    for candidate in record["grasps"]:

        if not candidate["valid"]:

            evaluations.append({
                "grasp_id": candidate["grasp_id"],
                "valid": False,
                "success": False,
                "evaluation": None
            })

            continue

        result = evaluate_grasp(
            predicted_corners=candidate["corners"],
            predicted_angle=candidate["grasp"]["angle_deg"],
            ground_truth_grasps=ground_truth_grasps,
            iou_threshold=iou_threshold,
            angle_threshold=angle_threshold
        )

        matched_ground_truth_ids.update(
            result["matched_ground_truth_ids"]
        )

        evaluations.append({
            "grasp_id": candidate["grasp_id"],
            "valid": True,
            "success": result["success"],
            "evaluation": result
        })

    valid_evaluations = [
        item
        for item in evaluations
        if item["valid"]
    ]

    successful_evaluations = [
        item
        for item in valid_evaluations
        if item["success"]
    ]

    valid_count = len(valid_evaluations)

    successful_count = len(
        successful_evaluations
    )

    ground_truth_count = len(
        ground_truth_grasps
    )

    matched_count = len(
        matched_ground_truth_ids
    )

    return {
        "requested_grasp_count": requested_count,

        "valid_grasp_count": valid_count,

        "successful_grasp_count": successful_count,

        "unsuccessful_valid_grasp_count":
            valid_count - successful_count,

        "grasp_precision": (
            successful_count / valid_count
            if valid_count
            else None
        ),

        "successful_grasp_yield":
            successful_count / requested_count,

        "image_success":
            successful_count > 0,

        "top_1_success": any(
            item["grasp_id"] == 1
            and item["success"]
            for item in evaluations
        ),

        "ground_truth_count":
            ground_truth_count,

        "matched_ground_truth_count":
            matched_count,

        "matched_ground_truth_ids":
            sorted(matched_ground_truth_ids),

        "annotation_coverage":
            matched_count / ground_truth_count,

        "mean_best_iou": (
            mean(
                item["evaluation"]["best_iou"]
                for item in valid_evaluations
            )
            if valid_count
            else None
        ),

        "mean_angular_error_deg": (
            mean(
                item["evaluation"][
                    "best_iou_angular_error_deg"
                ]
                for item in valid_evaluations
            )
            if valid_count
            else None
        ),

        "thresholds": {
            "iou": iou_threshold,
            "angle_deg": angle_threshold
        },

        "grasps": evaluations
    }
