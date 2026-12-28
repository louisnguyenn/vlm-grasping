import json

from src.annotations import (
    load_cornell_annotations
)

from src.geometry import grasp_to_corners

from src.prediction import (
    standardize_prediction,
    standardize_multi_grasp_prediction
)

from src.evaluation import (
    evaluate_multi_grasp_prediction
)


IOU_THRESHOLD = 0.25
ANGLE_THRESHOLD_DEG = 30.0

ANGLE_TOLERANCE_DEG = 15.0
LENGTH_TOLERANCE = 0.20


def empty_prediction(requested_grasp_count):
    """Create a record containing no returned grasps."""

    return standardize_multi_grasp_prediction(
        raw_response=json.dumps({"grasps": []}),
        image_width=1,
        image_height=1,
        requested_grasp_count=requested_grasp_count
    )


def process_prediction(
    raw_response,
    prompt_id,
    output_format,
    image_width,
    image_height,
    requested_grasp_count
):
    """Convert supported outputs to a common record."""

    if output_format == "four_corners":

        if requested_grasp_count == 1:

            # Preserve the original single-grasp schema
            # in the actual prompt and raw response.
            from src.parser import parse_response

            parsed = parse_response(raw_response)

            if (
                not isinstance(parsed, dict)
                or "grasp" not in parsed
            ):
                raise ValueError(
                    "Expected a single grasp object"
                )

            normalized_response = json.dumps({
                "object": parsed.get("object"),
                "grasps": [parsed["grasp"]]
            })

        else:

            normalized_response = raw_response

        prediction = (
            standardize_multi_grasp_prediction(
                raw_response=normalized_response,
                image_width=image_width,
                image_height=image_height,
                requested_grasp_count=(
                    requested_grasp_count
                ),
                angle_tolerance_deg=(
                    ANGLE_TOLERANCE_DEG
                ),
                length_tolerance=LENGTH_TOLERANCE
            )
        )

        # Preserve convenient single-grasp geometry.
        if (
            requested_grasp_count == 1
            and prediction["valid_grasp_count"] == 1
        ):

            candidate = prediction["grasps"][0]

            prediction["grasp"] = candidate["grasp"]
            prediction["corners"] = candidate["corners"]
            prediction["height_source"] = "derived"

        return prediction

    if output_format == "unstructured":
        raise ValueError(
            "Unstructured outputs cannot be evaluated"
        )

    # Backward compatibility for P2–P4.
    legacy = standardize_prediction(
        raw_response=raw_response,
        prompt_id=prompt_id,
        image_width=image_width,
        image_height=image_height
    )

    corners = (
        legacy.get("corners")
        or grasp_to_corners(legacy["grasp"])
    )

    normalized_response = json.dumps({
        "object": legacy.get("object"),
        "grasps": [
            {"corners": corners}
        ]
    })

    prediction = (
        standardize_multi_grasp_prediction(
            raw_response=normalized_response,
            image_width=image_width,
            image_height=image_height,
            requested_grasp_count=1,
            angle_tolerance_deg=ANGLE_TOLERANCE_DEG,
            length_tolerance=LENGTH_TOLERANCE
        )
    )

    prediction.update({
        "grasp": legacy["grasp"],
        "corners": corners,
        "height_source": legacy.get("height_source"),
        "center_error_px": legacy.get("center_error_px"),
        "reasoning": legacy.get("reasoning")
    })

    return prediction


def evaluate_prediction(record, annotation_path):
    """Evaluate a standardized experimental record."""

    ground_truth = load_cornell_annotations(
        annotation_path
    )

    return evaluate_multi_grasp_prediction(
        record=record,
        ground_truth_grasps=ground_truth,
        iou_threshold=IOU_THRESHOLD,
        angle_threshold=ANGLE_THRESHOLD_DEG
    )
