import math

from src.parser import (
    parse_response,
    validate_prediction,
    extract_corners,
    extract_grasps
)

from src.prompts import validate_grasp_count
from src.diversity import analyze_prediction_diversity

from src.geometry import (
    normalized_to_pixel,
    calculate_grasp,
    corners_to_grasp
)

DEFAULT_GRASP_HEIGHT = 25.0


def validate_number(value, name):

    if isinstance(value, bool) or not isinstance(
        value, (int, float)
    ):
        raise ValueError(f"{name} must be numeric")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")

    return float(value)


def validate_grasp(grasp, image_width, image_height):

    for key in (
        "x",
        "y",
        "angle_deg",
        "width_px",
        "height_px"
    ):
        grasp[key] = validate_number(grasp[key], key)

    if not 0 <= grasp["x"] < image_width:
        raise ValueError("Grasp X is out of bounds")

    if not 0 <= grasp["y"] < image_height:
        raise ValueError("Grasp Y is out of bounds")

    if not -90 <= grasp["angle_deg"] <= 90:
        raise ValueError("Grasp angle is out of bounds")

    if grasp["width_px"] <= 0:
        raise ValueError("Grasp width must be positive")

    if grasp["height_px"] <= 0:
        raise ValueError("Grasp height must be positive")

    # Normalize parallel-jaw orientation
    grasp["angle_deg"] = (
        (grasp["angle_deg"] + 90) % 180 - 90
    )

    return grasp


def standardize_prediction(
    raw_response,
    prompt_id,
    image_width,
    image_height
):

    prompt_id = prompt_id.upper()

    if prompt_id == "P1":
        raise ValueError(
            "P1 requires separate unstructured output analysis"
        )

    prediction = parse_response(raw_response)

    source = prediction["grasp"]

    height_source = "predicted"
    center_error = None

    # P2: Direct pixel geometry
    if prompt_id == "P2":

        grasp = {
            "x": source["x"],
            "y": source["y"],
            "angle_deg": source["angle_deg"],
            "width_px": source["width_px"],
            "height_px": source["height_px"]
        }

    # P3: Normalized direct geometry
    elif prompt_id == "P3":

        for key in (
            "x_norm",
            "y_norm",
            "width_norm",
            "height_norm"
        ):
            value = validate_number(source[key], key)

            if not 0 <= value <= 1000:
                raise ValueError(
                    f"{key} is out of bounds"
                )

        grasp = {
            "x": source["x_norm"] / 1000 * image_width,
            "y": source["y_norm"] / 1000 * image_height,
            "angle_deg": source["angle_deg"],
            "width_px": (
                source["width_norm"] / 1000 * image_width
            ),
            "height_px": (
                source["height_norm"] / 1000 * image_width
            )
        }

    # P4: Normalized contact points
    elif prompt_id == "P4":

        validate_prediction(prediction)

        contact_1 = normalized_to_pixel(
            source["contact_1"],
            image_width,
            image_height
        )

        contact_2 = normalized_to_pixel(
            source["contact_2"],
            image_width,
            image_height
        )

        predicted_center = normalized_to_pixel(
            source["center"],
            image_width,
            image_height
        )

        grasp = calculate_grasp(
            contact_1,
            contact_2
        )

        grasp["height_px"] = DEFAULT_GRASP_HEIGHT

        height_source = "fixed"

        center_error = math.hypot(
            predicted_center["x"] - grasp["x"],
            predicted_center["y"] - grasp["y"]
        )

    else:
        raise ValueError(
            f"Unknown prompt strategy: {prompt_id}"
        )

    grasp = validate_grasp(
        grasp,
        image_width,
        image_height
    )

    return {
        "object": prediction.get("object"),
        "grasp": grasp,
        "height_source": height_source,
        "center_error_px": center_error,
        "reasoning": prediction.get("reasoning")
    }

def standardize_corner_data(
    prediction,
    image_width,
    image_height,
    angle_tolerance_deg=15.0,
    length_tolerance=0.20
):
    """Standardize an already parsed corner prediction."""

    corners = extract_corners(prediction)

    grasp = corners_to_grasp(
        corners=corners,
        image_width=image_width,
        image_height=image_height,
        angle_tolerance_deg=angle_tolerance_deg,
        length_tolerance=length_tolerance
    )

    grasp = validate_grasp(
        grasp,
        image_width,
        image_height
    )

    return {
        "object": prediction.get("object"),
        "grasp": grasp,
        "corners": corners,
        "height_source": "derived",
        "center_error_px": None,
        "reasoning": prediction.get("reasoning")
    }


def standardize_corner_prediction(
    raw_response,
    image_width,
    image_height,
    angle_tolerance_deg=15.0,
    length_tolerance=0.20
):
    """Standardize a four-corner VLM grasp prediction."""

    prediction = parse_response(raw_response)

    return standardize_corner_data(
        prediction=prediction,
        image_width=image_width,
        image_height=image_height,
        angle_tolerance_deg=angle_tolerance_deg,
        length_tolerance=length_tolerance
    )


def standardize_multi_grasp_prediction(
    raw_response,
    image_width,
    image_height,
    requested_grasp_count,
    angle_tolerance_deg=15.0,
    length_tolerance=0.20,
    duplicate_thresholds=None
):
    """Parse and independently validate multiple grasps."""

    requested_grasp_count = validate_grasp_count(
        requested_grasp_count
    )

    if image_width <= 0 or image_height <= 0:
        raise ValueError("Invalid image dimensions")

    if not 0 <= angle_tolerance_deg < 90:
        raise ValueError("Invalid angle tolerance")

    if not 0 <= length_tolerance < 1:
        raise ValueError("Invalid length tolerance")

    prediction = parse_response(raw_response)

    candidates = extract_grasps(prediction)

    results = []

    for grasp_id, candidate in enumerate(
        candidates,
        start=1
    ):

        result = {
            "grasp_id": grasp_id,
            "valid": False,
            "grasp": None,
            "corners": None,
            "raw_candidate": candidate,
            "error": None
        }

        try:

            candidate_prediction = {
                "object": prediction.get("object"),
                "grasp": candidate
            }

            standardized = standardize_corner_data(
                prediction=candidate_prediction,
                image_width=image_width,
                image_height=image_height,
                angle_tolerance_deg=angle_tolerance_deg,
                length_tolerance=length_tolerance
            )

            result["valid"] = True

            result["grasp"] = standardized["grasp"]

            result["corners"] = standardized["corners"]

        except ValueError as error:

            result["error"] = str(error)

        results.append(result)

    returned_count = len(results)

    valid_count = sum(
        result["valid"]
        for result in results
    )

    invalid_count = returned_count - valid_count

    count_compliant = (
        returned_count == requested_grasp_count
    )

    if returned_count == 0:

        status = "empty_prediction"

    elif valid_count == 0:

        status = "invalid_prediction"

    elif valid_count < returned_count:

        status = "partially_valid"

    elif not count_compliant:

        status = "count_mismatch"

    else:

        status = "success"

    structural_validity = (
        valid_count / returned_count
        if returned_count > 0
        else None
    )

    diversity = analyze_prediction_diversity(results, duplicate_thresholds)

    # calculate grasp yield
    unique_grasp_yield = (
        diversity["unique_grasp_count"] / requested_grasp_count
    )

    return {
        "object": prediction.get("object"),
        "requested_grasp_count": requested_grasp_count,
        "returned_grasp_count": returned_count,
        "valid_grasp_count": valid_count,
        "invalid_grasp_count": invalid_count,
        "count_compliant": count_compliant,
        "missing_grasp_count": max(
            0,
            requested_grasp_count - returned_count
        ),
        "excess_grasp_count": max(
            0,
            returned_count - requested_grasp_count
        ),
        "structural_validity": structural_validity,
        "valid_grasp_yield": (
            valid_count / requested_grasp_count
        ),
        "unique_grasp_yield": unique_grasp_yield,
        "diversity": diversity,
        "status": status,
        "grasps": results
    }
