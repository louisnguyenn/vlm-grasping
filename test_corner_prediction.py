import json
import math

from src.prediction import (
    standardize_corner_prediction
)

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

def assert_close(actual, expected):

    assert math.isclose(
        actual,
        expected,
        rel_tol=1e-7,
        abs_tol=1e-7
    ), f"Expected {expected}, received {actual}"


def expect_invalid(response):

    try:

        standardize_corner_prediction(
            response,
            IMAGE_WIDTH,
            IMAGE_HEIGHT
        )

    except ValueError:

        return

    raise AssertionError(
        "Invalid prediction was accepted"
    )


def main():

    # Test 1: Valid four-corner prediction

    corners = [
        {"x": 280, "y": 260},
        {"x": 300, "y": 260},
        {"x": 300, "y": 290},
        {"x": 280, "y": 290}
    ]

    prediction = {
        "object": "spoon",
        "grasp": {
            "corners": corners
        }
    }

    response = json.dumps(prediction)

    result = standardize_corner_prediction(
        response,
        IMAGE_WIDTH,
        IMAGE_HEIGHT
    )

    grasp = result["grasp"]

    assert_close(grasp["x"], 290)
    assert_close(grasp["y"], 275)
    assert_close(grasp["angle_deg"], -90)
    assert_close(grasp["width_px"], 30)
    assert_close(grasp["height_px"], 20)

    assert result["object"] == "spoon"
    assert result["height_source"] == "derived"

    print("Valid corner prediction tests passed.")

    # Test 2: Original corner preservation

    assert result["corners"] == corners

    print("Original corner preservation tests passed.")

    # Test 3: Markdown JSON response

    fenced_response = (
        "```json\n"
        + response
        + "\n```"
    )

    fenced_result = standardize_corner_prediction(
        fenced_response,
        IMAGE_WIDTH,
        IMAGE_HEIGHT
    )

    assert fenced_result == result

    print("Markdown JSON parsing tests passed.")

    # Test 4: Optional fields

    minimal_prediction = {
        "grasp": {
            "corners": corners
        }
    }

    minimal_result = standardize_corner_prediction(
        json.dumps(minimal_prediction),
        IMAGE_WIDTH,
        IMAGE_HEIGHT
    )

    assert minimal_result["object"] is None
    assert minimal_result["reasoning"] is None

    print("Optional metadata tests passed.")

    # Test 5: Malformed JSON

    expect_invalid("Invalid JSON response")

    print("Malformed JSON rejection passed.")

    # Test 6: Incorrect response structure

    expect_invalid("[]")
    expect_invalid("null")
    expect_invalid("{}")

    expect_invalid(json.dumps({
        "grasp": None
    }))

    expect_invalid(json.dumps({
        "grasp": {}
    }))

    print("Response structure rejection passed.")

    # Test 7: Incorrect number of corners

    expect_invalid(json.dumps({
        "grasp": {
            "corners": corners[:3]
        }
    }))

    print("Corner count validation passed.")

    # Test 8: Out-of-bounds coordinates

    invalid_corners = [
        {"x": -10, "y": 260},
        *corners[1:]
    ]

    expect_invalid(json.dumps({
        "grasp": {
            "corners": invalid_corners
        }
    }))

    print("Boundary validation passed.")

    # Test 9: Self-intersecting geometry

    invalid_order = [
        corners[0],
        corners[2],
        corners[1],
        corners[3]
    ]

    expect_invalid(json.dumps({
        "grasp": {
            "corners": invalid_order
        }
    }))

    print("Invalid geometry rejection passed.")

    # Test 10: Non-finite coordinates

    invalid_numeric = [
        {"x": float("nan"), "y": 260},
        *corners[1:]
    ]

    expect_invalid(json.dumps({
        "grasp": {
            "corners": invalid_numeric
        }
    }))

    print("Numeric validation passed.")

    print("\nStandardized corner prediction:")

    print(json.dumps(result, indent=4))

    print("\nAll corner prediction tests passed.")


if __name__ == "__main__":
    main()
