import math

from src.geometry import (
    validate_corners,
    corners_to_grasp,
    grasp_to_corners,
    angular_error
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


def expect_invalid(corners):

    try:

        validate_corners(
            corners,
            IMAGE_WIDTH,
            IMAGE_HEIGHT
        )

    except ValueError:

        return

    raise AssertionError(
        "Invalid rectangle was accepted"
    )


def main():

    # Test 1: Axis-aligned rectangle

    corners = [
        {"x": 100, "y": 100},
        {"x": 100, "y": 120},
        {"x": 140, "y": 120},
        {"x": 140, "y": 100}
    ]

    grasp = corners_to_grasp(
        corners,
        IMAGE_WIDTH,
        IMAGE_HEIGHT
    )

    assert_close(grasp["x"], 120)
    assert_close(grasp["y"], 110)
    assert_close(grasp["width_px"], 40)
    assert_close(grasp["height_px"], 20)
    assert_close(grasp["angle_deg"], 0)

    print("Axis-aligned rectangle tests passed.")

    # Test 2: Rotated rectangle

    original = {
        "x": 320.0,
        "y": 240.0,
        "angle_deg": 45.0,
        "width_px": 80.0,
        "height_px": 30.0
    }

    rotated = grasp_to_corners(original)

    reconstructed = corners_to_grasp(
        rotated,
        IMAGE_WIDTH,
        IMAGE_HEIGHT
    )

    for key in original:

        assert_close(
            reconstructed[key],
            original[key]
        )

    print("Rotated rectangle tests passed.")

    # Test 3: Round-trip conversion

    for angle in (-90, -60, -30, 0, 30, 60, 89):

        original["angle_deg"] = angle

        reconstructed = corners_to_grasp(
            grasp_to_corners(original),
            IMAGE_WIDTH,
            IMAGE_HEIGHT
        )

        for key in original:

            if key == "angle_deg":

                assert_close(
                    angular_error(
                        original[key],
                        reconstructed[key]
                    ),
                    0
                )

            else:

                assert_close(
                    reconstructed[key],
                    original[key]
                )

    print("Round-trip conversion tests passed.")

    # Test 4: Cornell ground-truth example

    cornell = [
        {"x": 350, "y": 255.284},
        {"x": 346, "y": 282},
        {"x": 371, "y": 286},
        {"x": 375, "y": 259.284}
    ]

    cornell_grasp = corners_to_grasp(
        cornell,
        IMAGE_WIDTH,
        IMAGE_HEIGHT
    )

    assert_close(cornell_grasp["x"], 360.5)
    assert_close(cornell_grasp["y"], 270.642)

    assert_close(
        cornell_grasp["width_px"],
        math.hypot(25, 4)
    )

    assert_close(
        cornell_grasp["height_px"],
        math.hypot(4, 26.716)
    )

    assert_close(
        cornell_grasp["angle_deg"],
        math.degrees(math.atan2(4, 25))
    )

    print("Cornell annotation conversion tests passed.")

    print("\nConverted Cornell grasp:")
    print(cornell_grasp)

    # Test 5: Approximate rectangle

    approximate = [
        {"x": 100, "y": 100},
        {"x": 101, "y": 121},
        {"x": 140, "y": 120},
        {"x": 139, "y": 100}
    ]

    validate_corners(
        approximate,
        IMAGE_WIDTH,
        IMAGE_HEIGHT
    )

    print("\nApproximate rectangle tests passed.")

    # Test 6: Duplicate corners

    expect_invalid([
        corners[0],
        corners[0],
        corners[2],
        corners[3]
    ])

    print("Duplicate corner rejection passed.")

    # Test 7: Out-of-bounds coordinates

    expect_invalid([
        {"x": -10, "y": 100},
        corners[1],
        corners[2],
        corners[3]
    ])

    print("Boundary validation tests passed.")

    # Test 8: Self-intersecting rectangle

    expect_invalid([
        corners[0],
        corners[2],
        corners[1],
        corners[3]
    ])

    print("Self-intersection rejection passed.")

    # Test 9: Degenerate polygon

    expect_invalid([
        {"x": 100, "y": 100},
        {"x": 120, "y": 100},
        {"x": 140, "y": 100},
        {"x": 160, "y": 100}
    ])

    print("Degenerate polygon rejection passed.")

    # Test 10: Invalid numeric coordinates

    expect_invalid([
        {"x": float("nan"), "y": 100},
        corners[1],
        corners[2],
        corners[3]
    ])

    expect_invalid([
        {"x": True, "y": 100},
        corners[1],
        corners[2],
        corners[3]
    ])

    print("Numeric validation tests passed.")

    # Test 11: Invalid rectangle geometry

    expect_invalid([
        {"x": 110, "y": 100},
        {"x": 80, "y": 150},
        {"x": 180, "y": 150},
        {"x": 140, "y": 100}
    ])

    print("Rectangle geometry rejection passed.")

    # Test 12: Angular symmetry

    assert_close(angular_error(89, -89), 2)
    assert_close(angular_error(90, -90), 0)
    assert_close(angular_error(0, 180), 0)
    assert_close(angular_error(10, 40), 30)
    assert_close(angular_error(0, 90), 90)

    print("Angular error tests passed.")

    print("\nAll geometry tests passed.")


if __name__ == "__main__":
    main()
