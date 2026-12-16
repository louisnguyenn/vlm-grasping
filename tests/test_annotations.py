import math

from pathlib import Path
from tempfile import TemporaryDirectory

from src.annotations import load_cornell_annotations


def expect_value_error(path, content):

    path.write_text(content, encoding="utf-8")

    try:
        load_cornell_annotations(path)

    except ValueError:
        return

    raise AssertionError(
        "Invalid annotation was accepted"
    )


def main():

    with TemporaryDirectory() as temp_dir:

        path = Path(temp_dir) / "annotations.txt"

        path.write_text(
            "350 255.284\n"
            "346 282\n"
            "371 286\n"
            "375 259.284\n"
            "\n"
            "326 257.73\n"
            "330 284\n"
            "354 280\n"
            "350 253.73\n",
            encoding="utf-8"
        )

        rectangles = load_cornell_annotations(path)

        assert len(rectangles) == 2

        assert all(
            len(rectangle) == 4
            for rectangle in rectangles
        )

        assert rectangles[0][0]["x"] == 350

        assert math.isclose(
            rectangles[0][0]["y"],
            255.284
        )

        print("Annotation loading tests passed.")

        # Incomplete rectangle

        expect_value_error(
            path,
            "10 20\n"
            "30 40\n"
            "50 60\n"
        )

        print("Incomplete rectangle rejection passed.")

        # Invalid coordinate pair

        expect_value_error(
            path,
            "10 20 30\n"
        )

        print("Coordinate format rejection passed.")

        # Invalid numeric value

        expect_value_error(
            path,
            "abc 20\n"
        )

        print("Numeric validation tests passed.")

        # Non-finite coordinates

        expect_value_error(
            path,
            "nan 20\n"
        )

        expect_value_error(
            path,
            "10 inf\n"
        )

        print("Non-finite coordinate rejection passed.")

        # Empty annotation

        expect_value_error(path, "")

        print("Empty annotation rejection passed.")

        # Missing file

        try:
            load_cornell_annotations(
                Path(temp_dir) / "missing.txt"
            )

        except FileNotFoundError:
            print("Missing annotation rejection passed.")

        else:
            raise AssertionError(
                "Missing annotation was accepted"
            )

    # Test actual Cornell annotation

    path = Path(
        "data/cornell/04/pcd0401cpos.txt"
    )

    rectangles = load_cornell_annotations(path)

    print("\nActual Cornell annotation:")
    print(f"Image ID: pcd0401")
    print(f"Positive rectangles: {len(rectangles)}")
    print(f"First rectangle: {rectangles[0]}")

    print("\nAll annotation tests passed.")


if __name__ == "__main__":
    main()
