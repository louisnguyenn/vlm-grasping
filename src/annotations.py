import math

from pathlib import Path


def load_cornell_annotations(annotation_path):
    """Load Cornell grasp rectangles from an annotation file."""

    path = Path(annotation_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    points = []

    with path.open(encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            values = line.split()

            if len(values) != 2:
                raise ValueError(
                    f"Invalid coordinate pair at line "
                    f"{line_number}: {line}"
                )

            try:
                x, y = map(float, values)

            except ValueError as error:
                raise ValueError(
                    f"Invalid numeric coordinate at "
                    f"line {line_number}"
                ) from error

            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError(
                    f"Non-finite coordinate at "
                    f"line {line_number}"
                )

            points.append({
                "x": x,
                "y": y
            })

    if not points:
        raise ValueError("Annotation file is empty")

    if len(points) % 4 != 0:
        raise ValueError(
            "Annotation file contains an incomplete "
            "grasp rectangle"
        )

    rectangles = [
        points[index:index + 4]
        for index in range(0, len(points), 4)
    ]

    return rectangles
