import math

# Perform deterministic geometric calculations

def normalized_to_pixel(point, image_width, image_height):
    """Convert normalized coordinates to image coordinates."""

    return {
        "x": point["x"] / 1000 * image_width,
        "y": point["y"] / 1000 * image_height
    }


def calculate_grasp(contact_1, contact_2):
    """Calculate grasp geometry from opposing contact points."""

    x1, y1 = contact_1["x"], contact_1["y"]
    x2, y2 = contact_2["x"], contact_2["y"]

    # Calculate grasp centre
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    # Calculate contact separation
    width = math.hypot(x2 - x1, y2 - y1)

    if width == 0:
        raise ValueError("Contact points must be distinct")

    # Calculate gripper closing angle
    angle = math.degrees(
        math.atan2(y2 - y1, x2 - x1)
    )

    # Normalize parallel-jaw angle to [-90, 90)
    angle = (angle + 90) % 180 - 90

    return {
        "x": center_x,
        "y": center_y,
        "angle_deg": angle,
        "width_px": width
    }


# Four-corner grasp geometry


def validate_corners(
    corners,
    image_width,
    image_height,
    angle_tolerance_deg=15.0,
    length_tolerance=0.20
):
    """Validate an approximately rectangular grasp."""

    if not isinstance(corners, (list, tuple)):
        raise ValueError("Corners must be a sequence")

    if len(corners) != 4:
        raise ValueError("Exactly four corners are required")

    if image_width <= 0 or image_height <= 0:
        raise ValueError("Invalid image dimensions")

    if not 0 <= angle_tolerance_deg < 90:
        raise ValueError("Invalid angle tolerance")

    if not 0 <= length_tolerance < 1:
        raise ValueError("Invalid length tolerance")

    points = []

    # Validate coordinate structure and bounds
    for index, point in enumerate(corners):

        if not isinstance(point, dict):
            raise ValueError(
                f"Corner {index + 1} must be a dictionary"
            )

        validated = {}

        for axis, limit in (
            ("x", image_width),
            ("y", image_height)
        ):

            value = point.get(axis)

            if isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise ValueError(
                    f"Corner {index + 1}: {axis} must be numeric"
                )

            if not math.isfinite(value):
                raise ValueError(
                    f"Corner {index + 1}: {axis} must be finite"
                )

            if not 0 <= value < limit:
                raise ValueError(
                    f"Corner {index + 1}: {axis} out of bounds"
                )

            validated[axis] = float(value)

        points.append(validated)

    # Reject duplicate vertices
    unique = {
        (point["x"], point["y"])
        for point in points
    }

    if len(unique) != 4:
        raise ValueError("Corners must be distinct")

    # Construct the four edge vectors
    edges = []

    for index in range(4):

        current = points[index]
        following = points[(index + 1) % 4]

        edges.append((
            following["x"] - current["x"],
            following["y"] - current["y"]
        ))

    lengths = [
        math.hypot(dx, dy)
        for dx, dy in edges
    ]

    if any(length <= 1e-6 for length in lengths):
        raise ValueError("Degenerate rectangle edge")

    # Check consistent winding and convexity
    cross_products = []

    for index in range(4):

        ax, ay = edges[index]
        bx, by = edges[(index + 1) % 4]

        cross_products.append(ax * by - ay * bx)

    if not (
        all(value > 0 for value in cross_products)
        or all(value < 0 for value in cross_products)
    ):
        raise ValueError(
            "Corners must form a convex ordered polygon"
        )

    # Check adjacent edge perpendicularity
    max_cosine = math.sin(
        math.radians(angle_tolerance_deg)
    )

    for index in range(4):

        ax, ay = edges[index]
        bx, by = edges[(index + 1) % 4]

        cosine = (
            (ax * bx + ay * by)
            / (lengths[index] * lengths[(index + 1) % 4])
        )

        if abs(cosine) > max_cosine + 1e-9:
            raise ValueError(
                "Adjacent edges are not approximately perpendicular"
            )

    # Check opposite edge parallelism
    min_parallel_cosine = math.cos(
        math.radians(angle_tolerance_deg)
    )

    for first, second in ((0, 2), (1, 3)):

        ax, ay = edges[first]
        bx, by = edges[second]

        cosine = (
            (ax * bx + ay * by)
            / (lengths[first] * lengths[second])
        )

        if cosine > -min_parallel_cosine + 1e-9:
            raise ValueError(
                "Opposite edges are not approximately parallel"
            )

        relative_error = (
            abs(lengths[first] - lengths[second])
            / max(lengths[first], lengths[second])
        )

        if relative_error > length_tolerance:
            raise ValueError(
                "Opposite edge lengths are inconsistent"
            )

    return points


def corners_to_grasp(
    corners,
    image_width,
    image_height,
    angle_tolerance_deg=15.0,
    length_tolerance=0.20
):
    """Convert ordered corners to standardized grasp geometry.

    Convention:
        P1-P2 and P3-P4 are opposing jaw edges.
        Width is the distance between jaw centers.
    """

    points = validate_corners(
        corners,
        image_width,
        image_height,
        angle_tolerance_deg,
        length_tolerance
    )

    p1, p2, p3, p4 = points

    contact_1 = {
        "x": (p1["x"] + p2["x"]) / 2,
        "y": (p1["y"] + p2["y"]) / 2
    }

    contact_2 = {
        "x": (p3["x"] + p4["x"]) / 2,
        "y": (p3["y"] + p4["y"]) / 2
    }

    # Reuse our existing contact-point geometry
    grasp = calculate_grasp(
        contact_1,
        contact_2
    )

    height_1 = math.hypot(
        p2["x"] - p1["x"],
        p2["y"] - p1["y"]
    )

    height_2 = math.hypot(
        p4["x"] - p3["x"],
        p4["y"] - p3["y"]
    )

    grasp["height_px"] = (
        height_1 + height_2
    ) / 2

    return grasp


def grasp_to_corners(grasp):
    """Convert standardized grasp geometry into four corners."""

    x = grasp["x"]
    y = grasp["y"]

    width = grasp["width_px"]
    height = grasp["height_px"]

    angle = math.radians(grasp["angle_deg"])

    if not all(math.isfinite(value) for value in (
        x, y, width, height, angle
    )):
        raise ValueError("Grasp parameters must be finite")

    if width <= 0 or height <= 0:
        raise ValueError("Grasp dimensions must be positive")

    cos_theta = math.cos(angle)
    sin_theta = math.sin(angle)

    local_corners = [
        (-width / 2, -height / 2),
        (-width / 2, height / 2),
        (width / 2, height / 2),
        (width / 2, -height / 2)
    ]

    corners = []

    for local_x, local_y in local_corners:

        corners.append({
            "x": (
                x
                + local_x * cos_theta
                - local_y * sin_theta
            ),

            "y": (
                y
                + local_x * sin_theta
                + local_y * cos_theta
            )
        })

    return corners


def angular_error(angle_1, angle_2):
    """Return orientation error for a symmetric parallel-jaw grasp."""

    if not all(math.isfinite(value) for value in (
        angle_1, angle_2
    )):
        raise ValueError("Angles must be finite")

    return abs(
        (angle_1 - angle_2 + 90) % 180 - 90
    )
