import math

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.patches import Polygon

from src.geometry import grasp_to_corners


GROUND_TRUTH_COLOR = "#22c55e"
PREDICTION_COLOR = "#3b82f6"
CENTER_COLOR = "#ef4444"
CLOSING_AXIS_COLOR = "#f59e0b"
DUPLICATE_COLOR = "#f97316"


def draw_grasp(
    ax,
    corners,
    color=PREDICTION_COLOR,
    linewidth=2.0,
    alpha=1.0,
    linestyle="-",
    show_jaws=True,
    show_center=True,
    show_closing_axis=True,
    label=None
):
    """Draw a four-corner grasp on a Matplotlib axes."""

    if len(corners) != 4:
        raise ValueError("Exactly four corners are required")

    points = np.array([
        [point["x"], point["y"]]
        for point in corners
    ], dtype=float)

    if not np.isfinite(points).all():
        raise ValueError("Coordinates must be finite")

    # Draw the complete grasp rectangle.

    polygon = Polygon(
        points,
        closed=True,
        fill=False,
        edgecolor=color,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=alpha,
        label=label
    )

    ax.add_patch(polygon)

    # Calculate the geometric center.

    center = points.mean(axis=0)

    # Calculate the midpoint of each opposing jaw.

    jaw_1 = (points[0] + points[1]) / 2
    jaw_2 = (points[2] + points[3]) / 2

    # Draw the opposing gripper jaws.

    if show_jaws:

        for first, second in ((0, 1), (2, 3)):

            ax.plot(
                points[[first, second], 0],
                points[[first, second], 1],
                color=color,
                linewidth=linewidth * 2,
                linestyle=linestyle,
                alpha=alpha,
                solid_capstyle="round"
            )

    # Draw the grasp center.

    if show_center:

        ax.scatter(
            center[0],
            center[1],
            color=CENTER_COLOR,
            s=20,
            alpha=alpha,
            zorder=5
        )

    # Draw the gripper closing axis.

    if show_closing_axis:

        ax.plot(
            [jaw_1[0], jaw_2[0]],
            [jaw_1[1], jaw_2[1]],
            color=CLOSING_AXIS_COLOR,
            linewidth=1.5,
            linestyle="--",
            alpha=alpha
        )

    return polygon


def draw_ground_truth(ax, rectangles):
    """Draw all positive ground-truth rectangles."""

    for index, corners in enumerate(rectangles):

        draw_grasp(
            ax=ax,
            corners=corners,
            color=GROUND_TRUTH_COLOR,
            linewidth=1.5,
            alpha=0.7,
            linestyle="--",
            show_jaws=False,
            show_center=False,
            show_closing_axis=False,
            label="Ground truth" if index == 0 else None
        )


def draw_prediction(ax, record):
    """Draw a valid standardized model prediction."""

    if record.get("valid") is not True:
        return False

    corners = record.get("corners")

    # Preserve the original predicted corners whenever
    # the model directly generated a rectangle.

    if corners is None:

        grasp = record.get("grasp")

        if grasp is None:
            return False

        corners = grasp_to_corners(grasp)

    draw_grasp(
        ax=ax,
        corners=corners,
        color=PREDICTION_COLOR,
        linewidth=2.0,
        label="VLM prediction"
    )

    return True


def prediction_title(record):
    """Keep structural validity independent of saved benchmark success."""
    accuracy = record.get("accuracy") or {}
    count = record.get("valid_grasp_count", accuracy.get("valid_grasp_count"))
    if count is not None:
        structure = f"{count} structurally valid"
    elif record.get("valid") is not None:
        structure = "Structurally valid" if record["valid"] else "Structurally invalid"
    else:
        structure = record.get("status") or "Validity N/A"

    outcome = {True: "match", False: "no match"}.get(accuracy.get("image_success"), "N/A")
    return f"{record.get('prompt_id', 'Unknown')} | {structure} | Benchmark: {outcome}"


def diagnostic_line(message):
    """Bound each displayed error, including unbroken model or API text."""
    line = " ".join(str(message).split())
    return line if len(line) <= 54 else line[:51] + "..."


def plot_prediction(
    ax,
    image,
    record,
    ground_truth=None,
    show_ground_truth=True
):
    """Display an image with a model prediction."""

    image = np.asarray(image)

    height, width = image.shape[:2]

    ax.imshow(
        image,
        origin="upper",
        extent=(0, width, height, 0)
    )

    if show_ground_truth and ground_truth:

        draw_ground_truth(
            ax,
            ground_truth
        )

    drawn = draw_prediction(
        ax,
        record
    )

    title_lines = [prediction_title(record)]

    latency = record.get("latency_sec")
    tokens = record.get("total_tokens")

    metadata = []

    if latency is not None:
        metadata.append(f"{latency:.2f} s")

    if tokens is not None:
        metadata.append(f"{tokens:,} tokens")

    if metadata:
        title_lines.append(" | ".join(metadata))

    ax.set_title(
        "\n".join(title_lines),
        fontsize=10
    )

    if not drawn:

        error = record.get("error")

        if not error:
            error = "No valid grasp available"

        ax.text(
            0.5,
            0.05,
            diagnostic_line(error),
            parse_math=False,
            fontfamily="monospace",
            clip_on=True,
            transform=ax.transAxes,
            horizontalalignment="center",
            verticalalignment="bottom",
            color="white",
            fontsize=8,
            bbox={
                "facecolor": "#b91c1c",
                "alpha": 0.85,
                "pad": 5
            }
        )

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)

    ax.set_aspect("equal")
    ax.set_axis_off()

    handles, labels = ax.get_legend_handles_labels()

    if handles:

        ax.legend(
            handles,
            labels,
            loc="upper right",
            fontsize=8
        )

    return ax

def draw_grasp_label(
    ax,
    corners,
    grasp_id,
    color=PREDICTION_COLOR,
    offset_px=8,
    label_text=None
):
    """Draw an identification label above a grasp."""

    points = np.array([
        [point["x"], point["y"]]
        for point in corners
    ], dtype=float)

    center_x = points[:, 0].mean()

    top_y = points[:, 1].min()

    label_x = center_x
    label_y = max(0, top_y - offset_px)

    if label_text is None:
        label_text = f"G{grasp_id}"

    text = ax.text(
        label_x,
        label_y,
        label_text,
        color="white",
        fontsize=8,
        fontweight="bold",
        horizontalalignment="center",
        verticalalignment="bottom",
        zorder=10,
        bbox={
            "facecolor": color,
            "edgecolor": "none",
            "alpha": 0.9,
            "pad": 2
        }
    )

    return text

def draw_multi_grasp_prediction(
    ax,
    record,
    show_labels=True,
    show_diversity=True
):
    """Draw all valid grasps with optional diversity styling."""

    drawn_ids = []

    legend_entries = set()

    candidates = record.get("grasps", [])

    styles = (
        build_grasp_style_lookup(record)
        if show_diversity
        else {}
    )

    for candidate in candidates:

        if candidate.get("valid") is not True:
            continue

        corners = candidate.get("corners")

        if corners is None:

            grasp = candidate.get("grasp")

            if grasp is None:
                continue

            corners = grasp_to_corners(grasp)

        grasp_id = candidate["grasp_id"]

        style = styles.get(grasp_id, {
            "classification": "unclassified",
            "color": PREDICTION_COLOR,
            "linestyle": "-",
            "representative_id": grasp_id,
            "member_ids": [grasp_id]
        })

        classification = style["classification"]

        legend_names = {
            "representative": "Unique representative",
            "near_duplicate": "Near duplicate",
            "exact_duplicate": "Exact duplicate",
            "unclassified": "VLM prediction"
        }

        legend_name = legend_names[classification]

        label = (
            legend_name
            if legend_name not in legend_entries
            else None
        )

        draw_grasp(
            ax=ax,
            corners=corners,
            color=style["color"],
            linewidth=2.0,
            linestyle=style["linestyle"],
            label=label
        )

        legend_entries.add(legend_name)

        if show_labels:

            if grasp_id == style["representative_id"]:

                label_text = ", ".join(
                    f"G{member_id}"
                    for member_id in style["member_ids"]
                )

                draw_grasp_label(
                    ax=ax,
                    corners=corners,
                    grasp_id=grasp_id,
                    color=style["color"],
                    label_text=label_text
                )

        drawn_ids.append(grasp_id)

    return drawn_ids

def plot_multi_grasp_prediction(
    ax,
    image,
    record,
    ground_truth=None,
    show_ground_truth=True,
    show_labels=True,
    show_diversity=True,
    show_metrics=False,
    show_invalid=False,
    max_errors=5
):
    """Display an image with multiple grasp predictions."""

    image = np.asarray(image)

    height, width = image.shape[:2]

    ax.imshow(
        image,
        origin="upper",
        extent=(0, width, height, 0)
    )

    if show_ground_truth and ground_truth:

        draw_ground_truth(
            ax,
            ground_truth
        )

    drawn_ids = draw_multi_grasp_prediction(
        ax=ax,
        record=record,
        show_labels=show_labels,
        show_diversity=show_diversity
    )

    ax.set_title(prediction_title(record), fontsize=10)

    # Draw experimental metrics
    if show_metrics:

        draw_metrics_summary(
            ax,
            record
        )

    # Draw individual validation errors
    invalid_artist = None

    if show_invalid:

        invalid_artist = draw_invalid_grasp_summary(
            ax,
            record,
            max_errors=max_errors
        )

    # Display a fallback message when no grasps are drawn
    if not drawn_ids and invalid_artist is None:

        ax.text(
            0.5,
            0.05,
            "No valid grasp available",
            transform=ax.transAxes,
            horizontalalignment="center",
            verticalalignment="bottom",
            color="white",
            fontsize=8,
            bbox={
                "facecolor": "#b91c1c",
                "alpha": 0.85,
                "pad": 5
            }
        )

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)

    ax.set_aspect("equal")
    ax.set_axis_off()

    handles, labels = (
        ax.get_legend_handles_labels()
    )

    if handles:

        ax.legend(
            handles,
            labels,
            loc="upper right",
            fontsize=8
        )

    return ax

def build_grasp_style_lookup(record):
    """Map original grasp IDs to diversity visualization styles."""

    styles = {}

    diversity = record.get("diversity") or {}

    for group in diversity.get("groups", []):

        representative_id = group["representative_id"]

        styles[representative_id] = {
            "classification": "representative",
            "color": PREDICTION_COLOR,
            "linestyle": "-",
            "representative_id": representative_id,
            "member_ids": group["member_ids"]
        }

        for duplicate in group["duplicates"]:

            grasp_id = duplicate["grasp_id"]

            classification = duplicate["classification"]

            linestyle = (
                ":"
                if classification == "exact_duplicate"
                else "--"
            )

            styles[grasp_id] = {
                "classification": classification,
                "color": DUPLICATE_COLOR,
                "linestyle": linestyle,
                "representative_id": representative_id,
                "member_ids": group["member_ids"]
            }

    return styles

# find prediction format (single or multi)
def detect_prediction_format(record):
    """Identify the visualization format of a prediction record."""

    if not isinstance(record, dict):
        raise ValueError(
            "Prediction record must be a dictionary"
        )

    if "grasps" in record:

        if not isinstance(record["grasps"], list):
            raise ValueError(
                "Multi-grasp record must contain a grasps list"
            )

        return "multi_grasp"

    return "single_grasp"

def plot_experiment_prediction(
    ax,
    image,
    record,
    ground_truth=None,
    show_ground_truth=True,
    show_labels=True,
    show_diversity=True,
    show_metrics=False,
    show_invalid=False,
    max_errors=5
):
    """Dispatch a prediction record to its visualization function."""

    prediction_format = detect_prediction_format(
        record
    )

    if prediction_format == "multi_grasp":

        return plot_multi_grasp_prediction(
            ax=ax,
            image=image,
            record=record,
            ground_truth=ground_truth,
            show_ground_truth=show_ground_truth,
            show_labels=show_labels,
            show_diversity=show_diversity,
            show_metrics=show_metrics,
            show_invalid=show_invalid,
            max_errors=max_errors
        )

    return plot_prediction(
        ax=ax,
        image=image,
        record=record,
        ground_truth=ground_truth,
        show_ground_truth=show_ground_truth
    )

def format_percentage(value, decimals=1):
    # format a numberical ratio as a percentage
    if value is None:
        return "N/A"

    return f"{value:.{decimals}%}"

# metrics summary
def build_metrics_summary(record):
    """Build a readable summary of stored experimental metrics."""

    if not isinstance(record, dict):
        raise ValueError(
            "Prediction record must be a dictionary"
        )

    diversity = record.get("diversity") or {}

    accuracy = record.get("accuracy") or {}
    matches = [
        (item.get("evaluation") or {}).get("best_successful_match")
        for item in accuracy.get("grasps") or []
    ]
    best = max(
        (match for match in matches if match and match.get("iou") is not None),
        key=lambda match: match["iou"],
        default={}
    )

    def number(value, spec="", suffix=""):
        return "N/A" if value is None else format(value, spec) + suffix

    yes_no = {True: "Yes", False: "No"}
    lines = [
        "Experimental summary",
        f"Requested: {number(record.get('requested_grasp_count'))}",
        f"Returned: {number(record.get('returned_grasp_count'))}",
        f"Valid: {number(record.get('valid_grasp_count'))}",
        f"Invalid: {number(record.get('invalid_grasp_count'))}",
        f"Count compliant: {yes_no.get(record.get('count_compliant'), 'N/A')}",
        f"Structural validity: {format_percentage(record.get('structural_validity'))}",
        f"Valid grasp yield: {format_percentage(record.get('valid_grasp_yield'))}",
        "",
        "Benchmark",
        f"Successful grasps: {number(accuracy.get('successful_grasp_count'))}",
        f"Grasp precision: {format_percentage(accuracy.get('grasp_precision'))}",
        f"Image success: {yes_no.get(accuracy.get('image_success'), 'N/A')}",
        f"Mean best IoU: {number(accuracy.get('mean_best_iou'), '.3f')}",
        f"Mean angle error at best IoU: {number(accuracy.get('mean_angular_error_deg'), '.1f', '°')}",
        f"Best successful IoU: {number(best.get('iou'), '.3f')}",
        f"Same match angle error: {number(best.get('angular_error_deg'), '.1f', '°')}",
        f"Annotation coverage: {format_percentage(accuracy.get('annotation_coverage'))}",
        "",
        f"Unique: {number(diversity.get('unique_grasp_count'))}",
        f"Duplicates: {number(diversity.get('duplicate_grasp_count'))}",
        f"Duplicate rate: {format_percentage(diversity.get('duplicate_rate'))}",
        f"Unique grasp rate: {format_percentage(diversity.get('unique_grasp_rate'))}",
        f"Unique grasp yield: {format_percentage(record.get('unique_grasp_yield'))}",
        f"Latency: {number(record.get('latency_sec'), '.2f', ' s')}",
        f"Tokens: {number(record.get('total_tokens'), ',')}"
    ]

    return "\n".join(lines)

def build_invalid_grasp_summary(
    record,
    max_errors=5
):
    """Build a readable summary of invalid grasp candidates."""

    if not isinstance(record, dict):
        raise ValueError(
            "Prediction record must be a dictionary"
        )

    if type(max_errors) is not int or max_errors < 1:
        raise ValueError(
            "Maximum errors must be a positive integer"
        )

    grasps = record.get("grasps", [])

    if not isinstance(grasps, list):
        raise ValueError(
            "Grasps must be a list"
        )

    invalid_grasps = [
        candidate
        for candidate in grasps
        if candidate.get("valid") is False
    ]

    if not invalid_grasps:
        return None

    invalid_count = len(invalid_grasps)

    lines = [
        f"Invalid predictions ({invalid_count})"
    ]

    for candidate in invalid_grasps[:max_errors]:

        grasp_id = candidate.get(
            "grasp_id",
            "?"
        )

        error = (
            candidate.get("error")
            or "Unknown validation error"
        )

        lines.append(
            diagnostic_line(f"G{grasp_id}: {error}")
        )

    remaining = invalid_count - max_errors

    if remaining > 0:

        lines.append(
            f"... and {remaining} more"
        )

    return "\n".join(lines)

def draw_metrics_summary(ax, record):
    """Render stored experimental metrics on an axes."""

    summary = build_metrics_summary(record)

    return ax.text(
        0.02,
        0.98,
        summary,
        clip_on=True,
        transform=ax.transAxes,
        horizontalalignment="left",
        verticalalignment="top",
        fontsize=8,
        color="#111827",
        zorder=10,
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "white",
            "edgecolor": "#9ca3af",
            "alpha": 0.90
        }
    )

def draw_invalid_grasp_summary(
    ax,
    record,
    max_errors=5
):
    """Render individual grasp validation errors."""

    summary = build_invalid_grasp_summary(
        record,
        max_errors=max_errors
    )

    if summary is None:
        return None

    return ax.text(
        0.02,
        0.02,
        summary,
        fontfamily="monospace",
        parse_math=False,
        clip_on=True,
        transform=ax.transAxes,
        horizontalalignment="left",
        verticalalignment="bottom",
        fontsize=8,
        color="white",
        zorder=10,
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "#991b1b",
            "edgecolor": "#991b1b",
            "alpha": 0.90
        }
    )
