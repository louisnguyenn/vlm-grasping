import json

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

# Use a non-interactive backend for automated testing.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from PIL import Image

from src.annotations import load_cornell_annotations

from src.visualization import (
    draw_grasp,
    draw_ground_truth,
    draw_prediction,
    plot_prediction
)


CORNERS = [
    {"x": 250, "y": 265},
    {"x": 290, "y": 262},
    {"x": 292, "y": 292},
    {"x": 252, "y": 295}
]


def main():

    image = np.full(
        (480, 640, 3),
        220,
        dtype=np.uint8
    )

    # Test drawing a single grasp.

    fig, ax = plt.subplots()

    polygon = draw_grasp(
        ax,
        CORNERS
    )

    expected = np.array([
        [250, 265],
        [290, 262],
        [292, 292],
        [252, 295]
    ])

    assert np.allclose(
        polygon.get_xy()[:4],
        expected
    )

    assert len(ax.patches) == 1

    plt.close(fig)

    print("Single grasp drawing tests passed.")

    # Test multiple ground-truth rectangles.

    fig, ax = plt.subplots()

    draw_ground_truth(
        ax,
        [CORNERS, CORNERS]
    )

    assert len(ax.patches) == 2

    plt.close(fig)

    print("Ground-truth drawing tests passed.")

    # Test original corner preservation.

    fig, ax = plt.subplots()

    record = {
        "valid": True,
        "corners": CORNERS
    }

    assert draw_prediction(ax, record)

    assert np.allclose(
        ax.patches[0].get_xy()[:4],
        expected
    )

    plt.close(fig)

    print("Original corner visualization tests passed.")

    # Test legacy grasp conversion.

    fig, ax = plt.subplots()

    legacy_record = {
        "valid": True,
        "corners": None,
        "grasp": {
            "x": 320,
            "y": 240,
            "angle_deg": 0,
            "width_px": 40,
            "height_px": 20
        }
    }

    assert draw_prediction(ax, legacy_record)

    assert len(ax.patches) == 1

    plt.close(fig)

    print("Legacy prediction visualization tests passed.")

    # Test invalid prediction handling.

    fig, ax = plt.subplots()

    invalid_record = {
        "valid": False,
        "corners": None,
        "grasp": None
    }

    assert not draw_prediction(
        ax,
        invalid_record
    )

    assert len(ax.patches) == 0

    plt.close(fig)

    print("Invalid prediction handling passed.")

    # Test full image visualization.

    fig, ax = plt.subplots()

    record = {
        "prompt_id": "SP04",
        "status": "success",
        "valid": True,
        "corners": CORNERS,
        "latency_sec": 11.607,
        "total_tokens": 2991
    }

    plot_prediction(
        ax=ax,
        image=image,
        record=record,
        ground_truth=[CORNERS]
    )

    assert len(ax.images) == 1
    assert len(ax.patches) == 2

    assert ax.get_xlim() == (0, 640)
    assert ax.get_ylim() == (480, 0)

    assert "SP04" in ax.get_title()

    print("Image overlay tests passed.")

    # Test saving a visualization.

    with TemporaryDirectory() as temp_dir:

        output_path = (
            Path(temp_dir) / "visualization.png"
        )

        fig.savefig(output_path)

        assert output_path.is_file()
        assert output_path.stat().st_size > 0

    plt.close(fig)

    print("Figure export tests passed.")

    # Test actual experimental data.

    run_dir = Path(
        "results/20261208T160518Z_684b1cb1"
    )

    with (
        run_dir / "predictions.jsonl"
    ).open(encoding="utf-8") as file:

        records = [
            json.loads(line)
            for line in file
        ]

    record = next(
        record
        for record in records
        if record["prompt_id"] == "SP04"
        and record["image_id"] == "pcd0401"
        and record["trial"] == 1
    )

    with Image.open(
        "data/cornell/04/pcd0401r.png"
    ) as source:

        actual_image = source.convert("RGB")

    ground_truth = load_cornell_annotations(
        "data/cornell/04/pcd0401cpos.txt"
    )

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    plot_prediction(
        ax=ax,
        image=actual_image,
        record=record,
        ground_truth=ground_truth
    )

    assert len(ground_truth) == 6
    assert len(ax.patches) == 7

    output_path = (
        run_dir / "test_sp04_visualization.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Actual Cornell visualization tests passed.")

    print(f"\nSaved visualization: {output_path}")

    print("\nAll visualization tests passed.")


if __name__ == "__main__":
    main()
