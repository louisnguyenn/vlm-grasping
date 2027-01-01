import argparse
import math

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image

from src.dataset import CornellDataset
from src.annotations import load_cornell_annotations
from src.visualization import draw_metrics_summary, plot_experiment_prediction
from src.resumption import get_latest_records, load_existing_records, load_run_config

def parse_args(argv=None):
    """Parse visualization command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Visualize saved grasping experiments"
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Directory containing the saved experiment"
    )

    parser.add_argument(
        "--image-ids",
        nargs="+",
        help="Filter predictions by image ID"
    )

    parser.add_argument(
        "--prompts",
        nargs="+",
        type=str.upper,
        help="Filter predictions by prompt ID"
    )

    parser.add_argument(
        "--columns",
        type=int,
        default=2,
        help="Number of subplot columns"
    )

    parser.add_argument(
        "--hide-ground-truth",
        action="store_true",
        help="Hide ground-truth rectangles"
    )

    parser.add_argument(
        "--hide-labels",
        action="store_true",
        help="Hide grasp identifiers"
    )

    parser.add_argument(
        "--hide-diversity",
        action="store_true",
        help="Disable diversity-specific styling"
    )

    parser.add_argument(
        "--show-metrics",
        action="store_true",
        help="Display experimental metrics"
    )

    parser.add_argument(
        "--show-invalid",
        action="store_true",
        help="Display candidate validation errors"
    )

    parser.add_argument(
        "--max-errors",
        type=int,
        default=5,
        help="Maximum number of displayed validation errors"
    )

    args = parser.parse_args(argv)

    if args.columns < 1:

        parser.error(
            "--columns must be at least 1"
        )

    if args.max_errors < 1:

        parser.error(
            "--max-errors must be at least 1"
        )

    return args


def load_run(run_dir):
    """Load configuration and prediction records."""

    return load_run_config(run_dir), load_existing_records(run_dir)


def group_predictions(
    records,
    image_ids=None,
    prompt_ids=None
):
    """Group the latest attempt per task by image ID and trial."""

    groups = defaultdict(list)

    for record in get_latest_records(records):

        image_id = record["image_id"]
        prompt_id = record["prompt_id"]
        trial = record["trial"]

        if image_ids is not None:
            if image_id not in image_ids:
                continue

        if prompt_ids is not None:
            if prompt_id not in prompt_ids:
                continue

        key = (image_id, trial)

        groups[key].append(record)

    for group in groups.values():

        group.sort(
            key=lambda record: record["prompt_id"]
        )

    return dict(groups)


# supports and creates comparisons of single and multi grasp predictions
def create_comparison(
    image,
    records,
    ground_truth,
    output_path,
    columns=2,
    show_ground_truth=True,
    show_labels=True,
    show_diversity=True,
    show_metrics=False,
    show_invalid=False,
    max_errors=5
):
    """Create a comparison figure for experiment predictions."""

    if not records:

        raise ValueError(
            "No prediction records provided"
        )

    if columns < 1:

        raise ValueError(
            "Columns must be at least 1"
        )

    columns = min(
        columns,
        len(records)
    )

    rows = math.ceil(
        len(records) / columns
    )

    # Reserve a separate column for metrics so they never obscure a grasp.
    widths = [6, 3] if show_metrics else [6]
    fig, axes = plt.subplots(
        rows,
        columns * len(widths),
        width_ratios=widths * columns,
        figsize=(sum(widths) * columns, 5 * rows),
        squeeze=False
    )

    try:
        for index, panels in enumerate(axes.reshape(-1, len(widths))):
            if index >= len(records):
                for panel in panels:
                    panel.set_visible(False)
                continue

            record = records[index]
            ax = panels[0]
            if show_metrics:
                panels[1].set_axis_off()
                draw_metrics_summary(panels[1], record)

            plot_experiment_prediction(
                ax=ax,
                image=image,
                record=record,
                ground_truth=ground_truth,
                show_ground_truth=show_ground_truth,
                show_labels=show_labels,
                show_diversity=show_diversity,
                show_invalid=show_invalid,
                max_errors=max_errors
            )

        first_record = records[0]

        image_id = first_record.get(
            "image_id",
            "Unknown"
        )

        trial = first_record.get(
            "trial",
            "Unknown"
        )

        model = first_record.get(
            "model",
            "Unknown"
        )

        fig.suptitle(
            f"{image_id} | Trial {trial} | {model}",
            fontsize=12
        )

        fig.tight_layout(
            rect=(0, 0, 1, 0.96),
            h_pad=2.0
        )

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )

    finally:

        plt.close(fig)

    return output_path

def main(argv=None):

    args = parse_args(argv)

    config, records = load_run(
        args.run_dir
    )

    dataset = CornellDataset(
        config["dataset"]
    )

    sample_lookup = {
        sample["image_id"]: sample
        for sample in dataset.samples
    }

    groups = group_predictions(
        records=records,
        image_ids=args.image_ids,
        prompt_ids=args.prompts
    )

    if not groups:
        raise ValueError(
            "No predictions match the selected filters"
        )

    output_dir = (
        args.run_dir / "visualizations"
    )

    print(f"Run: {config['run_id']}")
    print(f"Comparison figures: {len(groups)}")

    for (image_id, trial), group in sorted(
        groups.items()
    ):

        if image_id not in sample_lookup:
            raise ValueError(
                f"Dataset image not found: {image_id}"
            )

        sample = sample_lookup[image_id]

        with Image.open(
            sample["image_path"]
        ) as source:

            image = source.convert("RGB")

        ground_truth = load_cornell_annotations(
            sample["annotation_path"]
        )

        output_path = (
            output_dir
            / f"{image_id}_trial_{trial:02d}.png"
        )

        create_comparison(
            image=image,
            records=group,
            ground_truth=ground_truth,
            output_path=output_path,
            columns=args.columns,
            show_ground_truth=not args.hide_ground_truth,
            show_labels=not args.hide_labels,
            show_diversity=not args.hide_diversity,
            show_metrics=args.show_metrics,
            show_invalid=args.show_invalid,
            max_errors=args.max_errors
        )

        print(f"Saved: {output_path}")

    print("\nVisualization complete.")


if __name__ == "__main__":
    main()
