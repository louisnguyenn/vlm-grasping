import json

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.visualize_run import (
    load_run,
    group_predictions,
    create_comparison
)


def make_record(image_id, prompt_id, trial):

    return {
        "image_id": image_id,
        "prompt_id": prompt_id,
        "trial": trial,
        "model": "test-model",
        "status": "success",
        "valid": True,
        "corners": [
            {"x": 100, "y": 100},
            {"x": 100, "y": 120},
            {"x": 140, "y": 120},
            {"x": 140, "y": 100}
        ],
        "latency_sec": 1.5,
        "total_tokens": 100
    }


def main():

    records = [
        make_record("image2", "SP02", 1),
        make_record("image1", "SP01", 2),
        make_record("image1", "SP02", 1),
        make_record("image1", "SP01", 1),
        make_record("image2", "SP01", 1)
    ]

    with TemporaryDirectory() as temp_dir:

        run_dir = Path(temp_dir)

        config = {
            "run_id": "test-run",
            "dataset": "test-dataset"
        }

        (run_dir / "config.json").write_text(
            json.dumps(config),
            encoding="utf-8"
        )

        (run_dir / "predictions.jsonl").write_text(
            "\n".join(
                json.dumps(record)
                for record in records
            ),
            encoding="utf-8"
        )

        loaded_config, loaded_records = load_run(
            run_dir
        )

        assert loaded_config == config
        assert loaded_records == records

        print("Experiment loading tests passed.")

        # Test grouping by image and trial.

        failed = dict(records[3], status="inference_error", valid=None)
        groups = group_predictions([failed, *records])
        assert groups[("image1", 1)][0] == records[3]

        assert len(groups) == 3

        assert len(
            groups[("image1", 1)]
        ) == 2

        assert len(
            groups[("image1", 2)]
        ) == 1

        assert len(
            groups[("image2", 1)]
        ) == 2

        print("Image-trial grouping tests passed.")

        # Test deterministic prompt ordering.

        prompt_order = [
            record["prompt_id"]
            for record in groups[("image1", 1)]
        ]

        assert prompt_order == ["SP01", "SP02"]

        print("Prompt ordering tests passed.")

        # Test image filtering.

        filtered = group_predictions(
            records,
            image_ids=["image1"]
        )

        assert len(filtered) == 2

        assert all(
            key[0] == "image1"
            for key in filtered
        )

        print("Image filtering tests passed.")

        # Test prompt filtering.

        filtered = group_predictions(
            records,
            prompt_ids=["SP02"]
        )

        assert all(
            record["prompt_id"] == "SP02"
            for group in filtered.values()
            for record in group
        )

        print("Prompt filtering tests passed.")

        image = np.full(
            (480, 640, 3),
            220,
            dtype=np.uint8
        )

        ground_truth = [
            records[0]["corners"]
        ]

        # Test multiple predictions.

        output_path = (
            run_dir / "comparison.png"
        )

        create_comparison(
            image=image,
            records=groups[("image1", 1)],
            ground_truth=ground_truth,
            output_path=output_path
        )

        assert output_path.is_file()
        assert output_path.stat().st_size > 0

        print("Comparison figure tests passed.")

        # Test single prediction.

        output_path = (
            run_dir / "single.png"
        )

        create_comparison(
            image=image,
            records=[records[0]],
            ground_truth=ground_truth,
            output_path=output_path
        )

        assert output_path.is_file()

        print("Single subplot tests passed.")

        # Test incomplete subplot grid.

        output_path = (
            run_dir / "incomplete_grid.png"
        )

        create_comparison(
            image=image,
            records=records[:3],
            ground_truth=ground_truth,
            output_path=output_path,
            columns=2
        )

        assert output_path.is_file()

        print("Incomplete subplot grid tests passed.")

        # Test empty input rejection.

        try:

            create_comparison(
                image=image,
                records=[],
                ground_truth=ground_truth,
                output_path=output_path
            )

        except ValueError:

            print("Empty prediction rejection passed.")

        else:

            raise AssertionError(
                "Empty predictions were accepted"
            )

    print("\nAll visualization runner tests passed.")


if __name__ == "__main__":
    main()
