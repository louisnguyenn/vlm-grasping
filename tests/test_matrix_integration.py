import csv
import json

from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from experiments.run_experiment import (
    run_trial,
    calculate_summary
)

from src.dataset import CornellDataset
from src.logger import ExperimentLogger
from src.models.base import InferenceResult


PROMPT_IDS = [
    "SP01",
    "SP02",
    "SP03",
    "SP04"
]


class MockCornerVLM:

    def __init__(self, response):

        self.model = "mock-corner-model"
        self.model_config = {}
        self.response = response

    def predict(self, image, prompt):

        return InferenceResult(
            model=self.model,
            raw_response=self.response,
            latency_sec=1.5,
            input_tokens=100,
            output_tokens=50,
            thinking_tokens=25,
            total_tokens=175
        )


def main():

    with TemporaryDirectory() as temp_dir:

        root = Path(temp_dir)

        dataset_dir = root / "dataset"
        dataset_dir.mkdir()

        image = Image.new(
            "RGB",
            (640, 480),
            "white"
        )

        image.save(
            dataset_dir / "pcd0401r.png"
        )

        (
            dataset_dir / "pcd0401cpos.txt"
        ).write_text(
            "280 260\n"
            "300 260\n"
            "300 290\n"
            "280 290\n",
            encoding="utf-8"
        )

        dataset = CornellDataset(dataset_dir)

        sample = dataset[0]

        corners = [
            {"x": 280, "y": 260},
            {"x": 300, "y": 260},
            {"x": 300, "y": 290},
            {"x": 280, "y": 290}
        ]

        response = json.dumps({
            "grasp": {
                "corners": corners
            }
        })

        model = MockCornerVLM(response)

        records = []

        # Test all four spoon prompting strategies

        for prompt_id in PROMPT_IDS:

            record = run_trial(
                model,
                sample,
                prompt_id,
                trial=1
            )

            assert record["status"] == "success"
            assert record["valid"] is True

            assert (
                record["experiment_category"]
                == "cumulative"
            )

            assert (
                record["output_format"]
                == "four_corners"
            )

            assert record["corners"] == corners

            assert record["grasp"]["x"] == 290
            assert record["grasp"]["y"] == 275
            assert record["grasp"]["angle_deg"] == -90
            assert record["grasp"]["width_px"] == 30
            assert record["grasp"]["height_px"] == 20

            assert record["total_tokens"] == 175

            assert record["height_source"] == "derived"

            records.append(record)

            print(f"{prompt_id} integration test passed.")

        # Test invalid corner prediction

        invalid_model = MockCornerVLM(
            '{"grasp": {"corners": []}}'
        )

        invalid = run_trial(
            invalid_model,
            sample,
            "SP01",
            trial=1
        )

        assert invalid["status"] == "invalid_prediction"
        assert invalid["valid"] is False
        assert invalid["corners"] is None

        print("Invalid corner integration test passed.")

        # Test experimental logging

        logger = ExperimentLogger(
            results_dir=root / "results",
            run_id="matrix_integration"
        )

        for record in records:
            logger.log(record)

        with logger.jsonl_path.open(
            encoding="utf-8"
        ) as file:

            saved_records = [
                json.loads(line)
                for line in file
            ]

        assert len(saved_records) == 4

        for record in saved_records:

            assert record["corners"] == corners

            assert (
                record["output_format"]
                == "four_corners"
            )

        print("JSONL corner preservation test passed.")

        with logger.csv_path.open(
            newline="",
            encoding="utf-8"
        ) as file:

            rows = list(csv.DictReader(file))

        assert len(rows) == 4

        for row in rows:

            assert row["output_format"] == "four_corners"

            assert row["experiment_category"] == "cumulative"

        print("CSV metadata integration test passed.")

        # Test CSV reconstruction

        logger.export_csv()

        with logger.csv_path.open(
            newline="",
            encoding="utf-8"
        ) as file:

            reconstructed = list(csv.DictReader(file))

        assert reconstructed == rows

        print("CSV reconstruction test passed.")

        # Test summary statistics

        summary = calculate_summary(
            records,
            batch_time=6.0
        )

        assert summary["total_trials"] == 4
        assert summary["status_counts"]["success"] == 4
        assert summary["structural_validity_pct"] == 100
        assert summary["total_tokens"] == 700

        print("Integrated summary statistics test passed.")

        print("\nAll matrix integration tests passed.")


if __name__ == "__main__":
    main()
