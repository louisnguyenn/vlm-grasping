
import csv
import json

from tempfile import TemporaryDirectory
from dataclasses import asdict

from src.logger import ExperimentLogger
from src.models.base import InferenceResult


def main():

    with TemporaryDirectory() as temp_dir:

        logger = ExperimentLogger(
            results_dir=temp_dir,
            run_id="metadata_test"
        )

        # Simulated inference result
        inference = InferenceResult(
            model="gemini-3.6-flash",
            raw_response="Example grasp response",
            latency_sec=18.39726,
            input_tokens=1078,
            output_tokens=1,
            thinking_tokens=199,
            total_tokens=1278,
            model_config={}
        )

        # Construct an experimental record
        record = {
            **asdict(inference),

            "experiment_category": "cumulative",
            "prompt_id": "SP01",
            "prompt_text": "Generate grasp.",
            "trial": 1,

            "image_id": "pcd0401",
            "image_width": 640,
            "image_height": 480,

            "object": "spoon",
            "grasp": {
                "x": 300.0,
                "y": 240.0,
                "angle_deg": 45.0,
                "width_px": 40.0,
                "height_px": 25.0
            },

            "height_source": "predicted",
            "center_error_px": None,
            "end_to_end_sec": 18.5,

            "status": "success",
            "valid": True,
            "error": None
        }

        logger.log(record)

        # Test JSONL metadata
        with logger.jsonl_path.open(
            encoding="utf-8"
        ) as file:

            saved_record = json.loads(
                file.readline()
            )

        assert saved_record["input_tokens"] == 1078
        assert saved_record["output_tokens"] == 1
        assert saved_record["thinking_tokens"] == 199
        assert saved_record["total_tokens"] == 1278

        assert saved_record["experiment_category"] == (
            "cumulative"
        )

        assert saved_record["end_to_end_sec"] == 18.5

        assert saved_record["model_config"] == {}

        print("JSONL metadata tests passed.")

        # Test CSV metadata
        with logger.csv_path.open(
            newline="",
            encoding="utf-8"
        ) as file:

            row = next(csv.DictReader(file))

        assert int(row["input_tokens"]) == 1078
        assert int(row["output_tokens"]) == 1
        assert int(row["thinking_tokens"]) == 199
        assert int(row["total_tokens"]) == 1278

        assert row["experiment_category"] == "cumulative"

        assert float(row["end_to_end_sec"]) == 18.5

        print("CSV metadata tests passed.")

        # Test unavailable token metadata
        missing_metadata = {
            **record,
            "trial": 2,
            "input_tokens": None,
            "output_tokens": None,
            "thinking_tokens": None,
            "total_tokens": None
        }

        logger.log(missing_metadata)

        with logger.csv_path.open(
            newline="",
            encoding="utf-8"
        ) as file:

            rows = list(csv.DictReader(file))

        assert len(rows) == 2

        assert rows[1]["input_tokens"] == ""
        assert rows[1]["output_tokens"] == ""
        assert rows[1]["thinking_tokens"] == ""
        assert rows[1]["total_tokens"] == ""

        print("Missing metadata tests passed.")

        # Verify CSV reconstruction
        logger.export_csv()

        with logger.csv_path.open(
            newline="",
            encoding="utf-8"
        ) as file:

            reconstructed_rows = list(
                csv.DictReader(file)
            )

        assert reconstructed_rows == rows

        print("CSV reconstruction test passed.")

        print("\nAll logger metadata tests passed.")


if __name__ == "__main__":
    main()
