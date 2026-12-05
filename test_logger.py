
import csv
import json
from tempfile import TemporaryDirectory

from src.logger import ExperimentLogger


def main():

    with TemporaryDirectory() as temp_dir:

        logger = ExperimentLogger(
            results_dir=temp_dir,
            run_id="test_run"
        )

        # Test 1: Successful structured prediction

        successful_record = {
            "image_id": "pcd0100",
            "image_width": 640,
            "image_height": 480,
            "model": "gemini-3.6-flash",
            "model_config": {},
            "prompt_id": "P4",
            "prompt_text": "Test prompt",
            "trial": 1,
            "raw_response": "Example raw response",
            "object": "remote control",
            "grasp": {
                "x": 282.88,
                "y": 306.24,
                "angle_deg": 0.0,
                "width_px": 40.96,
                "height_px": 25.0,
            },
            "height_source": "fixed",
            "center_error_px": 0.0,
            "reasoning": "Grasp across the narrow width.",
            "latency_sec": 34.297559,
            "status": "success",
            "valid": True,
            "error": None,
        }

        logger.log(successful_record)

        # Test 2: Invalid structured prediction

        invalid_record = {
            **successful_record,
            "prompt_id": "P3",
            "raw_response": "Invalid JSON response",
            "object": None,
            "grasp": None,
            "height_source": None,
            "center_error_px": None,
            "reasoning": None,
            "latency_sec": 12.5,
            "status": "invalid_prediction",
            "valid": False,
            "error": "JSON parsing failed",
        }

        logger.log(invalid_record)

        # Test 3: Unstructured P1 response

        unstructured_record = {
            **invalid_record,
            "prompt_id": "P1",
            "raw_response": "Grasp the remote near its centre.",
            "object": None,
            "latency_sec": 15.2,
            "status": "unstructured",
            "valid": None,
            "error": None,
        }

        logger.log(unstructured_record)

        # Test 4: Failed API request

        failed_record = {
            **invalid_record,
            "prompt_id": "P2",
            "raw_response": None,
            "latency_sec": None,
            "status": "inference_error",
            "valid": None,
            "error": "Simulated API failure",
        }

        logger.log(failed_record)

        # Verify JSONL records

        with logger.jsonl_path.open(
            encoding="utf-8"
        ) as file:

            records = [
                json.loads(line)
                for line in file
            ]

        assert len(records) == 4

        assert records[0]["grasp"]["x"] == 282.88
        assert records[0]["valid"] is True

        assert records[1]["grasp"] is None
        assert records[1]["valid"] is False

        assert records[2]["valid"] is None
        assert records[2]["status"] == "unstructured"

        assert records[3]["status"] == "inference_error"
        assert records[3]["raw_response"] is None

        assert all(
            record["run_id"] == "test_run"
            for record in records
        )

        assert all(
            "timestamp" in record
            for record in records
        )

        print("JSONL tests passed.")

        # Verify CSV records

        with logger.csv_path.open(
            newline="",
            encoding="utf-8"
        ) as file:

            rows = list(csv.DictReader(file))

        assert len(rows) == 4
        assert float(rows[0]["x"]) == 282.88
        assert rows[1]["x"] == ""
        assert rows[2]["valid"] == ""
        assert rows[3]["status"] == "inference_error"

        print("CSV tests passed.")

        # Verify CSV reconstruction

        logger.csv_path.unlink()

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

        print("\nAll logger tests passed.")


if __name__ == "__main__":
    main()
