
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class ExperimentLogger:

    CSV_FIELDS = [
        # Experiment identification
        "run_id",
        "timestamp",
        "experiment_category", # experimental group
        "output_format",
        "prompt_id",
        "trial",

        # Dataset information
        "image_id",
        "image_width",
        "image_height",

        # Model information
        "model",

        # Grasp prediction
        "object",
        "x",
        "y",
        "angle_deg",
        "width_px",
        "height_px",
        "height_source",
        "center_error_px",

        # Computational performance
        "latency_sec", # time spend in API call
        "end_to_end_sec", # total processing time
        "input_tokens", # input token consumption
        "output_tokens", # output token consumption
        "thinking_tokens", # internal reasoning tokens
        "total_tokens", # total token consumption

        # Experimental outcome
        "status",
        "valid",
        "error",
    ]

    def __init__(self, results_dir="results", run_id=None):
        self.run_id = run_id or self.generate_run_id()

        self.run_dir = Path(results_dir) / self.run_id

        self.run_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        self.jsonl_path = self.run_dir / "predictions.jsonl"
        self.csv_path = self.run_dir / "predictions.csv"

        self.jsonl_path.touch()

        self.initialize_csv()

    @staticmethod
    def generate_run_id():
        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )

        unique_id = uuid4().hex[:8]

        return f"{timestamp}_{unique_id}"

    def initialize_csv(self):
        with self.csv_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=self.CSV_FIELDS
            )

            writer.writeheader()

    def flatten_record(self, record):
        grasp = record.get("grasp") or {}

        row = {
            field: record.get(field)
            for field in self.CSV_FIELDS
        }

        row.update({
            "x": grasp.get("x"),
            "y": grasp.get("y"),
            "angle_deg": grasp.get("angle_deg"),
            "width_px": grasp.get("width_px"),
            "height_px": grasp.get("height_px"),
        })

        return row

    def log(self, record):
        entry = {
            **record,
            "run_id": self.run_id,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        serialized = json.dumps(
            entry,
            ensure_ascii=False,
            allow_nan=False
        )

        with self.jsonl_path.open(
            "a",
            encoding="utf-8"
        ) as file:

            file.write(serialized + "\n")

        row = self.flatten_record(entry)

        with self.csv_path.open(
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=self.CSV_FIELDS
            )

            writer.writerow(row)

        return entry

    def export_csv(self):
        with (
            self.jsonl_path.open(
                "r",
                encoding="utf-8"
            ) as source,

            self.csv_path.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as destination
        ):

            writer = csv.DictWriter(
                destination,
                fieldnames=self.CSV_FIELDS
            )

            writer.writeheader()

            for line in source:
                if not line.strip():
                    continue

                record = json.loads(line)

                writer.writerow(
                    self.flatten_record(record)
                )
