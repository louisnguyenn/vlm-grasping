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
        "experiment_category",
        "output_format",
        "prompt_id",
        "trial",

        # Dataset information
        "image_id",
        "object_name",
        "image_width",
        "image_height",

        # Model information
        "model",

        # Single-grasp geometry
        "object",
        "x",
        "y",
        "angle_deg",
        "width_px",
        "height_px",
        "height_source",
        "center_error_px",

        # Structural metrics
        "requested_grasp_count",
        "returned_grasp_count",
        "valid_grasp_count",
        "invalid_grasp_count",
        "missing_grasp_count",
        "excess_grasp_count",
        "count_compliant",
        "structural_validity",
        "valid_grasp_yield",

        # Diversity metrics
        "unique_grasp_count",
        "duplicate_grasp_count",
        "duplicate_rate",
        "unique_grasp_rate",
        "unique_grasp_yield",
        "duplicate_pair_rate",

        # Accuracy metrics
        "successful_grasp_count",
        "unsuccessful_valid_grasp_count",
        "grasp_precision",
        "successful_grasp_yield",
        "image_success",
        "top_1_success",
        "ground_truth_count",
        "matched_ground_truth_count",
        "annotation_coverage",
        "mean_best_iou",
        "mean_angular_error_deg",

        # Computational performance
        "latency_sec",
        "end_to_end_sec",
        "input_tokens",
        "output_tokens",
        "thinking_tokens",
        "total_tokens",

        # Experimental outcome
        "status",
        "valid",
        "error",
        "evaluation_error",
    ]

    def __init__(
        self,
        results_dir="results",
        run_id=None,
        resume_dir=None
    ):

        if resume_dir is not None:

            self.run_dir = Path(resume_dir)

            if not self.run_dir.is_dir():
                raise FileNotFoundError(
                    f"Run directory not found: {self.run_dir}"
                )

            self.run_id = self.run_dir.name

        else:

            self.run_id = (
                run_id or self.generate_run_id()
            )

            self.run_dir = (
                Path(results_dir) / self.run_id
            )

            self.run_dir.mkdir(
                parents=True,
                exist_ok=False
            )

        self.jsonl_path = (
            self.run_dir / "predictions.jsonl"
        )

        self.csv_path = (
            self.run_dir / "predictions.csv"
        )

        if resume_dir is not None:

            if not self.jsonl_path.is_file():
                raise FileNotFoundError(
                    f"Missing predictions: {self.jsonl_path}"
                )

            self.export_csv()

        else:

            self.jsonl_path.touch()
            self.initialize_csv()

    @staticmethod
    def generate_run_id():

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%SZ")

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
        diversity = record.get("diversity") or {}
        accuracy = record.get("accuracy") or {}

        row = {
            field: record.get(field)
            for field in self.CSV_FIELDS
        }

        for source in (
            grasp,
            diversity,
            accuracy
        ):

            for field in self.CSV_FIELDS:

                if field in source:
                    row[field] = source[field]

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
