
import argparse
import json
import random
import time

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

from PIL import Image

from src.dataset import CornellDataset
from src.logger import ExperimentLogger
from src.models.gemini import GeminiVLM

from src.prompts import (
    load_prompt,
    get_prompt_ids,
    get_prompt_config
)

from src.prediction import (
    standardize_prediction,
    standardize_corner_prediction
)


def parse_args():

    parser = argparse.ArgumentParser(
        description="VLM robotic grasping experiments"
    )

    parser.add_argument(
        "--model",
        default=None
    )

    parser.add_argument(
        "--dataset",
        default="data/cornell"
    )

    parser.add_argument(
        "--prompts",
        nargs="+",
        type=str.upper,
        choices=get_prompt_ids(),
        default=["P1", "P2", "P3", "P4"]
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=1
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=1
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--image-ids",
        nargs="+",
        default=None
    )

    parser.add_argument(
        "--results-dir",
        default="results"
    )

    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be positive")

    if args.trials < 1:
        parser.error("--trials must be positive")

    if len(set(args.prompts)) != len(args.prompts):
        parser.error("Duplicate prompt IDs")

    return args


def select_samples(dataset, sample_count, seed,
                   image_ids=None):

    if image_ids is not None:

        lookup = {
            sample["image_id"]: sample
            for sample in dataset.samples
        }

        if len(set(image_ids)) != len(image_ids):
            raise ValueError("Duplicate image IDs")

        missing = [
            image_id for image_id in image_ids
            if image_id not in lookup
        ]

        if missing:
            raise ValueError(
                f"Unknown image IDs: {missing}"
            )

        return [
            lookup[image_id]
            for image_id in image_ids
        ]

    if sample_count > len(dataset):
        raise ValueError(
            f"Requested {sample_count} samples, "
            f"but only {len(dataset)} are available."
        )

    rng = random.Random(seed)

    return rng.sample(
        dataset.samples,
        sample_count
    )


def save_json(path, data):

    Path(path).write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )



def run_trial(model, sample, prompt_id, trial):

    start_time = time.perf_counter()

    prompt_config = get_prompt_config(prompt_id)

    output_format = prompt_config["output_format"]

    record = {
        "experiment_category": prompt_config["category"],
        "output_format": output_format,
        "image_id": sample["image_id"],
        "image_width": None,
        "image_height": None,
        "model": model.model,
        "model_config": model.model_config.copy(),
        "prompt_id": prompt_id,
        "prompt_text": None,
        "trial": trial,
        "raw_response": None,
        "object": None,
        "grasp": None,
        "corners": None,
        "height_source": None,
        "center_error_px": None,
        "reasoning": None,
        "latency_sec": None,
        "input_tokens": None,
        "output_tokens": None,
        "thinking_tokens": None,
        "total_tokens": None,
        "status": None,
        "valid": None,
        "error": None
    }

    stage = "preprocessing"

    try:

        with Image.open(sample["image_path"]) as source:
            image = source.convert("RGB")

        record["image_width"] = image.width
        record["image_height"] = image.height

        prompt = load_prompt(
            prompt_id,
            image.width,
            image.height
        )

        record["prompt_text"] = prompt

        stage = "inference"

        result = model.predict(image, prompt)

        record.update(asdict(result))

        stage = "prediction"

        if not result.raw_response.strip():

            record["status"] = "empty_response"
            record["valid"] = False
            record["error"] = "Empty model response"

        elif output_format == "unstructured":

            record["status"] = "unstructured"

        else:

            if output_format == "four_corners":

                prediction = standardize_corner_prediction(
                    raw_response=result.raw_response,
                    image_width=image.width,
                    image_height=image.height
                )

            else:

                prediction = standardize_prediction(
                    raw_response=result.raw_response,
                    prompt_id=prompt_id,
                    image_width=image.width,
                    image_height=image.height
                )

            record.update(prediction)

            record["status"] = "success"
            record["valid"] = True

    except Exception as error:

        if stage == "preprocessing":
            record["status"] = "preprocessing_error"

        elif stage == "inference":
            record["status"] = "inference_error"

        else:
            record["status"] = "invalid_prediction"
            record["valid"] = False

        record["error"] = (
            f"{type(error).__name__}: {error}"
        )

    finally:

        record["end_to_end_sec"] = (
            time.perf_counter() - start_time
        )

    return record


def calculate_summary(records, batch_time):

    statuses = Counter(
        record["status"]
        for record in records
    )

    latencies = [
        record["latency_sec"]
        for record in records
        if record["latency_sec"] is not None
    ]

    token_counts = [
        record["total_tokens"]
        for record in records
        if record["total_tokens"] is not None
    ]

    structured = [
        record for record in records
        if record["valid"] is not None
    ]

    valid_count = sum(
        record["valid"] is True
        for record in structured
    )

    return {
        "total_trials": len(records),

        "status_counts": dict(statuses),

        "structural_validity_pct": (
            valid_count / len(structured) * 100
            if structured else None
        ),

        "batch_time_sec": batch_time,

        "latency_observations": len(latencies),

        "mean_latency_sec": (
            mean(latencies)
            if latencies else None
        ),

        "median_latency_sec": (
            median(latencies)
            if latencies else None
        ),

        "token_observations": len(token_counts),

        "total_tokens": (
            sum(token_counts)
            if token_counts else None
        ),

        "mean_total_tokens": (
            mean(token_counts)
            if token_counts else None
        )
    }


def main():

    args = parse_args()

    dataset = CornellDataset(args.dataset)

    samples = select_samples(
        dataset=dataset,
        sample_count=args.samples,
        seed=args.seed,
        image_ids=args.image_ids
    )

    model = GeminiVLM(model=args.model)

    logger = ExperimentLogger(
        results_dir=args.results_dir
    )

    # Build the complete experimental schedule.
    schedule = [
        (sample, prompt_id, trial)
        for sample in samples
        for prompt_id in args.prompts
        for trial in range(1, args.trials + 1)
    ]

    # Randomize execution order reproducibly.
    rng = random.Random(args.seed)
    rng.shuffle(schedule)

    config = {
        "run_id": logger.run_id,
        "model": model.model,
        "model_config": model.model_config,
        "dataset": args.dataset,
        "prompts": args.prompts,
        "seed": args.seed,
        "samples": len(samples),
        "trials_per_prompt": args.trials,
        "total_requests": len(schedule),

        "image_ids": [
            sample["image_id"]
            for sample in samples
        ],

        "schedule": [
            {
                "image_id": sample["image_id"],
                "prompt_id": prompt_id,
                "trial": trial
            }
            for sample, prompt_id, trial in schedule
        ],

        "prompt_configs": {
        prompt_id: get_prompt_config(prompt_id)
        for prompt_id in args.prompts
        },

        "geometry_validation": {
            "angle_tolerance_deg": 15.0,
            "length_tolerance": 0.20,
            "jaw_edges": [[1, 2], [3, 4]]
        },
    }

    save_json(
        logger.run_dir / "config.json",
        config
    )

    print("\nStarting experiment")
    print(f"Run ID: {logger.run_id}")
    print(f"Model: {model.model}")
    print(f"Images: {len(samples)}")
    print(f"Prompts: {args.prompts}")
    print(f"Trials: {args.trials}")
    print(f"Total requests: {len(schedule)}")
    print(f"Output: {logger.run_dir}\n")

    records = []
    interrupted = False

    batch_start = time.perf_counter()

    try:

        for index, task in enumerate(schedule, start=1):

            sample, prompt_id, trial = task

            print(
                f"[{index}/{len(schedule)}] "
                f"{sample['image_id']} | "
                f"{prompt_id} | Trial {trial}",
                flush=True
            )

            record = run_trial(
                model,
                sample,
                prompt_id,
                trial
            )

            saved_record = logger.log(record)

            records.append(saved_record)

            print(
                f"  Status: {record['status']} | "
                f"Time: {record['end_to_end_sec']:.2f}s"
            )

            if record["error"]:
                print(f"  Error: {record['error']}")

    except KeyboardInterrupt:

        interrupted = True

        print("\nExperiment interrupted.")

    finally:

        batch_time = (
            time.perf_counter() - batch_start
        )

        summary = calculate_summary(
            records,
            batch_time
        )

        summary["planned_trials"] = len(schedule)
        summary["interrupted"] = interrupted

        summary["by_prompt"] = {
            prompt_id: calculate_summary(
                [
                    record for record in records
                    if record["prompt_id"] == prompt_id
                ],
                None
            )
            for prompt_id in args.prompts
        }

        save_json(
            logger.run_dir / "summary.json",
            summary
        )

        logger.export_csv()

        print("\nExperiment summary:")

        print(json.dumps(summary, indent=4))

        print(f"\nResults saved to: {logger.run_dir}")


if __name__ == "__main__":
    main()
