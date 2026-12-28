import argparse
import json
import random
import time

from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median

from PIL import Image

from src.dataset import (
    CornellDataset,
    CuratedCornellDataset
)
from src.resumption import (
    load_existing_records, 
    load_run_config, 
    get_latest_records, 
    get_pending_schedule
)

from src.logger import ExperimentLogger
from src.models.gemini import GeminiVLM
from src.diversity import DuplicateThresholds

from src.prompts import (
    load_prompt,
    get_prompt_ids,
    get_prompt_config
)

from src.experiment_processing import (
    process_prediction,
    empty_prediction,
    evaluate_prediction,
    IOU_THRESHOLD,
    ANGLE_THRESHOLD_DEG,
    ANGLE_TOLERANCE_DEG,
    LENGTH_TOLERANCE
)


def parse_args(argv=None):

    parser = argparse.ArgumentParser(
        description="VLM robotic grasping experiments"
    )

    parser.add_argument(
        "--model",
        default=None
    )

    parser.add_argument(
        "--dataset",
        default="data/curated"
    )

    parser.add_argument(
        "--dataset-type",
        choices=["cornell", "curated"],
        default="curated"
    )

    parser.add_argument(
        "--prompts",
        nargs="+",
        type=str.upper,
        choices=get_prompt_ids(),
        default=["SP01", "SP02", "SP03", "SP04"]
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=1
    )

    parser.add_argument(
        "--samples-per-object",
        type=int,
        default=None
    )

    parser.add_argument(
        "--objects",
        nargs="+",
        default=None
    )

    parser.add_argument(
        "--grasp-count",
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

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume an existing experimental run"
    )

    args = parser.parse_args(argv)

    for name in (
        "samples",
        "trials",
        "grasp_count"
    ):

        if getattr(args, name) < 1:
            parser.error(f"{name} must be positive")

    if (
        args.samples_per_object is not None
        and args.samples_per_object < 1
    ):
        parser.error(
            "--samples-per-object must be positive"
        )

    if len(set(args.prompts)) != len(args.prompts):
        parser.error("Duplicate prompt IDs")

    if (
        args.image_ids
        and args.samples_per_object is not None
    ):
        parser.error(
            "Choose image IDs or samples per object"
        )

    if args.dataset_type != "curated":

        if args.objects or args.samples_per_object:
            parser.error(
                "Object sampling requires curated data"
            )

        if any(
            get_prompt_config(p)["output_format"]
            == "four_corners"
            for p in args.prompts
        ):
            parser.error(
                "Object-conditioned prompts require "
                "the curated dataset"
            )

    if args.grasp_count > 1:

        for prompt_id in args.prompts:

            config = get_prompt_config(prompt_id)

            if config["output_format"] != "four_corners":
                parser.error(
                    "Multiple grasps require "
                    "four-corner prompts"
                )

    return args


def select_samples(
    dataset,
    sample_count,
    seed,
    image_ids=None,
    objects=None,
    samples_per_object=None
):

    available = list(dataset.samples)

    if objects:

        available_objects = {
            sample.get("object_name")
            for sample in available
        }

        unknown = set(objects) - available_objects

        if unknown:
            raise ValueError(
                f"Unknown objects: {sorted(unknown)}"
            )

        available = [
            sample for sample in available
            if sample.get("object_name") in objects
        ]

    rng = random.Random(seed)

    if image_ids is not None:

        if len(set(image_ids)) != len(image_ids):
            raise ValueError("Duplicate image IDs")

        lookup = {
            sample["image_id"]: sample
            for sample in available
        }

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

    if samples_per_object is not None:

        selected = []

        object_names = sorted({
            sample["object_name"]
            for sample in available
        })

        for object_name in object_names:

            group = [
                sample for sample in available
                if sample["object_name"] == object_name
            ]

            if samples_per_object > len(group):
                raise ValueError(
                    f"Insufficient samples for "
                    f"{object_name}: {len(group)}"
                )

            selected.extend(
                rng.sample(group, samples_per_object)
            )

        return selected

    if sample_count > len(available):
        raise ValueError(
            f"Requested {sample_count} samples, "
            f"but only {len(available)} are available"
        )

    return rng.sample(available, sample_count)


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


def run_trial(
    model,
    sample,
    prompt_id,
    trial,
    grasp_count=1
):

    start_time = time.perf_counter()

    prompt_config = get_prompt_config(prompt_id)
    output_format = prompt_config["output_format"]

    record = {
        "experiment_category": prompt_config["category"],
        "output_format": output_format,

        "image_id": sample["image_id"],
        "object_name": sample.get("object_name"),
        "image_width": None,
        "image_height": None,

        "model": model.model,
        "model_config": model.model_config.copy(),

        "prompt_id": prompt_id,
        "prompt_text": None,
        "trial": trial,

        "requested_grasp_count": grasp_count,

        "raw_response": None,
        "object": None,
        "grasp": None,
        "corners": None,
        "height_source": None,
        "center_error_px": None,
        "reasoning": None,

        "diversity": None,
        "accuracy": None,

        "latency_sec": None,
        "input_tokens": None,
        "output_tokens": None,
        "thinking_tokens": None,
        "total_tokens": None,

        "status": None,
        "valid": None,
        "error": None,
        "evaluation_error": None
    }

    stage = "preprocessing"

    try:

        with Image.open(sample["image_path"]) as source:
            image = source.convert("RGB")

        record["image_width"] = image.width
        record["image_height"] = image.height

        prompt = load_prompt(
            prompt_id=prompt_id,
            image_width=image.width,
            image_height=image.height,
            object_name=sample.get("object_name"),
            grasp_count=grasp_count
        )

        record["prompt_text"] = prompt

        stage = "inference"

        result = model.predict(image, prompt)

        record.update(asdict(result))

        stage = "prediction"

        if output_format == "unstructured":

            record["status"] = "unstructured"

        elif not result.raw_response.strip():

            record.update(
                empty_prediction(grasp_count)
            )

            record["status"] = "empty_response"
            record["valid"] = False
            record["error"] = "Empty model response"

        else:

            prediction = process_prediction(
                raw_response=result.raw_response,
                prompt_id=prompt_id,
                output_format=output_format,
                image_width=image.width,
                image_height=image.height,
                requested_grasp_count=grasp_count
            )

            record.update(prediction)

            record["valid"] = (
                record["status"] == "success"
            )

    except Exception as error:

        if stage == "preprocessing":

            record["status"] = "preprocessing_error"

        elif stage == "inference":

            record["status"] = "inference_error"

        else:

            record.update(
                empty_prediction(grasp_count)
            )

            record["status"] = "invalid_prediction"
            record["valid"] = False

        record["error"] = (
            f"{type(error).__name__}: {error}"
        )

    finally:

        # Evaluate completed structured responses,
        # including responses containing zero valid grasps.
        if (
            "grasps" in record
            and record["status"] not in {
                "preprocessing_error",
                "inference_error",
                "unstructured"
            }
        ):

            try:

                record["accuracy"] = evaluate_prediction(
                    record,
                    sample["annotation_path"]
                )

            except Exception as error:

                record["evaluation_error"] = (
                    f"{type(error).__name__}: {error}"
                )

        record["end_to_end_sec"] = (
            time.perf_counter() - start_time
        )

    return record


def calculate_summary(records, batch_time=None):

    statuses = Counter(
        record["status"]
        for record in records
    )

    def average(values):

        values = [
            value for value in values
            if value is not None
        ]

        return mean(values) if values else None

    def ratio(numerator, denominator):

        return (
            numerator / denominator
            if denominator
            else None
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
        if "grasps" in record
    ]

    evaluated = [
        record["accuracy"]
        for record in records
        if record.get("accuracy") is not None
    ]

    diversity = [
        record["diversity"]
        for record in structured
        if record.get("diversity") is not None
    ]

    requested = sum(
        record["requested_grasp_count"]
        for record in structured
    )

    returned = sum(
        record["returned_grasp_count"]
        for record in structured
    )

    valid = sum(
        record["valid_grasp_count"]
        for record in structured
    )

    successful = sum(
        result["successful_grasp_count"]
        for result in evaluated
    )

    evaluated_valid = sum(
        result["valid_grasp_count"]
        for result in evaluated
    )

    evaluated_requested = sum(
        result["requested_grasp_count"]
        for result in evaluated
    )

    unique = sum(
        result["unique_grasp_count"]
        for result in diversity
    )

    duplicates = sum(
        result["duplicate_grasp_count"]
        for result in diversity
    )

    successful_images = sum(
        result["image_success"]
        for result in evaluated
    )

    return {
        "total_trials": len(records),
        "status_counts": dict(statuses),

        # Structural performance
        "structured_trials": len(structured),

        "requested_grasps": requested,
        "returned_grasps": returned,
        "valid_grasps": valid,

        "invalid_grasps": returned - valid,

        "structural_validity": ratio(
            valid, returned
        ),

        "valid_grasp_yield": ratio(
            valid, requested
        ),

        "count_compliance_rate": average([
            record["count_compliant"]
            for record in structured
        ]),

        # Diversity performance
        "unique_grasps": unique,
        "duplicate_grasps": duplicates,

        "duplicate_rate": ratio(
            duplicates, valid
        ),

        "unique_grasp_yield": ratio(
            unique, requested
        ),

        # Accuracy performance
        "evaluated_trials": len(evaluated),

        "evaluation_errors": sum(
            record.get("evaluation_error") is not None
            for record in records
        ),

        "successful_grasps": successful,

        "grasp_precision": ratio(
            successful, evaluated_valid
        ),

        "successful_grasp_yield": ratio(
            successful, evaluated_requested
        ),

        "image_success_rate": ratio(
            successful_images, len(evaluated)
        ),

        "top_1_success_rate": average([
            result["top_1_success"]
            for result in evaluated
        ]),

        "mean_annotation_coverage": average([
            result["annotation_coverage"]
            for result in evaluated
        ]),

        "mean_best_iou": average([
            grasp["evaluation"]["best_iou"]
            for result in evaluated
            for grasp in result["grasps"]
            if grasp["valid"]
        ]),

        "mean_angular_error_deg": average([
            grasp["evaluation"][
                "best_iou_angular_error_deg"
            ]
            for result in evaluated
            for grasp in result["grasps"]
            if grasp["valid"]
        ]),

        # Computational performance
        "batch_time_sec": batch_time,

        "latency_observations": len(latencies),

        "mean_latency_sec": average(latencies),

        "median_latency_sec": (
            median(latencies)
            if latencies else None
        ),

        "token_observations": len(token_counts),

        "total_tokens": (
            sum(token_counts)
            if token_counts else None
        ),

        "mean_total_tokens": average(token_counts)
    }

def resume_experiment(run_dir):

    config = load_run_config(run_dir)

    records = load_existing_records(run_dir)

    pending = get_pending_schedule(
        config["schedule"],
        records
    )

    dataset_class = (
        CuratedCornellDataset
        if config["dataset_type"] == "curated"
        else CornellDataset
    )

    dataset = dataset_class(config["dataset"])

    sample_lookup = {
        sample["image_id"]: sample
        for sample in dataset.samples
    }

    schedule = [
        (
            sample_lookup[task["image_id"]],
            task["prompt_id"],
            task["trial"]
        )
        for task in pending
    ]

    logger = ExperimentLogger(
        resume_dir=run_dir
    )

    model = GeminiVLM(
        model=config["model"]
    )

    print("\nResuming experiment")
    print(f"Run ID: {logger.run_id}")
    print(f"Original tasks: {len(config['schedule'])}")
    print(f"Recorded attempts: {len(records)}")
    print(f"Pending tasks: {len(schedule)}")

    return (
        config,
        model,
        logger,
        schedule,
        records
    )

def main(argv=None):

    args = parse_args(argv)

    if args.resume is not None:

        (
            config,
            model,
            logger,
            schedule,
            records
        ) = resume_experiment(args.resume)

    else:

        dataset_class = (
            CuratedCornellDataset
            if args.dataset_type == "curated"
            else CornellDataset
        )

        dataset = dataset_class(args.dataset)

        samples = select_samples(
            dataset=dataset,
            sample_count=args.samples,
            seed=args.seed,
            image_ids=args.image_ids,
            objects=args.objects,
            samples_per_object=args.samples_per_object
        )

        model = GeminiVLM(model=args.model)

        logger = ExperimentLogger(
            results_dir=args.results_dir
        )

        schedule = [
            (sample, prompt_id, trial)
            for sample in samples
            for prompt_id in args.prompts
            for trial in range(1, args.trials + 1)
        ]

        rng = random.Random(args.seed)
        rng.shuffle(schedule)

        object_counts = Counter(
            sample.get("object_name") or "unknown"
            for sample in samples
        )

        config = {
            "run_id": logger.run_id,
            "model": model.model,
            "model_config": model.model_config,

            "dataset": args.dataset,
            "dataset_type": args.dataset_type,
            "object_counts": dict(object_counts),

            "prompts": args.prompts,
            "seed": args.seed,
            "samples": len(samples),
            "grasp_count": args.grasp_count,
            "trials_per_prompt": args.trials,
            "total_requests": len(schedule),

            "image_ids": [
                sample["image_id"]
                for sample in samples
            ],

            "schedule": [
                {
                    "image_id": sample["image_id"],
                    "object_name": sample.get("object_name"),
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
                "angle_tolerance_deg": ANGLE_TOLERANCE_DEG,
                "length_tolerance": LENGTH_TOLERANCE,
                "jaw_edges": [[1, 2], [3, 4]]
            },

            "diversity_thresholds": asdict(
                DuplicateThresholds()
            ),

            "accuracy_evaluation": {
                "iou_threshold": IOU_THRESHOLD,
                "iou_comparison": ">",
                "angle_threshold_deg": ANGLE_THRESHOLD_DEG,
                "angle_comparison": "<=",
                "iou_method": "continuous_polygon",
                "ground_truth_orientation": "first_edge",
                "prediction_orientation": "jaw_midpoints"
            }
        }

        save_json(
            logger.run_dir / "config.json",
            config
        )

        records = []

    grasp_count = config["grasp_count"]
    prompts = config["prompts"]
    object_counts = config["object_counts"]

    print("\nStarting experimental session")
    print(f"Run ID: {logger.run_id}")
    print(f"Model: {model.model}")
    print(f"Prompts: {prompts}")
    print(f"Grasps per request: {grasp_count}")
    print(f"Pending tasks: {len(schedule)}")
    print(f"Output: {logger.run_dir}\n")

    interrupted = False

    batch_start = time.perf_counter()

    try:

        for index, task in enumerate(
            schedule,
            start=1
        ):

            sample, prompt_id, trial = task

            print(
                f"[{index}/{len(schedule)}] "
                f"{sample['image_id']} | "
                f"{sample.get('object_name')} | "
                f"{prompt_id} | Trial {trial}",
                flush=True
            )

            record = run_trial(
                model=model,
                sample=sample,
                prompt_id=prompt_id,
                trial=trial,
                grasp_count=grasp_count
            )

            saved_record = logger.log(record)
            records.append(saved_record)

            accuracy = record.get("accuracy") or {}

            print(
                f"  Status: {record['status']} | "
                f"Valid: "
                f"{record.get('valid_grasp_count')} | "
                f"Successful: "
                f"{accuracy.get('successful_grasp_count')} | "
                f"Time: {record['end_to_end_sec']:.2f}s"
            )

            if record["error"]:
                print(f"  Error: {record['error']}")

            if record["evaluation_error"]:
                print(
                    "  Evaluation error: "
                    f"{record['evaluation_error']}"
                )

            if record["status"] == "inference_error":

                interrupted = True

                print(
                    "\nInference failed after retry handling. "
                    "Stopping to preserve API quota. "
                    "Resume this experiment later."
                )

                break

    except KeyboardInterrupt:

        interrupted = True
        print("\nExperiment interrupted.")

    finally:

        batch_time = (
            time.perf_counter() - batch_start
        )

        latest_records = get_latest_records(records)

        summary = calculate_summary(
            latest_records,
            batch_time=None
        )

        pending = get_pending_schedule(
            config["schedule"],
            records
        )

        summary["planned_trials"] = len(
            config["schedule"]
        )

        summary["recorded_attempts"] = len(records)

        summary["completed_tasks"] = (
            len(config["schedule"]) - len(pending)
        )

        summary["pending_tasks"] = len(pending)

        summary["session_time_sec"] = batch_time

        summary["interrupted"] = interrupted

        summary["experiment_complete"] = (
            len(pending) == 0
        )

        summary["attempt_status_counts"] = dict(
            Counter(
                record["status"]
                for record in records
            )
        )

        summary["by_prompt"] = {
            prompt_id: calculate_summary([
                record for record in latest_records
                if record["prompt_id"] == prompt_id
            ])
            for prompt_id in prompts
        }

        summary["by_object"] = {
            object_name: calculate_summary([
                record for record in latest_records
                if (
                    record.get("object_name") or "unknown"
                ) == object_name
            ])
            for object_name in object_counts
        }

        summary["by_prompt_and_object"] = {
            prompt_id: {
                object_name: calculate_summary([
                    record for record in latest_records
                    if record["prompt_id"] == prompt_id
                    and (
                        record.get("object_name")
                        or "unknown"
                    ) == object_name
                ])
                for object_name in object_counts
            }
            for prompt_id in prompts
        }

        save_json(
            logger.run_dir / "summary.json",
            summary
        )

        logger.export_csv()

        print("\nExperiment progress:")
        print(f"Completed: {summary['completed_tasks']}")
        print(f"Pending: {summary['pending_tasks']}")
        print(f"Attempts: {summary['recorded_attempts']}")
        print(f"Session time: {batch_time:.2f}s")
        print(f"\nResults saved to: {logger.run_dir}")


if __name__ == "__main__":
    main()
