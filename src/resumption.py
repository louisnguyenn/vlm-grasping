import json

from pathlib import Path


RETRYABLE_STATUSES = {
    "inference_error",
    "preprocessing_error"
}


def task_key(record):
    """Return the unique identity of an experimental task."""

    return (
        record["image_id"],
        record["prompt_id"],
        record["trial"]
    )


def load_existing_records(run_dir):
    """Load previously recorded experimental attempts."""

    path = Path(run_dir) / "predictions.jsonl"

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def load_run_config(run_dir):
    """Load the original experimental configuration."""

    path = Path(run_dir) / "config.json"

    with path.open("r", encoding="utf-8") as file:

        return json.load(file)


def get_latest_records(records):
    """Select the latest recorded attempt for each task."""

    latest = {}

    for record in records:

        latest[task_key(record)] = record

    return list(latest.values())


def get_completed_tasks(records):
    """Identify tasks that should not be executed again."""

    return {
        task_key(record)
        for record in get_latest_records(records)
        if record["status"] not in RETRYABLE_STATUSES
    }


def get_pending_schedule(schedule, records):
    """Return unfinished and retryable experimental tasks."""

    completed = get_completed_tasks(records)

    return [
        task
        for task in schedule
        if task_key(task) not in completed
    ]
