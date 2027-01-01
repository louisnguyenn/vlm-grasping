# Repository Guidelines

## Purpose and ownership

This repository supports controlled VLM robotic grasping research at the MIS Lab. Prioritize scientific correctness, reproducibility and timely experimental results over architectural polish. The researcher owns hypotheses, experimental design and interpretation; the agent implements approved software changes.

## Structure and conventions

Keep reusable Python in `src/`, model adapters in `src/models/`, deterministic geometry in `src/geometry.py`, response standardization in `src/prediction.py`, and orchestration in `experiments/`. Prompt templates live in `prompts/`, the prompt matrix in `configs/`, tests in `tests/` (check for legacy scripts), and research notes in `docs/`. Use four spaces, snake_case functions and variables, PascalCase classes and UPPER_CASE constants. Follow existing interfaces and formatting. Avoid unrelated refactors and unnecessary dependencies.

## Research invariants

- Do not change prompt wording, model settings, dataset membership or labels, sampling, coordinate conventions, geometry tolerances, duplicate thresholds, evaluation criteria or aggregation denominators without explicit approval.
- Preserve original raw responses, predicted corners and historical run records. Never silently repair invalid predictions, discard poor model responses or overwrite original experimental results.
- Benchmark success requires IoU > 0.25 and angular error <= 30 degrees against the same positive annotation. Cornell first-edge orientation and predicted jaw-midpoint closing orientation differ; preserve the established conversion.
- Distinguish structural validity, benchmark matches and physical grasp success. Preserve undefined metrics as null where appropriate.
- Deduplicate task-level analysis by (image_id, prompt_id, trial) within a run; retain attempt history. Retry infrastructure failures, not completed invalid model outputs.
- Label post-hoc analyses separately. Never present hypothetical, synthetic or unexecuted results as observations.

## Local workflow

Run commands from the repository root using the existing `.venv` when available. No separate build step. Check relevant source and existing tests before editing. For small changes, implement directly within the requested scope; for changes affecting scientific methodology, present the proposed change and wait for approval.

Run only relevant offline tests and minimal integration checks. Use saved records, mocks or synthetic fixtures. Historical test scripts may invoke live Gemini: inspect before executing and avoid unrestricted test discovery. Do not call Gemini, run live experiments, access network services, install dependencies, or consume API credits without explicit approval.

Keep `.env`, credentials, local datasets and generated results out of Git. Never print or transmit secrets. Do not modify existing run directories without explicit approval; write exploratory outputs to a separate location. Do not commit, push, delete user files or change branches unless requested. Preserve unrelated working-tree changes.

## Verification and handoff

Check the requested behavior, including important failure cases. Run `git diff --check` and relevant offline checks. Report changed files, observed test results, any untested behavior, assumptions, scientific implications and blockers. Cite file/function locations for important calculations. For visual changes, generate a local example from saved data when authorized. Stop after the requested task; do not start the next experiment automatically.

Use short imperative Git commit subjects when asked to commit. For experimental findings report model, images, prompt IDs, grasp count, trials, seed and evaluation criteria. Keep README usage instructions synchronized with verified CLI behavior.
