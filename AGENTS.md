# Repository Guidelines

## Project Structure

Keep reusable Python code in `src/`. Model adapters live in `src/models/`. Use `prediction.py` to standardize model responses and `geometry.py` for deterministic grasp calculations. Keep experiment orchestration and visualization commands in `experiments/`.

Store prompt templates in `prompts/` and configure controlled comparisons in `configs/prompt_matrix.json`. Root-level `test_*.py` scripts exercise individual modules and integrations. Research notes and comparison images live in `docs/` and `docs/images/`.

## Local Setup and Experiments

Run commands from the repository root. There is no separate build step.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install google-genai python-dotenv pillow numpy opencv-python matplotlib
```

For live inference, set `GEMINI_API_KEY` and `GEMINI_MODEL` in a local `.env` file. Place Cornell data under `data/cornell/`. Keep credentials, datasets, and generated `results/` out of Git.

Compare two prompts on one spoon image with a single trial each.

```bash
python -m experiments.run_experiment --model gemini-3.6-flash \
  --dataset data/cornell/04 --image-ids pcd0401 \
  --prompts SP01 SP02 --trials 1 --seed 42
```

The seed controls sampling and execution order. Model responses can still vary.

## Coding Style

Use four spaces for indentation, `snake_case` for functions and variables, `PascalCase` for classes, and `UPPER_CASE` for constants. Follow nearby formatting. No repository-wide formatter or linter is configured.

## Testing

Use standalone Python scripts with assertions. Name new tests `test_<component>.py`. Run relevant checks directly without live inference.

- `python test_geometry.py` checks rectangle validation and reconstruction.
- `python test_prompt_matrix.py` checks prompt generation.
- `python test_matrix_integration.py` checks how prompt configurations work together.

Cover valid and malformed predictions when changing validation. Preserve invalid responses as logged failures. No coverage threshold is configured.

## Commits and Pull Requests

Follow the short, lowercase imperative subjects in Git history, such as `add comparison image`. In pull requests, explain the change and list tests run. Link related issues when available. For visualization changes, include a comparison image. For experimental findings, report the model, image IDs, prompt IDs, trial count, and seed.
