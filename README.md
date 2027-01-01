# VLM-Grasping

Language-guided robotic grasp prediction and systematic evaluation of vision-language models (VLMs) through controlled prompting, deterministic geometry and reproducible experimentation.

## Overview

Ongoing undergraduate research at the Manufacturing and Intelligent Systems (MIS) Lab, University of Guelph, supervised by Dr. Sheng Yang. The current phase investigates how object-conditioned prompting affects 2D parallel-jaw grasp prediction using Google Gemini and Cornell grasp annotations.

## Research objectives

- Compare prompting strategies under controlled experimental conditions.
- Investigate spatial representations, grasp localization, orientation and geometric validity.
- Evaluate single- and multiple-grasp predictions against positive annotations.
- Measure accuracy, diversity, latency and token consumption.
- Establish a reusable framework for future cross-model comparisons.

## Methodology

```mermaid
flowchart TD
    A[RGB image] --> C[VLM inference]
    B[Object-conditioned prompt] --> C
    C --> D[Raw response and metadata]
    D --> E[Parsing and geometry validation]
    E --> F[Standardized grasps]
    F --> G[Diversity analysis]
    F --> H[Accuracy evaluation]
    I[Cornell positive annotations] --> H
    D --> J[Experiment records]
    E --> J
    G --> J
    H --> J
    J --> K[Summaries and visualization]
```

The model predicts ordered rectangle corners. Deterministic geometry derives the centre, closing orientation, opening width and jaw length. Original corners are retained for continuous polygon IoU and visualization. Invalid predictions remain recorded failures; they are not silently repaired.

## Prompt engineering

Historical development prompts P1–P4 investigated unstructured output, pixel geometry, normalized geometry and normalized contact points. The current SP matrix is object-conditioned and cumulative:

| ID | Generate grasp | Gravitational centre | Contact points | Graspable region |
|---|:---:|:---:|:---:|:---:|
| SP01 | Yes | — | — | — |
| SP02 | Yes | Yes | — | — |
| SP03 | Yes | Yes | Yes | — |
| SP04 | Yes | Yes | Yes | Yes |

All current configurations use ordered corners in original image pixel coordinates. SP04 previously used a spoon-specific handle instruction; historical SP results are not directly interchangeable with the current matrix. Multiple-grasp requests are supported with a separate array output template. Prompt wording, model, image set, grasp count and evaluation criteria must be controlled within each comparison.

Single-grasp response example:

```json
{"grasp":{"corners":[{"x":250,"y":265},{"x":290,"y":262},{"x":292,"y":292},{"x":252,"y":295}]}}
```

Corners 1–2 and 3–4 represent opposing jaw edges. Validation checks numeric finiteness, bounds, uniqueness, convex ordering, nondegeneracy, approximate perpendicularity, parallelism and opposite-edge length consistency. Default angular and relative length tolerances are 15 degrees and 20%.

## Dataset

Cornell RGB images are supplied to the VLM; positive annotations are reserved for evaluation. The original local collection contains 885 matched RGB/positive-annotation pairs. The curated subset contains 47 matched samples:

| Directory label | Images |
|---|---:|
| cup | 12 |
| mango | 20 |
| scissor | 8 |
| spatula | 7 |
| Total | 47 |

The directory labels are provisional: `pcd0401` appears spoon-like despite its spatula label. Audit labels before the full benchmark. The scissor label is rendered as “pair of scissors” in prompts. The pilot uses two images per category; the full subset is imbalanced, so report both pooled and category-level results.

## Evaluation

A grasp matches if continuous polygon IoU is strictly greater than 0.25 and angular error is at most 30 degrees against the **same** positive annotation. Orientation is periodic over 180 degrees. Cornell orientation is derived from its first edge; predicted closing orientation is derived from opposing jaw midpoints. Continuous polygon IoU differs from rasterized implementations.

| Metric | Definition |
|---|---|
| Structural validity | Valid grasps / returned grasps |
| Valid yield | Valid grasps / requested grasps |
| Count compliance | Fraction of responses returning the requested count |
| Grasp precision | Matched grasps / valid grasps |
| Successful yield | Matched grasps / requested grasps |
| Image success | At least one matched grasp per evaluated request |
| Top-1 success | First returned grasp matches |
| Annotation coverage | Distinct matched positive annotations / available positive annotations |
| Mean best IoU | Mean maximum IoU over valid predictions |
| Angular error | Error against the highest-IoU annotation, not necessarily the successful match |
| Diversity | Unique/duplicate counts and pairwise geometric differences |
| Efficiency | Successful-call latency, end-to-end time and reported tokens |

Duplicate detection uses provisional thresholds of 5 pixels centre distance, 5 degrees orientation difference and 10% relative width/height difference. Greedy grouping is order-dependent. Undefined ratios are not treated as zero. Positive annotations are not exhaustive; benchmark agreement does not demonstrate physical grasp stability.

## Pilot results (December 2026 – January 2027)

Run `20261228T150959Z_94ede557`: Gemini `gemini-3.6-flash`, eight images, four prompts, one requested grasp, one trial per combination, seed 42. All 32 tasks completed across resumed sessions. Latest task records were selected by image ID, prompt ID and trial; 16 historical infrastructure failures were excluded from accuracy calculations.

| Prompt | Valid / 8 | Matched / 8 | Accuracy | Mean best IoU | Mean latency (s) | Mean tokens |
|---|---:|---:|---:|---:|---:|---:|
| SP01 | 6 | 3 | 37.5% | 0.324 | 63.10 | 2509 |
| SP02 | 6 | 2 | 25.0% | 0.273 | 75.66 | 2342 |
| SP03 | 5 | 2 | 25.0% | 0.342 | 49.85 | 2552 |
| SP04 | 7 | 2 | 25.0% | 0.293 | 44.59 | 2370 |

Overall: 24/32 structurally valid (75%), 9/32 matched (28.125%), 9/24 valid grasps matched (37.5% precision), 32/32 count compliant, 78,191 observed tokens.

| Object label | Valid / 8 | Matched / 8 |
|---|---:|---:|
| cup | 8 | 3 |
| mango | 7 | 4 |
| scissor | 4 | 0 |
| spatula | 5 | 2 |

Seven of eight invalid predictions had out-of-bounds y coordinates; one failed perpendicularity validation. Qualitative examples also show off-object localization, orientation disagreement and annotated-region mismatch. A possible normalized-coordinate interpretation is an exploratory hypothesis, not an established cause or a correction to the pilot.

The basic prompt achieved one more match than each other prompt. This small, single-trial pilot does not establish superiority. Some images were used during development; latency is confounded by changing API demand and generation defaults were not explicitly pinned. Historical failures and wrapper retries are not equivalent to total API calls.

### Historical development results

The earlier spoon-specific four-prompt experiment on `pcd0401` produced 3/4 structurally valid predictions, mean latency 15.83 s and 9,776 tokens. The earlier contact-point experiment on `pcd0100` produced centre (281.60, 306.24), contact separation 39.68 px and centre consistency error 0 px. These are development observations, not benchmark accuracy estimates.

![Historical contact-point reconstruction](docs/images/pcd0100_grasp.png)

![Historical spoon prompt comparison](docs/images/pcd0401_prompt_comparison.png)

## Repository layout

```text
src/                 Dataset, prompts, parsing, geometry, evaluation,
                     diversity, logging, resumption and visualization
src/models/          VLM adapters
experiments/         Experiment and visualization commands
configs/             Prompt matrix
prompts/             Output templates
tests/               Component and integration checks
docs/                Research notes and comparison figures
data/                Local datasets (not committed)
results/             Local experimental records (not committed)
```

## Getting started

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install google-genai python-dotenv pillow numpy opencv-python matplotlib shapely
```

Create a local `.env` containing `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-3.6-flash`. Never commit credentials. Place curated Cornell samples in `data/curated/<object>/` and original data in `data/cornell/`.

### Run the balanced pilot configuration

```bash
python -m experiments.run_experiment \
  --model gemini-3.6-flash --dataset data/curated --dataset-type curated \
  --samples-per-object 2 --prompts SP01 SP02 SP03 SP04 \
  --grasp-count 1 --trials 1 --seed 42 --results-dir results/pilot
```

The seed controls sampling and execution order, not deterministic model responses. The full 47-image single-grasp benchmark uses `--samples 47` instead of `--samples-per-object 2` (188 requests). Obtain approval for live runs and quota usage first.

### Resume an experiment

```bash
python -m experiments.run_experiment --resume results/pilot/20261228T150959Z_94ede557
```

Resumption preserves completed responses, including invalid predictions, and retries infrastructure failures. The Gemini adapter spaces requests and uses bounded retries. Keep prompt templates, data and evaluation settings unchanged when resuming; automatic compatibility checks are not established.

### Visualize saved predictions

```bash
python -m experiments.visualize_run \
  --run-dir results/pilot/20261228T150959Z_94ede557 \
  --columns 2 --show-metrics --show-invalid
```

Blue rectangles represent predictions, dashed green rectangles positive annotations, red dots centres and dashed orange lines closing axes; duplicate styling distinguishes repeated grasps. Historical attempts may appear until visualization deduplication is applied. Structural status must not be confused with benchmark success. Detailed accuracy overlays are a pending improvement.

### Results and offline checks

Each run contains `config.json`, `predictions.jsonl`, `predictions.csv`, `summary.json` and optional `visualizations/`. JSONL preserves raw responses and per-annotation comparisons under `accuracy.grasps[].evaluation.comparisons`. CSV retains recorded attempts; deduplicate before task-level analysis. Summaries use latest task outcomes. Wrapper retries are not individually represented as trial records.

Run targeted offline checks, for example:

```bash
python -m unittest tests.test_object_prompts tests.test_multi_grasp_prediction
python -m unittest tests.test_evaluation
```

Verify module names against the checkout. Avoid unrestricted test discovery: historical scripts may call live Gemini. Use synthetic fixtures or saved records for verification.

## Next research steps

1. Audit curated object labels and annotation conventions.
2. Inspect per-annotation comparisons and conduct a separate offline normalized-coordinate investigation.
3. Finalize prompt configurations and evaluation protocol with the supervisor.
4. Conduct the full single-grasp benchmark, then investigate repetitions, multiple grasps and cross-model comparisons as resources permit.

## Research affiliation

Manufacturing and Intelligent Systems (MIS) Lab · School of Engineering · University of Guelph

Supervisor: Dr. Sheng Yang
