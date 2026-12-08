# VLM-Grasping

Language-guided robotic grasp prediction and systematic evaluation of vision-language models through prompt engineering, deterministic geometric reconstruction, and reproducible experimentation.

## Overview

VLM-Grasping is an ongoing research project at the Manufacturing and Intelligent Systems (MIS) Lab at the University of Guelph, investigating the integration of vision-language models (VLMs) into robotic grasp planning.

The project explores how natural language instructions and visual information can be translated into geometric grasp representations, enabling robots to interpret human instructions and identify suitable object grasping configurations.

The current research focuses on systematically investigating how different prompting strategies influence grasp localization, geometric accuracy, prediction consistency, inference latency, and token consumption.

The framework currently utilizes Google Gemini for semantic reasoning and spatial localization, combined with deterministic geometric computation, automated experimentation, and ground-truth visualization.

## Research Objectives

- Investigate the capabilities and limitations of VLMs in robotic grasp prediction.
- Evaluate the influence of prompt engineering on grasp localization, accuracy, and consistency.
- Investigate pixel-based, normalized, contact-point, and four-corner spatial representations.
- Separate semantic reasoning from deterministic geometric computation.
- Develop a reproducible experimental framework for controlled prompting experiments.
- Benchmark predicted grasps against annotated ground-truth grasp rectangles.
- Investigate trade-offs between prediction accuracy, inference latency, and token consumption.
- Develop a model-independent framework for integrating and evaluating multiple VLMs.

## Methodology

The proposed approach separates semantic and spatial reasoning from deterministic geometric computation and quantitative evaluation.

```mermaid
flowchart TD
    A[RGB Image] --> D[Vision-Language Model]
    B[Natural Language Instruction] --> C[Prompt Configuration]
    C --> D
    D --> E[Raw Model Response]
    E --> F[JSON Parsing]
    F --> G[Spatial and Geometric Validation]
    G --> H[Deterministic Grasp Reconstruction]
    G --> L[Experiment Logger]
    H --> L
    H --> I[Grasp Visualization]
    H --> J[Ground-Truth Evaluation - Planned]
    K[Cornell Grasp Annotations] --> I
    K --> J
    D --> M[Inference Metadata]
    M --> L
    L --> N[Experimental Results]
    J --> O[Performance Analysis - Planned]
    N --> O
```

The VLM receives an RGB image and a natural language instruction and generates a structured spatial prediction.

The prediction is parsed, validated, and converted into a standardized geometric grasp representation consisting of:

- Grasp centre (x, y).
- Gripper closing orientation.
- Gripper opening width.
- Grasp rectangle height.
- Original predicted corner coordinates, where available.

The framework supports both direct geometric predictions and deterministic reconstruction from spatial coordinates.

The current controlled prompting experiments utilize a common four-corner grasp rectangle representation to maintain consistent output requirements across prompting strategies.

Original predicted corners are preserved for subsequent geometric evaluation and visualization.

## Prompt Engineering

### Preliminary Spatial Representation Experiments

Four initial prompting strategies were developed to investigate different spatial representations and reconstruction methods.

| ID | Strategy | Description |
|---|---|---|
| P1 | Basic zero-shot | Natural language grasp prediction without explicit output constraints |
| P2 | Structured pixel coordinates | Direct prediction of pixel-based grasp parameters |
| P3 | Structured normalized geometry | Direct geometric prediction using normalized coordinates |
| P4 | Normalized contact points | Contact-point prediction with deterministic geometric reconstruction |

These strategies established the preliminary infrastructure for structured VLM inference, coordinate conversion, and grasp reconstruction.

### Controlled Prompting Experiments

The current research utilizes a configuration-driven prompt inclusion matrix to systematically investigate the influence of individual and cumulative prompting instructions.

The initial cumulative prompting experiment investigates spoon grasping using four configurations.

| ID | Generate Grasp | Gravitational Centre | Contact Points | Handle Constraint |
|---|:---:|:---:|:---:|:---:|
| SP01 | Yes | — | — | — |
| SP02 | Yes | Yes | — | — |
| SP03 | Yes | Yes | Yes | — |
| SP04 | Yes | Yes | Yes | Yes |

All four configurations utilize a common output representation consisting of four ordered grasp rectangle corners in original image pixel coordinates.

The experimental design aims to isolate the influence of prompting instructions while maintaining consistent images, model selection, output representation, and evaluation criteria.

Additional prompting experiments are planned to investigate:

- Output restrictions and response efficiency.
- Action-oriented instruction wording.
- Object geometry and orientation awareness.
- Gripper-specific physical constraints.
- Human-guided and example-based prompting.
- Combined prompting strategies.

## Grasp Representation

The current experimental framework utilizes four ordered corner points to represent a two-dimensional parallel-jaw grasp rectangle.

```json
{
    "grasp": {
        "corners": [
            {"x": 250, "y": 265},
            {"x": 290, "y": 262},
            {"x": 292, "y": 292},
            {"x": 252, "y": 295}
        ]
    }
}
```

Deterministic geometric computation is used to derive the grasp centre, gripper closing orientation, opening width, and rectangle height.

The validation pipeline evaluates:

- JSON structure and numeric validity.
- Image coordinate boundaries.
- Corner uniqueness.
- Polygon ordering and convexity.
- Rectangle degeneracy.
- Adjacent-edge perpendicularity.
- Opposite-edge parallelism.
- Opposite-edge length consistency.

Approximate rectangular predictions are accepted within configurable geometric tolerances.

Structurally invalid predictions are recorded as experimental failures rather than silently corrected or discarded.

## Experimental Framework

The automated experimental pipeline supports:

- Configuration-driven prompting strategies.
- Reproducible dataset sampling.
- Explicit image selection.
- Multiple prompting configurations per image.
- Repeated inference trials.
- Seeded randomization of execution order.
- Structured prediction validation.
- Inference latency and end-to-end execution timing.
- Input, output, thinking, and total token tracking when available.
- Raw model response preservation.
- Experiment configuration and metadata logging.
- Automatic summary statistics.
- Automated comparison visualization.

Each experimental run produces an independent results directory.

```text
results/
└── <run_id>/
    ├── config.json
    ├── predictions.jsonl
    ├── predictions.csv
    ├── summary.json
    └── visualizations/
        └── <image_id>_trial_<number>.png
```

JSONL serves as the primary experimental record, preserving raw responses, structured predictions, original grasp corners, inference metadata, and failure information.

CSV provides a flattened representation suitable for statistical analysis and comparison.

## Dataset

The Cornell Grasping Dataset is utilized for preliminary experimentation and planned quantitative benchmarking.

The dataset provides:

- RGB images.
- Depth and point cloud data.
- Positive grasp annotations.
- Negative grasp annotations.

The current local dataset contains 896 RGB images and 885 positive grasp annotation files.

The initial cumulative prompting experiments utilize samples from the `data/cornell/04/` subset, with a particular focus on spoon grasping.

RGB images are provided to the VLM, while positive ground-truth grasp annotations are reserved for visualization and evaluation.

The framework automatically associates RGB images with their corresponding positive grasp annotation files.

## Preliminary Results

### Spatial Representation Experiments

Initial experiments were conducted using Gemini 3.6 Flash on Cornell sample `pcd0100`, containing a remote control.

The normalized contact-point approach produced an internally consistent grasp representation:

- Grasp centre: (281.60, 306.24) pixels.
- Contact separation: 39.68 pixels.
- Gripper closing orientation: 0 degrees.
- Centre consistency error: 0.00 pixels.

Preliminary observations motivated further investigation into structured spatial representations and deterministic geometric reconstruction.

### Cumulative Prompting Experiments

An initial controlled prompting experiment was conducted using Gemini 3.6 Flash on Cornell sample `pcd0401`, containing a spoon with six positive grasp annotations.

| Prompt | Structural Status | Grasp Centre (px) | Latency (s) | Total Tokens |
|---|---|---|---:|---:|
| SP01 | Invalid | — | 33.61 | 2,331 |
| SP02 | Valid | (452.5, 276.0) | 7.81 | 2,044 |
| SP03 | Valid | (431.5, 278.0) | 10.30 | 2,410 |
| SP04 | Valid | (271.0, 278.5) | 11.61 | 2,991 |

Experiment summary:

| Metric | Result |
|---|---:|
| Images evaluated | 1 |
| Prompt configurations | 4 |
| Total inference trials | 4 |
| Structurally valid predictions | 3 |
| Structural validity rate | 75.0% |
| Mean inference latency | 15.83 s |
| Median inference latency | 10.95 s |
| Total batch execution time | 63.36 s |
| Total tokens | 9,776 |
| Mean tokens per inference | 2,444 |

Qualitative observations:

- SP01 generated coordinates outside the original image boundaries.
- SP02 produced a geometrically valid grasp rectangle with poor object localization.
- SP03 produced a geometrically valid grasp near the spoon bowl but outside the annotated grasp regions.
- SP04 localized the spoon handle and partially overlapped a positive ground-truth grasp annotation.

These observations demonstrate the importance of distinguishing structural output validity from geometric grasp accuracy.

The results represent individual inference trials and do not establish statistically significant differences between prompting strategies.

## Grasp Visualization

### Preliminary Contact-Point Reconstruction

![Reconstructed grasp prediction](docs/images/pcd0100_grasp.png)

### Controlled Prompting Comparison

![Cumulative prompting comparison](docs/images/pcd0401_prompt_comparison.png)

The visualization framework supports:

- Original predicted grasp rectangles.
- Reconstructed grasp rectangles.
- Grasp centres and closing axes.
- Positive ground-truth grasp annotations.
- Side-by-side prompting comparisons.
- Invalid prediction diagnostics.
- Inference latency and token metadata.

Visualization conventions for the current experimental framework:

| Colour | Representation |
|---|---|
| Blue | VLM-predicted grasp rectangle |
| Green (dashed) | Ground-truth grasp rectangles |
| Red | Predicted grasp centre |
| Orange (dashed) | Gripper closing axis |

Comparison figures are generated automatically from saved experimental records without requiring additional VLM inference.

## Evaluation

The proposed quantitative evaluation framework will utilize:

| Metric | Purpose | Status |
|---|---|---|
| Structural validity | Evaluate spatial and geometric output validity | Implemented |
| Inference latency | Measure model response time | Implemented |
| End-to-end latency | Measure prediction pipeline execution time | Implemented |
| Token consumption | Measure model token usage | Implemented |
| Centre consistency error | Evaluate internal contact-point consistency | Implemented for P4 |
| Intersection over Union (IoU) | Measure spatial overlap with ground truth | Planned |
| Angular error | Measure grasp orientation agreement | Geometry utility implemented |
| Grasp detection accuracy | Measure benchmark grasp success rate | Planned |
| Prediction consistency | Evaluate variation across repeated trials | Planned |

The proposed grasp detection criterion requires a prediction to satisfy both:

- Intersection over Union greater than 0.25.
- Angular error less than 30 degrees.

Both conditions must be satisfied against the same positive ground-truth grasp annotation.

The framework distinguishes between structural prediction validity, benchmark grasp accuracy, and physical robotic grasp success.

Physical grasp stability cannot be established solely from RGB imagery or two-dimensional geometric agreement.

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core implementation and experimental automation |
| Google Gen AI SDK | Multimodal model inference |
| Gemini | Semantic reasoning and spatial localization |
| NumPy | Numerical computation |
| OpenCV | Image processing and preliminary visualization |
| Matplotlib | Grasp visualization and experimental comparison |
| Pillow | RGB image loading and processing |
| JSON / JSONL | Configuration and structured experimental logging |
| CSV | Experimental data analysis |
| Cornell Grasping Dataset | Ground-truth benchmarking |

## Getting Started

### Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate

pip install google-genai python-dotenv pillow numpy opencv-python matplotlib
```

### API Configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.6-flash
```

### Dataset Configuration

Place the Cornell Grasping Dataset under:

```text
data/cornell/
```

### Run a Preliminary Experiment

```bash
python -m experiments.run_experiment \
    --model gemini-3.6-flash \
    --dataset data/cornell/04 \
    --image-ids pcd0401 \
    --prompts SP01 SP02 SP03 SP04 \
    --trials 1 \
    --seed 42
```

### Run a Sampled Experiment

```bash
python -m experiments.run_experiment \
    --model gemini-3.6-flash \
    --dataset data/cornell/04 \
    --prompts SP01 SP02 SP03 SP04 \
    --samples 10 \
    --trials 1 \
    --seed 42
```

The sampling seed controls dataset selection and experiment execution order. It does not guarantee deterministic VLM responses.

### Visualize Experimental Results

```bash
python -m experiments.visualize_run \
    --run-dir results/<run_id> \
    --columns 2
```

### Visualize Selected Prompting Strategies

```bash
python -m experiments.visualize_run \
    --run-dir results/<run_id> \
    --prompts SP02 SP03 SP04 \
    --columns 3
```

### Run Tests

The framework utilizes independent component and integration tests to validate functionality before conducting live inference experiments.

```bash
python test_geometry.py
python test_prediction.py
python test_corner_prediction.py
python test_prompt_matrix.py
python test_logger.py
python test_logger_metadata.py
python test_experiment_runner.py
python test_matrix_integration.py
python test_annotations.py
python test_visualization.py
python test_visualize_run.py
```

These tests validate geometric reconstruction, prediction parsing, prompt generation, experiment orchestration, metadata logging, annotation loading, and visualization without requiring additional API inference.

## Research Affiliation

**Manufacturing and Intelligent Systems (MIS) Lab**

School of Engineering, University of Guelph

Research supervised by Dr. Sheng Yang.

## Project Status

This repository is under active development as part of ongoing undergraduate research in language-guided robotic manipulation, vision-language models, and intelligent manufacturing.

The current research phase focuses on controlled prompt engineering experiments, reproducible VLM evaluation, and the development of a quantitative grasp benchmarking framework.
