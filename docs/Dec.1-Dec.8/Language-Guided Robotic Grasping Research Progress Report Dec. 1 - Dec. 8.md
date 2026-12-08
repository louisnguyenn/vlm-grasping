## Dec. 1 - Dec. 8 Progress Documentation and Notes

Objective: Investigate different prompting techniques using the same VLM, dataset and controlled model settings. Investigate whether combining effective instructions improves grasp detection accuracy and computational efficiency. Compare different VLMs using identical prompts, images and evaluation criteria.

Learning goals:
![[Pasted image 20261205132233.png]]

Target software architecture:
![](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system%2C%20BlinkMacSystemFont%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20sans-serif%22%20font-weight%3D%22430%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(255%2C%20255%2C%20255\)%22%20viewBox%3D%220%200%20340%20435%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%225%22%20y%3D%228%22%20width%3D%22104%22%20height%3D%2247%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%2257%22%20y%3D%2227%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20font-weight%3D%22600%22%20fill%3D%22currentColor%22%3EPrompt%20matrix%3C%2Ftext%3E%3Ctext%20x%3D%2257%22%20y%3D%2242%22%20text-anchor%3D%22middle%22%20font-size%3D%229%22%20fill%3D%22currentColor%22%3E39%20configurations%3C%2Ftext%3E%3Crect%20x%3D%22118%22%20y%3D%228%22%20width%3D%22104%22%20height%3D%2247%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2227%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20font-weight%3D%22600%22%20fill%3D%22currentColor%22%3ECornell%20dataset%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%2242%22%20text-anchor%3D%22middle%22%20font-size%3D%229%22%20fill%3D%22currentColor%22%3E30%E2%80%9350%20images%3C%2Ftext%3E%3Crect%20x%3D%22231%22%20y%3D%228%22%20width%3D%22104%22%20height%3D%2247%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22283%22%20y%3D%2227%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20font-weight%3D%22600%22%20fill%3D%22currentColor%22%3EModel%20settings%3C%2Ftext%3E%3Ctext%20x%3D%22283%22%20y%3D%2242%22%20text-anchor%3D%22middle%22%20font-size%3D%229%22%20fill%3D%22currentColor%22%3EControlled%20variables%3C%2Ftext%3E%3Cpath%20d%3D%22M57%2055%20V70%20H283%20V55%20M170%2055%20V88%22%20stroke%3D%22currentColor%22%20opacity%3D%22.5%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%2238%22%20y%3D%2288%22%20width%3D%22264%22%20height%3D%2248%22%20rx%3D%227%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%233b82f6%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22107%22%20font-size%3D%2212%22%20font-weight%3D%22600%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EAutomated%20experiment%20runner%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22123%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3Erun_experiment.py%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20136%20v19%22%20stroke%3D%22currentColor%22%20opacity%3D%22.5%22%2F%3E%3Crect%20x%3D%2238%22%20y%3D%22155%22%20width%3D%22264%22%20height%3D%2248%22%20rx%3D%227%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22174%22%20font-size%3D%2212%22%20font-weight%3D%22600%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EVLM%20inference%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22190%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EGemini%20%2F%20future%20models%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20203%20v19%22%20stroke%3D%22currentColor%22%20opacity%3D%22.5%22%2F%3E%3Crect%20x%3D%2238%22%20y%3D%22222%22%20width%3D%22264%22%20height%3D%2248%22%20rx%3D%227%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22241%22%20font-size%3D%2212%22%20font-weight%3D%22600%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EParsing%20and%20geometric%20reconstruction%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22257%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EFour%20corners%20%E2%86%92%20standardized%20grasp%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20270%20v19%22%20stroke%3D%22currentColor%22%20opacity%3D%22.5%22%2F%3E%3Crect%20x%3D%2238%22%20y%3D%22289%22%20width%3D%22264%22%20height%3D%2248%22%20rx%3D%227%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%233b82f6%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22308%22%20font-size%3D%2212%22%20font-weight%3D%22600%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EExperiment%20logger%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22324%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3ERaw%20responses%2C%20predictions%2C%20latency%2C%20tokens%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20337%20v19%22%20stroke%3D%22currentColor%22%20opacity%3D%22.5%22%2F%3E%3Cpath%20d%3D%22M170%20356%20H57%20V375%20M170%20356%20H283%20V375%20M170%20356%20V375%22%20stroke%3D%22currentColor%22%20opacity%3D%22.5%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%225%22%20y%3D%22375%22%20width%3D%22104%22%20height%3D%2247%22%20rx%3D%226%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%2257%22%20y%3D%22394%22%20font-size%3D%2211%22%20font-weight%3D%22600%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EAccuracy%3C%2Ftext%3E%3Ctext%20x%3D%2257%22%20y%3D%22409%22%20font-size%3D%229%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EIoU%20%C2%B7%20Angle%3C%2Ftext%3E%3Crect%20x%3D%22118%22%20y%3D%22375%22%20width%3D%22104%22%20height%3D%2247%22%20rx%3D%226%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22394%22%20font-size%3D%2211%22%20font-weight%3D%22600%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EEfficiency%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22409%22%20font-size%3D%229%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3ELatency%20%C2%B7%20Tokens%3C%2Ftext%3E%3Crect%20x%3D%22231%22%20y%3D%22375%22%20width%3D%22104%22%20height%3D%2247%22%20rx%3D%226%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.08%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%22283%22%20y%3D%22394%22%20font-size%3D%2211%22%20font-weight%3D%22600%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EVisualization%3C%2Ftext%3E%3Ctext%20x%3D%22283%22%20y%3D%22409%22%20font-size%3D%229%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EGrasp%20overlays%3C%2Ftext%3E%3C%2Fsvg%3E)

Logger implementation:
Purpose: reconstructing JSONL format to CSV representation for comparison and mathematical calculations
- Flatten nested data to csv representation
- log experimental records in dictionary
- regenerate/reconstruct CSV file

	Design decisions and limitations:
	
![[Pasted image 20261205131252.png]]

Limitations: does not validate experimental record schema, relies on experiment runner for completed and correct data, no concurrent writes

Token usage tracking
Tokens: units of information processed by a LLM

![[Pasted image 20261205132545.png]]

Live inference implementation:
- build model-independent inference interface for benchmarking VLMs in robotic grasping
- interface captures generated predictions, inference latency and token consumptions
- evaluate trade-offs between inference latency and accuracy
- evaluate token consumptions / computational efficiency across prompting strategies

Inference latency vs. end-to-end latency

![[Pasted image 20261206183524.png]]

![[Pasted image 20261206183544.png]]

Planning the automated experiment runner

![[mermaid-diagram.png]]

Implementing run_experiment:
- parameterization: separate experimental configurations from implementation to a command-line argument, allowing researchers to conduct different experiments using the same software

```
python -m experiments.run_experiment --prompts P2 P3 P4
```

- reproducible random sampling: use a random seed to initialize a random number generator. using the same seed and same order dataset allows us to reproduce the same sample selection
- explicit image selection: selects specific images for testing (e.g. spoons)

```
python -m experiments.run_experiment \
    --dataset data/cornell/04 \
    --image-ids pcd0401 pcd0402 \
    --prompts P4
```

- experimental scheduling: generates every combination of images, prompts, and trials - cartesian product
	e.g. two images, two prompts, and two trials produce eight experimental requests

![[Pasted image 20261206185000.png]]

why randomize execution order?
- API demand at different times of the day
- if API experiences high demand in the afternoon, it might seem slower than it actually is and the prompting strategy itself is not responsible for the slower time

- handling experimental failures: the runner distinguishes possible outcomes for API failure that is checked and validated in the code. note a successful prediction does not mean an accurate grasp

![[Pasted image 20261206185302.png]]

Mock testing: simulating external API requests for testing without token / API usage
	outputs a predetermined response, allows us to simulate successful responses, malformed responses, empty responses, and API failures without depending on an external service

Four-corner representation

![[Pasted image 20261206202320.png]]

G = {P1, P2, P3, P4}

P_i = (x_i, y_i,)

Grasp center:

C = (P1 + P2 + P3 + P4) / 4

x_c = (x1 + x2 + x3 +x4) / 4

y_c = (y1 + y2 + y3 +y4) / 4

Gripper contact centres:

C1 = (P1 + P2) / 2

C2 = (P3 + P4) / 2

Grasp width:

w = ||C2 - C1|| (magnitude of the contact centres)

Grasp height:

h = (||P2 - P1|| + ||P4 - P3||) / 2

Grasp orientation:

d_vector = C2 - C1

angle: theta = tan(d_y, d_x)

Separation of concerns principle:
- `parser.py` handles the structure of the model response.
- `geometry.py` handles mathematical correctness. (ONLY verifies if the prediction is a mathematically correct grasp rectangle)
- `prediction.py` coordinates parsing, validation and standardization.
- `logger.py` handles data persistence.

each module has a clear responsibility

Configuration-driven experimentation:
- propose prompt configurations instead of fixed/hard-coded prompting

```
{
    "SP01": {
        "category": "cumulative",
        "instructions": [
            "Generate grasp."
        ],
        "output_format": "four_corners"
    },
    "SP02": {
        "category": "cumulative",
        "instructions": [
            "Generate grasp.",
            "Identify the estimated gravitational center of the spoon."
        ],
        "output_format": "four_corners"
    }
}
```

- allows us to introduce new prompting strategies through configuration instead of modifying Python code

new proposed architecture for controlled prompting:
![[Pasted image 20261207144609.png]]

experiment 1 - cumulative prompt development
objective: investigate whether progressively including spatial reasoning and object-specific instructions improves grasp prediction performance

Ablation study: adding, removing, or modifying specific components to investigate their contribution to overall system performance
- in this case, we are incrementally adding more spatial reasoning and object-specific instructions to evaluate grasp prediction performance

independent vs. controlled. vs dependent variables
- independent variable: what you change - input, prompting techniques and strategies
- dependent variable: what you measure - output, grasp accuracy, IoU, latency
	- controlled variable: what must be the same - standardization, consistency e.g. VLM (Gemini), input images, output representation

Smoke test: small experiment designed to verify that the system functions under real operating conditions without committing a huge amount of resources (API usage, tokens)

Three distinct levels of validation:

![[Pasted image 20261208111013.png]]

