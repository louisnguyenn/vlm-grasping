**Objective: refactor software to receive object-specific grasp predictions**

Updated prompting strategies:

Prompting framework now supports
```
load_prompt("SP03", 640, 480, object_name="mango")
```

Generates:
```
Generate a grasp for the mango.
Estimate the pixel point of the gravitational center of the mango.
Identify contact points for the mango.
```

Whereas:
```
load_prompt("SP03", 640, 480, object_name="spatula")
```

Generates:
```
Generate a grasp for the spatula.
Estimate the pixel point of the gravitational center of the spatula.
Identify contact points for the spatula.
```

**Objective: multiple grasp predictions from VLM**

Current system:
RGB image + Prompt
        │
        ▼
      Gemini
        │
        ▼
   Single grasp

Extend it to:
RGB image + Prompt + Requested grasp count

                    │
                    ▼
                  Gemini
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
     Grasp 1     Grasp 2     Grasp 3
        │           │           │
        ▼           ▼           ▼
    Validation  Validation  Validation
        │           │           │
        └───────────┼───────────┘
                    ▼
          Ground-truth evaluation


For the same image and prompting strategy, we want to be able to retain our single-grasp experiment while extending to multiple-grasp experiments

Single-grasp:
```
Generate a grasp for the mango.
Estimate the pixel point of the gravitational center of the mango.
Identify contact points for the mango.
```

Multiple-grasp:
```
Generate 3 distinct grasps for the mango.
Estimate the pixel point of the gravitational center of the mango.
Identify contact points for the mango.
```


**Objective: multiple-grasp prediction parser and validation pipeline**

Parsing multiple grasp predictions from the vision-language model
- proposed pipeline:

             Raw Gemini Response
                      │
                      ▼
                 JSON Parser
                      │
                      ▼
              Extract Grasp Array
                      │
          ┌───────────┼───────────┐
          ▼           ▼           ▼
       Grasp 1     Grasp 2     Grasp 3
          │           │           │
          ▼           ▼           ▼
       Geometry    Geometry    Geometry
      Validation   Validation  Validation
          │           │           │
          ▼           ▼           ▼
        Valid       Invalid      Valid
          │           │           │
          └───────────┼───────────┘
                      ▼
             Standardized Results
                      │
                      ▼
             Ground-Truth Evaluation

Evaluation metrics:

1. Structural validity rate

\[ V=\frac{N_{\text{valid}}}{N_{\text{returned}}}\times100\% \]

2. Grasp count compliance

\[ C= \begin{cases} 1 & N_{\text{returned}}=N_{\text{requested}}\\ 0 & \text{otherwise} \end{cases} \]

3. Valid grasp yield

\[ Y=\frac{N_{\text{valid}}}{N_{\text{requested}}}\times100\% \]

|Metric|Formula|Purpose|
|---|---|---|
|Structural validity|Valid / Returned|Can Gemini generate valid grasp rectangles?|
|Valid grasp yield|Valid / Requested|How many valid grasps does Gemini produce relative to our request?|
|Count compliance|Returned = Requested|Does Gemini follow the requested grasp count?|
|Missing grasp count|max(0, Requested − Returned)|How many grasps are missing?|
|Excess grasp count|max(0, Returned − Requested)|How many extra grasps are generated?|

Proposed validation pipeline:

             Raw Gemini response
                      │
                      ▼
               parse_response()
                      │
                      ▼
                extract_grasps()
                      │
            ┌─────────┼─────────┐
            ▼         ▼         ▼
         Grasp 1   Grasp 2   Grasp 3
            │         │         │
            ▼         ▼         ▼
         Shared geometric validation
            │         │         │
            ▼         ▼         ▼
          Valid    Invalid    Valid
            │         │         │
            └─────────┼─────────┘
                      ▼
               Aggregate results

*separation of concerns*: each component has it's own clear and defined responsbility through the validation pipeline

*refactoring*: changing the internal structure of existing code without changing its external behaviour

*offline testing*: testing software without making any external API requests

Tests conducted:

| Testing type        | What it verifies                              | Gemini required?                | Our progress |
| ------------------- | --------------------------------------------- | ------------------------------- | ------------ |
| Unit testing        | Individual functions                          | No                              | Extensive    |
| Integration testing | Multiple components working together          | Not necessarily                 | Partial      |
| Regression testing  | Existing functionality remains correct        | No                              | Ongoing      |
| End-to-end testing  | Complete inference pipeline                   | Yes, for a live end-to-end test | Preliminary  |
| Model benchmarking  | Gemini's actual grasping performance          | Yes, to collect predictions     | Pending      |
| Physical validation | Whether a robot successfully grasps an object | Not necessarily                 | Future       |
Three levels of validation:

|Validation level|Question being answered|
|---|---|
|Software correctness|Does our code perform the intended calculations?|
|Structural validity|Did Gemini generate a geometrically valid grasp?|
|Grasp accuracy|Does the predicted grasp match an annotated grasp on the target object?|
|Physical feasibility|Can a real robot execute the grasp successfully?|

Objective: When Gemini is instructed to generate multiple distinct grasps, does it actually generate different grasp configurations, or does it simply produce variations of the same grasp?

Identifying what makes the two grasps different?
- each grasp has 5 standardized geometric parameters:
	- x: horizontal centre coordinates
	- y: vertical centre coordinates
	- theta: gripper closing orientation
	- omega: gripper opening width
	- h: gripper jaw length

We can compare these parameters to determine how similar the grasp predictions are

Similarity metrics and calculations:
1. Centre distance - using Euclidean distance between the two centres

\[ d_c=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2} \]

2. Angular difference

\[ d_\theta= |(\theta_1-\theta_2+90)\bmod180-90| \]

3. Relative width difference

\[ d_w=\frac{|w_1-w_2|}{\max(w_1,w_2)} \]

4. Relative height difference

\[ d_h=\frac{|h_1-h_2|}{\max(h_1,h_2)} \]

Proposed duplication threshold (preliminary engineering choices):

\[ \text{Duplicate}= (d_c\leq5) \land(d_\theta\leq5) \land(d_w\leq0.10) \land(d_h\leq0.10) \]

|Metric|Proposed threshold|
|---|--:|
|Centre distance|≤ 5 px|
|Angular difference|≤ 5°|
|Relative width difference|≤ 10%|
|Relative height difference|≤ 10%|
- Two grasps can occupy the same location but have different gripper orientations

Three duplicate classifications:

|Classification|Meaning|
|---|---|
|`exact_duplicate`|Geometrically identical grasp configurations|
|`near_duplicate`|Grasp configurations with sufficiently small differences|
|`distinct`|Meaningfully different grasp configurations under our thresholds|

Duplicate detection:
Two grasps are geometrically identical when:

\[ d_c=0 \]\[ d_\theta=0 \]\[ d_w=0 \]\[ d_h=0 \]

Near duplicates:
Two grasps are considered near duplications when:

\[ (d_c\leq5) \land (d_\theta\leq5) \land (d_w\leq0.10) \land (d_h\leq0.10) \]
