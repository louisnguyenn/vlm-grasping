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

Duplicate grouping algorithms:

Greedy representative selection: compare candidates against previously retained unique grasps
- process the grasps in their original prediction order and retain a grasp only if it is distinct from every previously retained representation
- e.g. 
	```
	Process A:
	No previous representatives.
	Keep A.
	
	Process B:
	Compare B against A.
	B is a near-duplicate.
	Mark B as redundant.
	
	Process C:
	Compare C against A.
	C is distinct.
	Keep C.

	Final representatives: A, C
	```

Additional experimental metrics

1. Number of pairwise combinations

\[ N_{\text{pairs}}=\binom{n}{2}=\frac{n(n-1)}{2} \]
- The total number of unique combinations between n grasps

2. Duplicate grasp rate

\[ N_{\text{duplicate}}=N_{\text{valid}}-N_{\text{unique}} \]
- Number of redundant grasp predictions identified through greedy representative selection

3. Duplicate grasp rate

\[ R_d=\frac{N_{\text{duplicate}}}{N_{\text{valid}}} \]
- Proportion of valid grasp predictions classified as redundant

4. Unique grasp rate

\[ R_u=\frac{N_{\text{unique}}}{N_{\text{valid}}} \]
- Proportion of valid grasp predictions retained as a distinct representative

5. Duplicate pair count

\[ N_{\text{duplicate pairs}}=N_{\text{exact pairs}}+N_{\text{near pairs}} \]
- Total number of grasp pairs classified as either exact duplicates or near-duplicates

6. Duplicate pair rate

\[ R_p=\frac{N_{\text{duplicate pairs}}}{N_{\text{pairs}}} \]
- Proportion of pairwise comparisons classified as duplicates

7. Mean pairwise centre distance

\[ \bar{d}_c=\frac{1}{N_{\text{pairs}}}\sum_{i<j}d_c(G_i,G_j) \]
- Average spatial separation between grasp centres

8. Mean pairwise angular difference

\[ \bar{d}_\theta=\frac{1}{N_{\text{pairs}}}\sum_{i<j}d_\theta(G_i,G_j) \]
- Average difference in orientation between grasp predictions

9. Mean pairwise relative width difference

\[ \bar{d}_w=\frac{1}{N_{\text{pairs}}}\sum_{i<j}d_w(G_i,G_j) \]
- Average variation in gripper opening widths

10. Mean pairwise relative height difference

\[ \bar{d}_h=\frac{1}{N_{\text{pairs}}}\sum_{i<j}d_h(G_i,G_j) \]
- Average variation in gripper jaw lengths

11. Unique grasp yield

\[ Y_u=\frac{N_{\text{unique}}}{N_{\text{requested}}} \]
- Number of distinct, structurally valid grasp configurations generated relative to the requested number of grasps

Objective: grasp visualization with multiple-grasp predictions

Computational complexity
let *n* represent the number of valid grasps

Constructing a lookup table requires visiting each grasp's group once:

\[ T_{\text{construction}}(n)=O(n) \]

Retrieving a value from a Python dictionary has an average-case complexity:

\[ T_{\text{lookup}}(n)=O(1) \]

Rendering all *n* grasps with their classifications requires linear lookup:

\[ T_{\text{classification}}(n)=O(n) \]

Repeatedly searching all groups and their members for each grasp could instead require:

\[ T_{\text{search}}(n)=O(n^2) \]
