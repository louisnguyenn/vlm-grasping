Computational complexity 

Let \(n\) represent the number of returned grasp candidates and \(k\) represent the maximum number of displayed errors.

Filtering the candidates requires:

\[ T_{\text{filter}}(n)=O(n) \]

Formatting the selected errors requires:

\[ T_{\text{format}}(k)=O(\min(n,k)) \]

Therefore, the overall time complexity is:

\[ T(n,k)=O(n) \]

The worst-case auxiliary space complexity is:

\[ S(n)=O(n) \]

- This is because the filtered list could contain every returned candidate. For our anticipated grasp counts, this computational overhead is negligible.

Three distinct levels of failure:

|Failure level|Example|Responsibility|
|---|---|---|
|Inference failure|API timeout or unavailable model|Experiment runner|
|Response parsing failure|Malformed JSON|Parser|
|Candidate validation failure|Out-of-bounds coordinates|Prediction and geometry modules|

Visualization software architecture

flowchart TD
    A[Standardized prediction record] --> B[plot_multi_grasp_prediction]
    B --> C[Draw grasp geometry]
    B --> D[Draw ground truth]
    B --> E[Draw diversity classifications]
    B --> F[draw_metrics_summary]
    B --> G[draw_invalid_grasp_summary]
    F --> H[build_metrics_summary]
    G --> I[build_invalid_grasp_summary]

The three dimensions of grasp performance
1. Structural validity: is the predicted rectangle geometrically valid?
2. Grasp diversity: Are the predicted grasp meaningfully distinct?
3. Grasp accuracy: Does the prediction match an annotated positive grasp?

Intersection over Union (IoU)
- measures the spatial overlap between a predicted grasp rectangle and a ground-truth annotation
- \[ \operatorname{IoU}(P,G)= \frac{\operatorname{Area}(P\cap G)} {\operatorname{Area}(P\cup G)} \]

Rotated rectangle IoU
- robotic grasp rectangles can have arbitrary orientations
- the intersection of two rotated rectangles can itself be a polygon containing up to eight vertices
- \[ \operatorname{IoU}(P,G)= \frac{A_{P\cap G}}{A_P+A_G-A_{P\cap G}} \]

Polygon area calculation
- shoelace formula: \[ A=\frac{1}{2} \left| \sum_{i=1}^{n} (x_i y_{i+1}-x_{i+1}y_i) \right| \]
- computes the area of a polygon from its vertex coordinates

Ground-truth Orientation
- IoU alone is not sufficient to determine correct gripper orientation
- horizontal closing axis vs vertical closing axis

![[Pasted image 20261226155255.png]]

Grasp accuracy
Prediction grasp is considered successful if...
- IoU(P,G) > 0.25
- change in theta <= 30 degrees
*note: values are engineering decisions that were chosen

Multiple-grasp evaluation metrics

|Metric|Definition|
|---|---|
|Grasp precision|Fraction of valid predictions matching positive annotations|
|Successful grasp yield|Successful predictions divided by requested predictions|
|Image success|Whether at least one prediction matches|
|Top-1 success|Whether the first returned prediction matches|
|Annotation coverage|Fraction of positive annotations matched|
|Mean best IoU|Average maximum spatial overlap per valid prediction|
|Mean angular error|Average angular error against each prediction's highest-IoU annotation|
