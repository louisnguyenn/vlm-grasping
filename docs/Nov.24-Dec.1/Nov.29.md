## November 29, 2026

### Experiment 4 — Structured Normalized Geometric Prediction (P3)

**Objective**

Investigate whether normalized spatial representations improve direct geometric grasp prediction without requiring contact-point-based reconstruction.

**Experimental Configuration**

- Model: Gemini 3.6 Flash (`gemini-3.6-flash`)
- Dataset: Cornell Grasping Dataset
- Sample ID: pcd0100
- Image resolution: 640 × 480 pixels
- Prompting strategy: Structured normalized geometric prediction

**Results**

| Parameter | Normalized prediction | Converted prediction |
|---|---:|---:|
| Grasp centre X | 442 | 282.88 px |
| Grasp centre Y | 638 | 306.24 px |
| Closing orientation | 3° | 3° |
| Grasp width | 70 | 44.80 px |
| Rectangle height | 40 | 25.60 px |

Request latency: 42.46 seconds.

**Observations**

The model successfully generated a structured normalized grasp prediction with a grasp centre identical to the initial basic prompting experiment (P1).

The predicted grasp orientation was consistent with the qualitative reasoning provided by the model, indicating a grasp across the narrower dimension of the remote control.

Compared with the normalized contact-point approach (P4), the predicted grasp centre differed by 1.28 pixels, while the closing orientation differed by 3°.

Both normalized prompting strategies produced visually plausible grasp configurations.

**Preliminary Model Comparison**

An additional inference trial was conducted using Gemini 3.5 Flash-Lite due to temporary availability limitations affecting Gemini 3.6 Flash.

| Parameter | Gemini 3.5 Flash-Lite | Gemini 3.6 Flash |
|---|---:|---:|
| Grasp centre X | 283.52 px | 282.88 px |
| Grasp centre Y | 304.32 px | 306.24 px |
| Closing orientation | −87° | 3° |
| Grasp width | 58.24 px | 44.80 px |
| Rectangle height | 87.04 px | 25.60 px |
| Request latency | 1.90 s | 42.46 s |

Although both models successfully localized the approximate centre of the target object, significant differences were observed in their predicted grasp orientations and dimensions.

The lightweight model demonstrated substantially lower observed latency but produced a less plausible grasp orientation for the tested sample.

**Key Findings**

- Normalized direct geometric prompting produced a plausible grasp prediction.
- External coordinate conversion avoided the apparent spatial conversion inconsistency observed in P2.
- Both normalized prompting strategies demonstrated promising preliminary localization performance.
- Model selection may influence grasp geometry accuracy and inference latency.
- Further investigation is required to determine whether contact-point-based reconstruction improves prediction reliability across diverse objects.

**Limitations**

The results are based on individual inference trials on a single image. Quantitative ground-truth evaluation has not yet been performed, and the observed latency differences cannot establish generalized model performance.

**Next Steps**

- Consolidate the four prompting strategies into a unified inference framework.
- Standardize grasp prediction outputs.
- Automate multi-object experimentation and prediction logging.
- Conduct repeated trials under controlled model configurations.
- Evaluate grasp predictions against Cornell ground-truth annotations.
