##### Pilot Results Analysis

Observations:
- Gemini is better at generating geometrically valid grasp rectangles than accurate grasp configurations

Prompt effectiveness:

| Metric              | SP01      | SP02      | SP03      | SP04      |
| ------------------- | --------- | --------- | --------- | --------- |
| Images tested       | 8         | 8         | 8         | 8         |
| Valid predictions   | 6         | 6         | 5         | **7**     |
| Successful grasps   | **3**     | 2         | 2         | 2         |
| Accuracy            | **37.5%** | 25%       | 25%       | 25%       |
| Structural validity | 75%       | 75%       | 62.5%     | **87.5%** |
| Grasp precision     | **50%**   | 33.3%     | 40%       | 28.6%     |
| Mean best IoU       | 0.324     | 0.273     | **0.342** | 0.293     |
| Mean latency (s)    | 63.10     | 75.66     | 49.85     | **44.59** |
| Mean tokens         | 2,509     | **2,342** | 2,552     | 2,370     |

Preliminary findings:
- Increasing prompt complexity does not necessarily improve grasp prediction accuracy

Object-specific performance

| Object  | Accuracy | Structural validity | Grasp precision |
| ------- | -------- | ------------------- | --------------- |
| Mango   | 50%      | 87.5%               | 57.1%           |
| Cup     | 37.5%    | 100%                | 37.5%           |
| Spatula | 25%      | 62.5%               | 40%             |
| Scissor | 0%       | 50%                 | 0%              |

- Hypothesis: does object geometry affect VLM grasp prediction performance?

##### Failure mode taxonomy
1. F1: localization error
	- the predicted grasp is positioned away from the target object
2. F2: orientation error
	- the object is localized, but the closing direction does not match an acceptable annotation
3. F3: grasp region mismatch
	- the prediction targets a different part of the object from the annotated graspable region
4. F4: structural error
	- the predicted coordinates violate geometric or image boundary constraints

Current success criteria:
- IoU > 0.25
- angular error <= 30 degrees
