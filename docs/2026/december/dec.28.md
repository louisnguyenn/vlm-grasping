##### Aggregation methodology
- calculating pooled grasp precision rather than averaging the precision of the individual requests
- \[ P_{\text{micro}}= \frac{\sum_i N_{\text{successful},i}} {\sum_i N_{\text{valid},i}} \]

##### Live Pilot Experiment
Objective: Investigate how cumulative object-conditioned prompting affects Gemini's ability to generate accurate robotic grasping solutions from visual information and natural language instructions.

|Variable|Configuration|
|---|---|
|Independent variable|Prompting strategy|
|Dependent variables|Accuracy, structural validity, IoU, angular error, latency, token consumption|
|Model|Gemini 3.6 Flash|
|Dataset|Curated Cornell|
|Grasps per request|1|
|Images per object|2|
|Repetitions|1|
|Random seed|42|

Prompting configurations

|ID|Generate grasp|Gravitational center|Contact points|Graspable region|
|---|---|---|---|---|
|SP01|✓||||
|SP02|✓|✓|||
|SP03|✓|✓|✓||
|SP04|✓|✓|✓|✓|

Errors encountered:
- Gemini is experiencing high demand
- free-tier rate limit exceeded

##### Reliable API Inference
- Rate limiting and automatic retries
- Experiment resumption and graceful stopping

Rate limiting:
- add a 15 second interval between each API request
- if API request is unsuccessful, it will retry 

Experimental resumption:
- resuming an experiment
- retrying infrastructure failures, not poor model predictions

Retaining previous failed attempts:
- Attempt-level data: every recorded API outcome, including infrastructure failures
- Task-level data: the latest recorded outcome for each unique experimental task
