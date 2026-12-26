Decoupling experimental data collection from experimental analysis
- separating stages for reproducibility, reduces API costs, and makes it easier to investigate our findings

| Stage                | Responsibility                       |
| -------------------- | ------------------------------------ |
| Inference            | Obtain predictions from Gemini       |
| Standardization      | Parse and validate predictions       |
| Evaluation           | Calculate experimental metrics       |
| Logging              | Preserve experimental data           |
| Visualization        | Present saved experimental data      |
| Statistical analysis | Identify trends and draw conclusions |
- separating these stages allows us to change any of the stages and reprocess saved predictions without repeating expensive model inference 

Software engineering: abstraction
- abstraction: hides implementation details behind a simpler interface
