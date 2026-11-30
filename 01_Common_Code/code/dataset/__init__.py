# Common Code

Only reusable code shared across the project is kept here:

- `code/dataset/`: Oxford-IIIT Pet label and image/trimap preprocessing utilities.
- `code/shared_models/`: D2 attention/backbone components and research model definitions.
- `code/explainability/`: shared Grad-CAM and explanation helpers.
- `code/metrics/`: reusable evaluation routines.
- `code/utilities/`: shared visualization helper.

Model-specific training, evaluation, plotting and report-generation scripts are filed with their model, experiment or final comparison. The code reads dataset paths from documented settings rather than embedding this workstation's absolute paths.
