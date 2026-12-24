
# RiskGraph — Final Model Evaluation

## Dataset
- Test transactions: 88,581
- Fraud transactions: 3,083
- Legitimate transactions: 85,498
- Fraud prevalence: 3.4804%

## Model Ranking
Best PR-AUC model: Hybrid

    Model  ROC_AUC   PR_AUC  Precision   Recall       F1
 LightGBM 0.895547 0.539822   0.654871 0.462212 0.541928
GraphSAGE 0.872680 0.420209   0.060498 0.938696 0.113671
   Hybrid 0.902678 0.551830   0.619583 0.482322 0.542404

## Threshold
Validation-selected threshold: 0.147377037823

Threshold analysis is descriptive. The test set was not used
to select a new production threshold.

## Assessment
The hybrid model has the strongest ROC-AUC and PR-AUC
among the evaluated models.

Its F1 improvement over LightGBM is:
0.000476

GraphSAGE demonstrates high recall at the evaluated threshold,
but also produces a substantial false-alert volume.

Calibration plots and Brier scores are diagnostic.
Do not interpret raw model scores as confirmed fraud probabilities
without further calibration validation.

## Safety
- Human review required.
- Model output is not a fraud confirmation.
- This project is a research prototype, not production-certified.
