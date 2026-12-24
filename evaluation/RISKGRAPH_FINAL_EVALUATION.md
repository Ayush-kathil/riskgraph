
# RiskGraph — Final Model Evaluation

## Dataset
- Test transactions: 88,581
- Fraud transactions: 3,083
- Legitimate transactions: 85,498
- Fraud prevalence: 3.4804%

## Model Ranking
Best PR-AUC model: Hybrid

    Model  ROC_AUC   PR_AUC  Precision   Recall       F1
 LightGBM 0.895362 0.542560   0.657484 0.464483 0.544383
GraphSAGE 0.869239 0.398441   0.064985 0.923451 0.121425
   Hybrid 0.903417 0.555157   0.617769 0.484917 0.543340

## Threshold
Validation-selected threshold: 0.147377037823

Threshold analysis is descriptive. The test set was not used
to select a new production threshold.

## Assessment
The hybrid model has the strongest ROC-AUC and PR-AUC
among the evaluated models.

Its F1 improvement over LightGBM is:
-0.001043

GraphSAGE demonstrates high recall at the evaluated threshold,
but also produces a substantial false-alert volume.

Calibration plots and Brier scores are diagnostic.
Do not interpret raw model scores as confirmed fraud probabilities
without further calibration validation.

## Safety
- Human review required.
- Model output is not a fraud confirmation.
- This project is a research prototype, not production-certified.
