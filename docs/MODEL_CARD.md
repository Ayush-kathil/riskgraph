# RiskGraph Model Card

## Identity

- Project: RiskGraph
- Status: research prototype
- Dataset: IEEE-CIS Fraud Detection
- Components: LightGBM, Temporal GraphSAGE, 95:5 weighted hybrid,
  temporal graph investigation, RAG, and LangGraph

## Intended use

Research, education, offline evaluation, and analyst-support workflow
prototyping on the prepared competition dataset and supported node range.

## Out of scope

Do not use this prototype as an autonomous payment authorization,
account closure, customer denial, law-enforcement referral, or other
adverse-action system. A model score is not proof of fraud.

## Data and evaluation

- 590,540 transaction nodes.
- Chronological train/validation/test: 413,378 / 88,581 / 88,581.
- Test fraud prevalence: 3.4804%.
- LightGBM: 459 features.
- GraphSAGE: 120 numerical and 49 categorical features.
- Hybrid weights: 0.95 LightGBM and 0.05 GraphSAGE.
- Thresholds selected on validation data.

| Model | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|
| LightGBM | 0.895362 | 0.542560 |
| Temporal GraphSAGE | 0.869239 | 0.398441 |
| Hybrid | 0.903417 | 0.555157 |

### Test operating points

| Model | Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| LightGBM | 0.1348988912 | 0.647268 | 0.472592 | 0.546307 |
| Temporal GraphSAGE | 0.9145792723 | 0.392835 | 0.416153 | 0.404158 |
| Hybrid | 0.1600046955 | 0.637991 | 0.473889 | 0.543830 |

## Limitations and risks

1. One chronological split only; external and cross-period validation
   are not reported.
2. Class imbalance makes accuracy alone insufficient.
3. Graph neighbours are bounded historical fingerprints, not verified
   identity or ownership.
4. Calibration under distribution shift is not established. Calibration
   metrics were not recomputed for the latest experiment.
5. RAG retrieval similarity indicates relevance, not probability or proof.
6. Five demonstration cases are selected examples, not a representative
   sample of all transactions.
7. API scoring supports existing test node IDs 501959–590539; it does
   not accept arbitrary new transaction payloads.

## Human oversight

The workflow keeps `fraud_confirmed=false` and requires human review.
Investigation recommendations are not final determinations.

## Before production consideration

Independent validation, threshold policy approval, drift and calibration
monitoring, false-positive and false-negative review, security/privacy
assessment, access controls, audit logging, incident response, and
institutional governance are required.
