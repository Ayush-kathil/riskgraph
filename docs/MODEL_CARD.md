# RiskGraph Model Card

## Identity

- Project: RiskGraph
- Purpose: transaction fraud-risk scoring and evidence-oriented investigation research
- Components: LightGBM, Temporal GraphSAGE, 95:5 weighted hybrid, temporal graph investigation, RAG, LangGraph
- Dataset: IEEE-CIS Fraud Detection
- Status: research prototype

## Intended use

Research, education, offline evaluation, and analyst-support workflow prototyping on the prepared competition dataset and supported transaction-node range.

## Out of scope

Do not use this prototype as an autonomous payment authorization, account closure, customer denial, law-enforcement referral, or other adverse-action system. A score is not proof of fraud.

## Data and evaluation

- 590,540 merged transaction nodes
- Chronological train/validation/test: 413,378 / 88,581 / 88,581
- Test fraud prevalence: 3.4804% (3,083 positives)
- 459 LightGBM features; graph inputs 120 numeric + 49 categorical
- Hybrid weights: 0.95 LightGBM, 0.05 GraphSAGE
- Validation-selected hybrid threshold: 0.1473770378229388

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| LightGBM | 0.895547 | 0.539822 |
| Temporal GraphSAGE | 0.872680 | 0.420209 |
| Hybrid | 0.902678 | 0.551830 |

At the frozen threshold, hybrid precision is 61.958%, recall 48.232%, F1 0.54240, accuracy 97.168%, balanced accuracy 73.582%. The test majority-class accuracy baseline is 96.5196%.

## Limitations and risks

1. One chronological split only; external and cross-period validation are not reported.
2. Class imbalance makes accuracy alone insufficient.
3. At most three historical neighbours per entity family are retained; graph counts are not exhaustive.
4. Shared card/device/address fingerprints do not establish verified identity or ownership.
5. Calibration under distribution shift is untested.
6. RAG retrieval similarity is relevance, not probability or proof.
7. Five demonstration cases were selected from high-scoring transactions; they are not representative.
8. API scoring supports existing test node IDs 501959–590539, not arbitrary new transaction payloads.

## Human oversight

The workflow keeps `fraud_confirmed=false` and requires human review. Investigation recommendations are not final determinations.

## Before production consideration

Independent validation, threshold policy approval, drift/calibration monitoring, false-positive and false-negative review, security/privacy assessment, access controls, audit logging, incident response, and institutional governance would be required.
