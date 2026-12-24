# RiskGraph Research Results

## Dataset and split

The experiment uses the IEEE-CIS Fraud Detection competition dataset.

| Partition | Rows |
|---|---:|
| Train | 413,378 |
| Validation | 88,581 |
| Test | 88,581 |
| Total | 590,540 |

The chronological split is used to reduce temporal leakage. The test
partition contains 3,083 fraud positives and 85,498 non-fraud rows
(3.4804% prevalence).

## Model configuration

- LightGBM: 459 tabular features.
- Temporal GraphSAGE: 120 numerical and 49 categorical graph features.
- Graph: 590,540 transaction nodes.
- Neighbour matrix: nine slots per node.
- Hybrid weights: 0.95 LightGBM and 0.05 GraphSAGE.
- Hybrid threshold selection: validation PR-AUC.
- GraphSAGE selected epoch: 5.

## Held-out test ranking metrics

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| LightGBM | 0.895362 | 0.542560 |
| Temporal GraphSAGE | 0.869239 | 0.398441 |
| **Hybrid (95:5)** | **0.903417** | **0.555157** |

The hybrid improves over LightGBM by +0.008055 ROC-AUC and +0.012597
PR-AUC on this test partition. Statistical significance and external
generalization have not been established.

## Validation-selected operating thresholds and test metrics

Thresholds were selected using validation data and then applied to
the held-out test partition.

| Model | Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| LightGBM | 0.1348988912 | 0.647268 | 0.472592 | 0.546307 |
| Temporal GraphSAGE | 0.9145792723 | 0.392835 | 0.416153 | 0.404158 |
| Hybrid | 0.1600046955 | 0.637991 | 0.473889 | 0.543830 |

### Confusion matrices

Counts use actual-class rows and predicted-class columns.

| Model | TP | FP | TN | FN |
|---|---:|---:|---:|---:|
| LightGBM | 1,457 | 794 | 84,704 | 1,626 |
| Temporal GraphSAGE | 1,283 | 1,983 | 83,515 | 1,800 |
| Hybrid | 1,461 | 829 | 84,669 | 1,622 |

## RAG retrieval

The knowledge base contains 20 chunks with 384-dimensional vectors.

| Metric | Result |
|---|---:|
| Precision@3 | 0.5278 |
| Recall@3 | 0.8472 |
| MRR@5 | 0.8958 |
| Hit@3 | 0.9167 |
| Hit@5 | 1.0000 |

Retrieval similarity measures contextual relevance. It is not a probability,
a confirmed transaction attribute, or proof of fraud.

## Investigation workflow

Five demonstration cases are registered. The four-stage LangGraph
workflow performs risk assessment, graph investigation, RAG retrieval,
and investigation coordination. All cases retain
`fraud_confirmed=false` and `human_review_required=true`.

## Engineering verification

| Test | Result |
|---|---:|
| Fresh-process backend validation | 7/7 passed |
| Full application integration | 15/15 passed |
| Dashboard initial render | 0 exceptions |
| Six dashboard pages | Rendered without exceptions |
| Prediction response adapter | Passed |
| Human-review safeguards | Passed |

These are recorded Kaggle workspace results, not an independent
third-party reproduction, security audit, or production load test.

## Interpretation limits

Only one chronological split and one competition dataset were evaluated.
External validation, cross-institution evaluation, statistical significance,
and long-term drift monitoring are not claimed. Graph links are bounded
historical fingerprints. RAG provides contextual guidance. Neither proves
fraud. Calibration metrics were not recomputed for this latest run.
