# RiskGraph Research Results

## Dataset and split

| Partition | Rows |
|---|---:|
| Train | 413,378 |
| Validation | 88,581 |
| Test | 88,581 |
| Total | 590,540 |

The test partition contains 3,083 fraud positives and 85,498 non-fraud rows (3.4804% prevalence). A majority-class classifier would reach approximately 96.5196% accuracy.

## Ranking metrics

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| LightGBM | 0.895547 | 0.539822 |
| Temporal GraphSAGE | 0.872680 | 0.420209 |
| Hybrid (95:5) | **0.902678** | **0.551830** |

The hybrid improves over LightGBM by +0.007131 ROC-AUC and +0.012008 PR-AUC on this test split. These are descriptive results; statistical significance is not established.

## Frozen-threshold metrics

The hybrid threshold was selected using validation data and held fixed at 0.1473770378229388.

| Model | Accuracy | Precision | Recall | F1 | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 97.280% | 65.487% | 46.221% | 0.54193 | 1,425 | 751 | 84,747 | 1,658 |
| GraphSAGE | 49.051% | 6.050% | 93.870% | 0.11367 | 2,894 | 44,942 | 40,556 | 189 |
| Hybrid | 97.168% | 61.958% | 48.232% | 0.54240 | 1,487 | 913 | 84,585 | 1,596 |

Hybrid balanced accuracy: 73.582%.

## Calibration

| Model | Brier score | ECE |
|---|---:|---:|
| LightGBM | 0.02255 | 0.01684 |
| Hybrid | 0.02189 | 0.00668 |

Lower is better for both diagnostics. These scores do not establish calibration under distribution shift.

## RAG retrieval

20 knowledge chunks, 384-dimensional vectors.

| Metric | Result |
|---|---:|
| Precision@3 | 0.5278 |
| Recall@3 | 0.8472 |
| MRR@5 | 0.8958 |
| Hit@3 | 0.9167 |
| Hit@5 | 1.0000 |

Retrieval similarity is a relevance indicator, not a confidence probability or transaction-specific proof.

## Five selected demonstration cases

| Case | Node | Hybrid score | Indexed historical matches | RAG sources |
|---|---:|---:|---:|---:|
| RISKGRAPH-0001 | 553439 | 0.9999890647 | 6 | 6 |
| RISKGRAPH-0002 | 553441 | 0.9999864523 | 5 | 6 |
| RISKGRAPH-0003 | 553431 | 0.9999838423 | 5 | 6 |
| RISKGRAPH-0004 | 569658 | 0.9999724205 | 5 | 6 |
| RISKGRAPH-0005 | 505819 | 0.9999706486 | 7 | 6 |

These are selected high-scoring cases, not a representative sample. All five completed four workflow stages; all retained `fraud_confirmed=false` and `human_review_required=true`.

## Engineering verification

| Test | Result |
|---|---:|
| Prediction parity on selected nodes | 5/5 |
| End-to-end agent investigations | 5/5 |
| FastAPI in-process regression | 10/10 |
| Fresh-process API and investigation tests | 7/7 |
| Dashboard/API integration checks | 5/5 |
| Streamlit AppTest initial render | 0 exceptions |

These are recorded Kaggle workspace results, not independent third-party reproduction, security audit, or production load testing.

## Interpretation limits

Only one chronological partition and one competition dataset were evaluated. No external validation, cross-institution evaluation, statistical significance test, or long-term drift study is claimed. Graph links are bounded sampled fingerprints; RAG is contextual guidance; neither proves fraud.
