# RiskGraph

RiskGraph is a financial fraud detection and investigation research prototype.

## Architecture

- LightGBM transaction classification
- Temporal GraphSAGE
- 95:5 LightGBM–GraphSAGE hybrid scoring
- Sentence Transformer semantic retrieval
- LangGraph investigation workflow
- Gemini investigation report generation
- FastAPI backend
- Streamlit dashboard
- OpenTelemetry instrumentation

## Dataset

Experiments use the IEEE-CIS Fraud Detection dataset.
Dataset files and trained model artifacts are maintained separately.

## Independent Test Results

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| LightGBM | 0.89555 | 0.53982 |
| GraphSAGE | 0.87268 | 0.42021 |
| Hybrid | 0.90268 | 0.55183 |

## Structure

```text
riskgraph/
├── backend/
├── dashboard/
│   └── app.py
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

Model artifacts must be provided separately.

## Responsible Use

Risk scores are decision-support indicators, not confirmation of fraud.
Final investigation decisions require appropriate human review.

This is a research prototype, not a production-certified financial system.
