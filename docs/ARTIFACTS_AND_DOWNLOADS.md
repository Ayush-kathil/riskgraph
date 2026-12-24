# RiskGraph Artifact and Download Guide

## Repository versus artifact storage

The Git repository is for source code, tests, documentation, configuration, and compact evaluation figures. Large model/graph binaries and original IEEE-CIS data are excluded from normal Git history.

## Expected artifact layout

```text
artifacts/
├── models/
│   ├── full_lightgbm_v1.joblib
│   ├── full_graphsage_v1.pt
│   ├── full_preprocessing.joblib
│   ├── full_hybrid_config.json
│   └── X_test_full_recovered.joblib
├── graph/
│   ├── graph_entity_frame.joblib
│   ├── graph_numerical_features.npy
│   ├── graph_categorical_features.npy
│   ├── past_neighbor_matrix.npy
│   ├── past_neighbor_counts.npy
│   └── entity_features.json
├── rag/
│   ├── riskgraph_knowledge_chunks.json
│   └── riskgraph_document_vectors.npy
└── cases/
    └── riskgraph_investigation_cases.json
```

## Download after an approved release asset is published

The following commands are conditional on `riskgraph-artifacts.zip` being attached to GitHub Release `v1.0.0`:

```bash
gh release download v1.0.0 \
  --repo Ayush-kathil/riskgraph \
  --pattern "riskgraph-artifacts.zip" \
  --dir downloads
unzip -q downloads/riskgraph-artifacts.zip -d .
```

The archive must place `artifacts/` at its root. Verify expected files before starting the API.

## Competition data

1. Open <https://www.kaggle.com/competitions/ieee-fraud-detection>.
2. Sign in and accept the competition rules.
3. Download with Kaggle CLI:

```bash
pip install kaggle
kaggle competitions download -c ieee-fraud-detection -p data/raw
unzip data/raw/ieee-fraud-detection.zip -d data/raw
```

Do not place raw competition CSV files in Git or redistribute them outside competition terms.

## Public release caution

Before publishing the model/graph archive as a public GitHub release asset, review the competition's data terms and any derived-data redistribution restrictions. Do not publish raw row-level transaction features, labels, or data-derived arrays unless redistribution is permitted. Never publish tokens, API keys, or Kaggle credentials.
