<div align="center">

# RISKGRAPH

### Hybrid Graph Learning and Agentic Investigation for Financial Transaction Fraud Risk

**Research prototype · IEEE-CIS Fraud Detection · LightGBM + Temporal GraphSAGE · RAG · LangGraph**

[Results](docs/RESEARCH_RESULTS.md) · [Architecture](docs/ARCHITECTURE.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Model Card](docs/MODEL_CARD.md) · [Artifact Guide](docs/ARTIFACTS_AND_DOWNLOADS.md)

</div>

---

## Abstract

RiskGraph is a research prototype for transaction fraud-risk scoring and evidence-oriented investigation. It combines a tabular gradient-boosted model with a temporal graph neural network, retrieves investigation guidance from a compact domain knowledge base, and coordinates four deterministic investigation agents through LangGraph.

On the recorded chronological IEEE-CIS experiment, a 95:5 LightGBM–Temporal GraphSAGE score achieved **0.902678 test ROC-AUC** and **0.551830 test PR-AUC**. The application prototype exposes scoring and investigation operations through FastAPI and a six-page Streamlit dashboard.

> **Responsible use:** A model score or shared graph fingerprint is not proof of fraud. The workflow keeps `fraud_confirmed = false` and requires human review. This is an experimental research prototype, not a production-certified financial decision system.

## Project summary

| Component | Result |
|---|---|
| Merged transaction nodes | 590,540 |
| Chronological split | 413,378 train · 88,581 validation · 88,581 test |
| LightGBM features | 459 (410 numeric, 49 categorical) |
| Graph inputs | 120 numeric + 49 categorical |
| Hybrid weights | 95% LightGBM + 5% Temporal GraphSAGE |
| Hybrid ROC-AUC / PR-AUC | **0.902678 / 0.551830** |
| Hybrid F1 at validation threshold | **0.54240** |
| RAG knowledge base | 20 chunks · 384-dimensional vectors |
| Investigation workflow | 4 LangGraph nodes |
| Demonstration cases | 5 selected high-scoring cases |
| API regression | 10/10 passed |
| Fresh-process API tests | 7/7 passed |
| Dashboard integration checks | 5/5 passed |

## Research question and contributions

**Research question:** Can temporal graph context and structured evidence retrieval complement tabular fraud scoring to produce more useful investigations?

1. **Hybrid scoring:** LightGBM captures tabular patterns; Temporal GraphSAGE incorporates prior-neighbour context; fixed 95:5 weights combine their scores.
2. **Temporal graph investigation:** The agent evaluates historical card, device, and address fingerprints and rejects future-neighbour relationships.
3. **Evidence-oriented RAG:** Case-specific queries retrieve guidance. Similarity is relevance, not a probability or proof.
4. **Auditable coordination:** Four sequential LangGraph nodes emit model, graph, retrieval, coordinator, and audit results.
5. **Application layer:** FastAPI provides scoring/investigation endpoints; Streamlit provides six analysis and investigation pages.

## Architecture

```mermaid
flowchart TD
    A[IEEE-CIS transactions] --> B[Chronological preprocessing]
    B --> C[LightGBM]
    B --> D[Temporal transaction graph]
    D --> E[Temporal GraphSAGE]
    C --> F[95:5 hybrid score]
    E --> F
    F --> G[Risk Assessment Agent]
    G --> H[Graph Investigation Agent]
    H --> I[RAG Retrieval Agent]
    I --> J[Investigation Coordinator]
    J --> K[Evidence + audit trail + review recommendation]
    K --> L[FastAPI]
    L --> M[Streamlit dashboard]
    K --> N[Human investigator]
```

```mermaid
flowchart LR
    S((START)) --> R[Risk assessment]
    R --> G[Graph investigation]
    G --> K[RAG retrieval]
    K --> C[Investigation coordinator]
    C --> E((END))
```

The core agents use deterministic Python rules. The presence of an optional language-model report generator does not make the core workflow autonomous.

## Dataset and experimental protocol

The experiment uses the [IEEE-CIS Fraud Detection competition dataset](https://www.kaggle.com/competitions/ieee-fraud-detection). Access and use are subject to Kaggle competition rules.

| Partition | Rows | Share |
|---|---:|---:|
| Train | 413,378 | 69.999% |
| Validation | 88,581 | 15.000% |
| Test | 88,581 | 15.000% |
| **Total** | **590,540** | **100%** |

The test partition contains 3,083 fraud and 85,498 non-fraud observations: **3.4804% prevalence**. A majority-class model would reach about **96.5196% accuracy**, so accuracy alone is misleading.

![Chronological split](docs/figures/dataset_splits.svg)

The tabular model uses 459 features. GraphSAGE uses 120 numerical and 49 categorical inputs. The prepared neighbour matrix has nine slots per node. The investigation graph index retains at most three prior neighbours per entity family (card, device, address); counts are sampled, not exhaustive. Threshold selection used validation data; the threshold was held fixed for test reporting.

## Research results

### Ranking metrics

| Model | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|
| LightGBM | 0.895547 | 0.539822 |
| Temporal GraphSAGE | 0.872680 | 0.420209 |
| **Hybrid (95:5)** | **0.902678** | **0.551830** |

![ROC and PR metrics](docs/figures/model_ranking_metrics.svg)

The saved full evaluation plots are also included when the Kaggle export cell copies the evaluation directory:

- [ROC curve](evaluation/roc_curve.png)
- [Precision–Recall curve](evaluation/precision_recall_curve.png)
- [Calibration curve](evaluation/calibration_curve.png)

The hybrid gain over LightGBM is +0.007131 ROC-AUC and +0.012008 PR-AUC on this test split. This is an incremental result for this experiment, not evidence of generalization to new institutions or periods.

### Threshold metrics

Frozen validation-selected hybrid threshold: **0.1473770378229388**.

| Model | Accuracy | Precision | Recall | F1 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| LightGBM | 97.280% | 65.487% | 46.221% | 0.54193 | — |
| Temporal GraphSAGE | 49.051% | 6.050% | 93.870% | 0.11367 | — |
| **Hybrid** | **97.168%** | **61.958%** | **48.232%** | **0.54240** | **73.582%** |

![Threshold metrics](docs/figures/operating_metrics.svg)

Hybrid F1 is marginally higher than LightGBM's, with higher recall but lower precision. GraphSAGE has high recall and a very large false-alert count at this threshold.

### Confusion matrices

Counts use actual-class rows and predicted-class columns.

![Confusion matrices](docs/figures/confusion_matrices.svg)

| Model | TP | FP | TN | FN |
|---|---:|---:|---:|---:|
| LightGBM | 1,425 | 751 | 84,747 | 1,658 |
| GraphSAGE | 2,894 | 44,942 | 40,556 | 189 |
| Hybrid | 1,487 | 913 | 84,585 | 1,596 |

### Calibration

| Model | Brier | ECE |
|---|---:|---:|
| LightGBM | 0.02255 | 0.01684 |
| Hybrid | 0.02189 | 0.00668 |

![Calibration diagnostics](docs/figures/calibration_metrics.svg)

Lower is better for both diagnostics. Calibration under distribution shift is not established.

### RAG retrieval

| Metric | Result |
|---|---:|
| Precision@3 | 0.5278 |
| Recall@3 | 0.8472 |
| MRR@5 | 0.8958 |
| Hit@3 | 0.9167 |
| Hit@5 | 1.0000 |

![RAG metrics](docs/figures/rag_metrics.svg)

Retrieval uses 20 chunks with 384-dimensional embeddings. Similarity indicates relevance, not confidence or transaction-specific proof.

## Five selected investigations

| Case | Node | Hybrid score | Historical matches | RAG sources |
|---|---:|---:|---:|---:|
| RISKGRAPH-0001 | 553439 | 0.999989 | 6 | 6 |
| RISKGRAPH-0002 | 553441 | 0.999986 | 5 | 6 |
| RISKGRAPH-0003 | 553431 | 0.999984 | 5 | 6 |
| RISKGRAPH-0004 | 569658 | 0.999972 | 5 | 6 |
| RISKGRAPH-0005 | 505819 | 0.999971 | 7 | 6 |

These five are selected high-scoring demonstrations, not a representative sample. All completed the four-stage workflow; none was marked as confirmed fraud and human review remained required.

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Runtime health |
| GET | `/model-info` | Model information and supported node range |
| POST | `/predict` | Score an existing test node |
| GET | `/cases` | List the five registered cases |
| POST | `/investigate` | Execute the four-agent workflow |
| GET | `/reports/{case_id}` | Retrieve a report |

Example:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model-info
curl http://127.0.0.1:8000/cases

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"node_id":553439}'

curl -X POST http://127.0.0.1:8000/investigate \
  -H "Content-Type: application/json" \
  -d '{"case_id":"RISKGRAPH-0001"}'

curl http://127.0.0.1:8000/reports/RISKGRAPH-0001
```

**Scoring scope:** `/predict` accepts existing test-set node IDs from **501959 to 590539**. It is not an arbitrary transaction ingestion endpoint or unrestricted live scoring service. FastAPI interactive docs are at `/docs`.

## Dashboard

Six pages: Overview, Model Performance, Transaction Explorer, Investigation Centre, Graph Intelligence, and Investigation Reports. The dashboard reads `RISKGRAPH_API_URL`. In the recorded integration check, dashboard/API HTTP checks passed and Streamlit AppTest initial rendering had zero exceptions. Navigation controls were discovered; a full automated click-through was not claimed.

## Quick start

```bash
git clone https://github.com/Ayush-kathil/riskgraph.git
cd riskgraph
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download the model/graph artifacts as described in [the artifact guide](docs/ARTIFACTS_AND_DOWNLOADS.md), then start the API:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
export RISKGRAPH_API_URL=http://127.0.0.1:8000
streamlit run dashboard/app.py
```

Windows PowerShell:

```powershell
$env:RISKGRAPH_API_URL = "http://127.0.0.1:8000"
python -m streamlit run dashboard/app.py
```

Open http://localhost:8501.

## Model and dataset downloads

Large binary artifacts are intentionally excluded from normal Git history. Expected layout:

```text
artifacts/
├── models/
├── graph/
├── rag/
└── cases/
```

After `riskgraph-artifacts.zip` is attached to GitHub Release `v1.0.0`:

```bash
gh release download v1.0.0 \
  --repo Ayush-kathil/riskgraph \
  --pattern "riskgraph-artifacts.zip" \
  --dir downloads
unzip -q downloads/riskgraph-artifacts.zip -d .
```

The ZIP should contain `artifacts/` at its root. The command is a release workflow instruction; the asset must be uploaded before it is usable.

To download competition data, first accept the [Kaggle competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection), then:

```bash
pip install kaggle
kaggle competitions download -c ieee-fraud-detection -p data/raw
unzip data/raw/ieee-fraud-detection.zip -d data/raw
```

Do not commit or redistribute the competition CSVs outside the applicable terms.

## Verification recorded

| Test layer | Result |
|---|---:|
| Prediction parity on selected cases | 5/5 |
| End-to-end agent investigations | 5/5 |
| FastAPI in-process regression | 10/10 |
| Fresh-process API and investigation tests | 7/7 |
| Dashboard/API integration checks | 5/5 |
| Streamlit AppTest initial render | 0 exceptions |

These are recorded Kaggle workspace results, not external reproduction, production load testing, or a security audit. See [Reproducibility](docs/REPRODUCIBILITY.md) and [Research Results](docs/RESEARCH_RESULTS.md).

## Limitations and responsible use

- One chronological split of one public dataset; no external or cross-period validation is reported.
- Test prevalence is 3.4804%; accuracy is insufficient alone.
- Hybrid F1 advantage over LightGBM is small; no significance test is claimed.
- Graph neighbours are bounded samples; no match does not prove no relationship.
- Shared fingerprints do not prove ownership or fraudulent intent.
- RAG gives context, not transaction-specific evidence.
- Five selected cases are not representative.
- Scoring supports existing test IDs, not arbitrary new transactions.
- Human review is required. Production use needs independent validation, drift/calibration monitoring, security/privacy review, access controls, and approved policy.

## References

1. [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection).
2. Ke et al. (2017), [LightGBM](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html), NeurIPS.
3. Hamilton, Ying & Leskovec (2017), [Inductive Representation Learning on Large Graphs](https://proceedings.neurips.cc/paper/2017/hash/5dd9db5e-Abstract.html), NeurIPS.
4. Reimers & Gurevych (2019), [Sentence-BERT](https://aclanthology.org/D19-1410/), EMNLP-IJCNLP.
5. [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) · [FastAPI](https://fastapi.tiangolo.com/) · [Streamlit](https://docs.streamlit.io/).

<div align="center">**RISKGRAPH — Research prototype for fraud-risk scoring and evidence-oriented investigation**</div>
