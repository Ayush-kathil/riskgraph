# RiskGraph Reproducibility Guide

## Clone and install

```bash
git clone https://github.com/Ayush-kathil/riskgraph.git
cd riskgraph
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset access

Accept the IEEE-CIS competition rules at <https://www.kaggle.com/competitions/ieee-fraud-detection>, then:

```bash
pip install kaggle
kaggle competitions download -c ieee-fraud-detection -p data/raw
unzip data/raw/ieee-fraud-detection.zip -d data/raw
```

Do not commit raw competition CSV files or redistribute them outside applicable terms.

## Model and graph artifacts

Full runtime requires separately obtained, authorized artifacts under `artifacts/`. See [ARTIFACTS_AND_DOWNLOADS.md](ARTIFACTS_AND_DOWNLOADS.md). The documented GitHub Release download command is conditional on an approved archive being uploaded to that release.

## Run API and dashboard

Terminal 1:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```bash
export RISKGRAPH_API_URL=http://127.0.0.1:8000
streamlit run dashboard/app.py
```

Windows PowerShell:

```powershell
$env:RISKGRAPH_API_URL = "http://127.0.0.1:8000"
python -m streamlit run dashboard/app.py
```

## Smoke tests

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model-info
curl http://127.0.0.1:8000/cases
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"node_id":553439}'
curl -X POST http://127.0.0.1:8000/investigate -H "Content-Type: application/json" -d '{"case_id":"RISKGRAPH-0001"}'
curl http://127.0.0.1:8000/reports/RISKGRAPH-0001
```

## Recorded Kaggle verification

Prediction parity 5/5; end-to-end investigations 5/5; FastAPI in-process regression 10/10; fresh-process API and agent tests 7/7; dashboard/API checks 5/5; Streamlit AppTest initial render with zero exceptions. These are recorded workspace tests, not third-party reproduction or a security/load audit.
