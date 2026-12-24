# RiskGraph — Step-by-step GitHub publishing

Repository: https://github.com/Ayush-kathil/riskgraph  
Target branch: `main`

The GitHub connector could read the repository, but GitHub rejected its write operations with HTTP 403. No remote changes were made by that connector. Publish with your own authenticated Git installation.

## Part A — Export source from Kaggle

1. Open the Kaggle notebook where Cells 81I–81R were executed successfully.
2. Download `CELL_81S_export_source.py` from this documentation ZIP and open it in a text editor.
3. In Kaggle, add a new code cell, paste the full contents of that Python file, and execute the cell.
4. Wait for the cell to print `CELL 81S — SOURCE EXPORT COMPLETE` and confirm that it reports syntax, package-import, secret-pattern, and Kaggle-path checks as passed.
5. The output is `/kaggle/working/RiskGraph_GitHub_Source.zip`.
6. In Kaggle, open the notebook's **Output** or **Files** pane, locate `RiskGraph_GitHub_Source.zip`, and download it to your computer.

If Cell 81S stops with a hard-coded Kaggle path, do not bypass the check. Copy the reported path lines and resolve them before publishing.

## Part B — Prepare local project folder (Windows PowerShell)

1. Download `RiskGraph_Research_Docs.zip` and the Kaggle-generated `RiskGraph_GitHub_Source.zip` into the same local folder, for example `Downloads`.
2. Open PowerShell in that folder.
3. Clone the existing repository:

```powershell
git clone https://github.com/Ayush-kathil/riskgraph.git
cd riskgraph
```

4. Extract both archives over the repository root. Replace existing README/docs where prompted:

```powershell
Expand-Archive -Path ..\RiskGraph_Research_Docs.zip -DestinationPath . -Force
Expand-Archive -Path ..\RiskGraph_GitHub_Source.zip -DestinationPath . -Force
```

If your ZIP files are in a different folder, change the two paths accordingly.

5. Inspect the contents:

```powershell
Get-ChildItem
Get-ChildItem .\backend
Get-ChildItem .\agents
Get-ChildItem .\dashboard
Get-ChildItem .\docs -Recurse
```

Expected key files include `backend/main.py`, `backend/runtime.py`, `backend/model_service.py`, the six agent modules, `dashboard/app.py`, `requirements.txt`, `.env.example`, and `README.md`.

## Part C — Review and validate before staging

```powershell
git pull --rebase origin main
git status --short
git diff --stat
```

Check the ignore rules for large/private data:

```powershell
git check-ignore -v .env artifacts/models/full_lightgbm_v1.joblib data/raw/train_transaction.csv
```

The `artifacts/` and `data/` directories should remain out of Git. Do not stage `.env`, Kaggle credentials, API keys, model arrays, model checkpoints, or original competition CSV files.

Check staged files before committing:

```powershell
git add README.md .env.example .gitignore requirements.txt backend agents dashboard evaluation tests docs ARTIFACTS_NOT_INCLUDED.md source_manifest.json run_api.sh run_dashboard.sh
git status --short
```

If any private data, `.env`, `.joblib`, `.pt`, `.npy`, raw CSV, or ZIP archive appears in the staged list, unstage it before proceeding.

## Part D — Commit and push

Authenticate first:

```powershell
gh auth login
```

Then publish:

```powershell
git commit -m "Publish RiskGraph research prototype and reproducibility package"
git push origin main
```

Verify:

```powershell
git log -1 --oneline
git status --short
```

Open https://github.com/Ayush-kathil/riskgraph and confirm the centered RISKGRAPH title, README charts, `docs/`, backend, agents, dashboard, and evaluation files appear.

## Part E — Optional local smoke test

The public source repository intentionally does not include large model/graph artifacts. Full runtime will require authorized artifacts under `artifacts/`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

After separately obtaining authorized artifacts:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another PowerShell window:

```powershell
$env:RISKGRAPH_API_URL = "http://127.0.0.1:8000"
streamlit run dashboard/app.py
```

## Artifact release caution

Do not publish the full data-derived model/graph artifact archive to a public GitHub Release until the IEEE-CIS/Kaggle competition terms and any data redistribution restrictions have been reviewed. Keep model binaries, graph arrays, row-level feature data, and raw competition data out of the public source repository. The README's artifact download command is conditional on a separately approved release asset being uploaded.
