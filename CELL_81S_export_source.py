# CELL 81S — EXPORT A GIT-SAFE RISKGRAPH SOURCE BUNDLE FROM KAGGLE
# Run this cell in the existing Kaggle notebook after Cells 81I–81R.
# It exports source and lightweight evaluation evidence only.
# It deliberately excludes model files, graph arrays, datasets, secrets and user-level records.

from pathlib import Path
import shutil
import zipfile
import json
import re
import hashlib
import ast
import sys

RELEASE = Path('/kaggle/working/RiskGraph_Release')
CHECKPOINT = Path('/kaggle/working/RiskGraph_FullScale_Checkpoint')
STAGE = Path('/kaggle/working/RiskGraph_GitHub_Source')
OUTPUT = Path('/kaggle/working/RiskGraph_GitHub_Source.zip')

print('=' * 85)
print('CELL 81S — GIT-SAFE RISKGRAPH SOURCE EXPORT')
print('=' * 85)

if not RELEASE.exists():
    raise FileNotFoundError(f'RiskGraph release folder not found: {RELEASE}')

required_release_files = [
    'backend/main.py', 'backend/runtime.py', 'backend/model_service.py',
    'agents/schemas.py', 'agents/risk_agent.py', 'agents/graph_agent.py',
    'agents/rag_agent.py', 'agents/rag_service.py', 'agents/workflow.py',
    'dashboard/app.py'
]
missing = [p for p in required_release_files if not (RELEASE / p).is_file()]
if missing:
    raise FileNotFoundError('Missing source files in release folder: ' + ', '.join(missing))

if STAGE.exists():
    shutil.rmtree(STAGE)
STAGE.mkdir(parents=True)

# 1. Copy only source directories and small, non-row-level evaluation evidence.
for folder in ['backend', 'agents', 'dashboard', 'evaluation', 'tests']:
    source = RELEASE / folder
    if source.exists():
        shutil.copytree(
            source,
            STAGE / folder,
            ignore=shutil.ignore_patterns(
                '__pycache__', '*.pyc', '*.log', '.env', 'secrets.toml',
                '.DS_Store', '*.joblib', '*.pkl', '*.pt', '*.pth', '*.npy', '*.npz'
            ),
            dirs_exist_ok=True
        )

# 2. Convert the Kaggle package namespace to root-package imports.
for py_file in STAGE.rglob('*.py'):
    content = py_file.read_text(encoding='utf-8')
    content = content.replace('from RiskGraph_Release.agents.', 'from agents.')
    content = content.replace('import RiskGraph_Release.agents.', 'import agents.')
    content = content.replace('from RiskGraph_Release.backend.', 'from backend.')
    content = content.replace('import RiskGraph_Release.backend.', 'import backend.')
    py_file.write_text(content, encoding='utf-8')

# 3. Rebase any known Kaggle absolute artifact paths in model_service.py.
# A checkpoint-root file is mapped by filename into the corresponding artifact folder.
model_service = STAGE / 'backend' / 'model_service.py'
text = model_service.read_text(encoding='utf-8')

known_model_files = {
    'full_lightgbm_v1.joblib', 'full_graphsage_v1.pt',
    'full_preprocessing.joblib', 'full_hybrid_config.json',
    'X_test_full_recovered.joblib'
}
known_graph_files = {
    'graph_numerical_features.npy', 'graph_categorical_features.npy',
    'past_neighbor_matrix.npy', 'past_neighbor_counts.npy',
    'full_graph_labels.npy', 'graph_entity_frame.joblib',
    'graph_feature_metadata.json', 'full_graph_metadata.json', 'entity_features.json'
}
known_rag_files = {
    'riskgraph_document_vectors.npy', 'riskgraph_knowledge_chunks.json',
    'riskgraph_knowledge_documents.json', 'rag_metadata.json'
}

path_pattern = re.compile(r'''Path\([\"'](/kaggle/working/(?:RiskGraph_Release|RiskGraph_FullScale_Checkpoint)(?:/[^\"']*)?)[\"']\)''')

def rebase_kaggle_path(match):
    raw = match.group(1)
    filename = Path(raw).name
    suffix = Path(raw).parts[4:]  # after /kaggle/working/<project>
    if filename in known_model_files:
        return f'Path(__file__).resolve().parents[1] / "artifacts" / "models" / {filename!r}'
    if filename in known_graph_files:
        return f'Path(__file__).resolve().parents[1] / "artifacts" / "graph" / {filename!r}'
    if filename in known_rag_files:
        return f'Path(__file__).resolve().parents[1] / "artifacts" / "rag" / {filename!r}'
    # Rebase any path rooted in the release folder to the repository root,
    # preserving its relative suffix (for example /artifacts/models).
    release_prefix = '/kaggle/working/RiskGraph_Release'
    if raw.startswith(release_prefix):
        suffix = raw[len(release_prefix):].strip('/')
        expression = 'Path(__file__).resolve().parents[1]'
        if suffix:
            for part in Path(suffix).parts:
                expression += f' / {part!r}'
        return expression
    # A checkpoint root without a filename maps to the artifact root.
    checkpoint_prefix = '/kaggle/working/RiskGraph_FullScale_Checkpoint'
    if raw == checkpoint_prefix:
        return 'Path(__file__).resolve().parents[1] / "artifacts"'
    # Unknown checkpoint-relative files remain visible and are caught by
    # the static path audit instead of being silently guessed.
    return match.group(0)

text = path_pattern.sub(rebase_kaggle_path, text)
model_service.write_text(text, encoding='utf-8')

# 4. Add package initializers.
for package in ['backend', 'agents']:
    init_file = STAGE / package / '__init__.py'
    if not init_file.exists():
        init_file.write_text('"""RiskGraph package."""\n', encoding='utf-8')

# 5. Adapt dashboard static-data paths to the repository artifact layout.
app_file = STAGE / 'dashboard' / 'app.py'
app_text = app_file.read_text(encoding='utf-8')
app_text = app_text.replace(
    'CASE_DIR = BASE_DIR / "RiskGraph_Cases"',
    'CASE_DIR = BASE_DIR / "artifacts" / "cases"'
)
app_file.write_text(app_text, encoding='utf-8')

# Add aggregated scorecard files only (no transaction-level rows).
metric_sources = [
    (RELEASE / 'evaluation' / 'final_model_comparison.csv', STAGE / 'riskgraph_final_model_comparison.csv'),
    (CHECKPOINT / 'riskgraph_final_model_comparison.csv', STAGE / 'riskgraph_final_model_comparison.csv'),
    (CHECKPOINT / 'riskgraph_component_scorecard.csv', STAGE / 'riskgraph_component_scorecard.csv')
]
for source, destination in metric_sources:
    if source.is_file() and not destination.exists():
        shutil.copy2(source, destination)

# 6. Create root requirements, preserving project dependencies and ensuring API client support.
root_requirements = RELEASE / 'requirements.txt'
if root_requirements.exists():
    reqs = [line.strip() for line in root_requirements.read_text(encoding='utf-8').splitlines() if line.strip() and not line.lstrip().startswith('#')]
else:
    reqs = []
for package in [
    'fastapi', 'uvicorn[standard]', 'streamlit', 'pandas', 'numpy',
    'scikit-learn', 'lightgbm', 'torch', 'joblib', 'plotly',
    'sentence-transformers', 'langgraph', 'pydantic', 'requests'
]:
    if not any(line.lower().split('=')[0].split('>')[0].split('<')[0].strip() == package.lower() for line in reqs):
        reqs.append(package)
(STAGE / 'requirements.txt').write_text('\n'.join(reqs) + '\n', encoding='utf-8')

# 7. Git hygiene, environment sample and launch scripts.
gitignore = '''.env\n.env.*\n!.env.example\n*.pem\n*.key\nsecrets.toml\n.streamlit/secrets.toml\n*.joblib\n*.pkl\n*.pt\n*.pth\n*.npy\n*.npz\n*.zip\n*.log\ndata/\ndatasets/\nartifacts/\noutputs/\nRiskGraph_FullScale_Checkpoint/\ntrain_transaction.csv\ntrain_identity.csv\ntest_transaction.csv\ntest_identity.csv\nfull_riskgraph_test_predictions.csv\n__pycache__/\n*.py[cod]\n.ipynb_checkpoints/\n.venv/\nvenv/\n.DS_Store\n'''
(STAGE / '.gitignore').write_text(gitignore, encoding='utf-8')
(STAGE / '.env.example').write_text(
    'RISKGRAPH_API_URL=http://127.0.0.1:8000\n'
    'RISKGRAPH_RAG_DIR=artifacts/rag\n'
    'GEMINI_API_KEY=\n', encoding='utf-8'
)
(STAGE / 'ARTIFACTS_NOT_INCLUDED.md').write_text(
    '# Large artifacts not included\n\n'
    'This source bundle excludes trained model binaries, graph NumPy arrays, '
    'derived row-level transaction data, original IEEE-CIS CSV files, Kaggle input files, '
    'credentials, and secrets. Obtain authorized artifacts separately and place them under '
    '`artifacts/`. Check the applicable Kaggle competition rules before redistribution.\n',
    encoding='utf-8'
)
(STAGE / 'run_api.sh').write_text(
    '#!/usr/bin/env bash\nset -e\ncd "$(dirname "$0")"\npython -m uvicorn backend.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"\n',
    encoding='utf-8'
)
(STAGE / 'run_dashboard.sh').write_text(
    '#!/usr/bin/env bash\nset -e\ncd "$(dirname "$0")"\nexport RISKGRAPH_API_URL="${RISKGRAPH_API_URL:-http://127.0.0.1:8000}"\npython -m streamlit run dashboard/app.py --server.address "${HOST:-127.0.0.1}" --server.port "${STREAMLIT_PORT:-8501}"\n',
    encoding='utf-8'
)

# 8. Static path and syntax audit.
syntax_errors = []
for py_file in STAGE.rglob('*.py'):
    try:
        ast.parse(py_file.read_text(encoding='utf-8'))
    except SyntaxError as exc:
        syntax_errors.append(f'{py_file.relative_to(STAGE)}:{exc.lineno}:{exc.msg}')
if syntax_errors:
    raise RuntimeError('Python syntax errors: ' + '; '.join(syntax_errors))

remaining_kaggle_paths = []
for py_file in STAGE.rglob('*.py'):
    for line_no, line in enumerate(py_file.read_text(encoding='utf-8').splitlines(), start=1):
        if '/kaggle/working/' in line or '/kaggle/input/' in line:
            remaining_kaggle_paths.append(f'{py_file.relative_to(STAGE)}:{line_no}: {line.strip()[:180]}')
if remaining_kaggle_paths:
    print('[REVIEW REQUIRED] Kaggle-specific hard-coded paths remain:')
    for item in remaining_kaggle_paths[:30]:
        print(' ', item)
    raise RuntimeError('Resolve the listed hard-coded paths before publishing the source bundle.')

# 9. Import test of root packages. This imports modules but does not initialize artifact-heavy runtime.
sys.path.insert(0, str(STAGE))
try:
    import backend.main
    import agents.workflow
    print('[PASS] Root-package imports validated.')
except Exception as exc:
    raise RuntimeError(f'Root-package import test failed: {exc!r}')
finally:
    sys.path.remove(str(STAGE))

# 10. Obvious secret-pattern scan.
secret_patterns = [
    re.compile(r'AIza[0-9A-Za-z_-]{30,}'),
    re.compile(r'(?i)(api[_-]?key|secret|password|access[_-]?token)\s*[:=]\s*[\'\"][^\'\"]{12,}[\'\"]')
]
findings = []
for path in STAGE.rglob('*'):
    if not path.is_file() or path.suffix.lower() not in {'.py', '.sh', '.toml', '.yaml', '.yml', '.json', '.txt'}:
        continue
    try:
        source_text = path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        continue
    for pattern in secret_patterns:
        if pattern.search(source_text):
            findings.append(str(path.relative_to(STAGE)))
            break
if findings:
    raise RuntimeError('Potential secret-like content found: ' + ', '.join(sorted(set(findings))))

manifest = {
    'project': 'RiskGraph',
    'included_directories': ['backend', 'agents', 'dashboard', 'evaluation', 'tests'],
    'excluded': ['model binaries', 'graph arrays', 'row-level derived transaction data', 'raw datasets', 'credentials', 'secrets'],
    'required_files': required_release_files + ['requirements.txt', '.gitignore', '.env.example'],
    'files': sorted(str(p.relative_to(STAGE)) for p in STAGE.rglob('*') if p.is_file())
}
(STAGE / 'source_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

if OUTPUT.exists():
    OUTPUT.unlink()
with zipfile.ZipFile(OUTPUT, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
    for path in sorted(STAGE.rglob('*')):
        if path.is_file():
            archive.write(path, path.relative_to(STAGE))

sha256 = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
print('\n' + '=' * 85)
print('CELL 81S — SOURCE EXPORT COMPLETE')
print('=' * 85)
print('Source files:', len(manifest['files']))
print('Archive:', OUTPUT)
print('Size MB:', round(OUTPUT.stat().st_size / (1024 ** 2), 2))
print('SHA256:', sha256)
print('[PASS] Root-package imports validated.')
print('[PASS] Python syntax validated.')
print('[PASS] Kaggle absolute-path scan passed.')
print('[PASS] Obvious secret-pattern scan passed.')
print('[PASS] Large model, graph, raw dataset, and row-level files excluded.')
print('=' * 85)
