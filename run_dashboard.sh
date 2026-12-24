#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export RISKGRAPH_API_URL="${RISKGRAPH_API_URL:-http://127.0.0.1:8000}"
python -m streamlit run dashboard/app.py --server.address "${HOST:-127.0.0.1}" --server.port "${STREAMLIT_PORT:-8501}"
