#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

export PYTHONPATH="$(dirname "$(pwd)"):${PYTHONPATH:-}"

streamlit run app.py \
    --server.address 0.0.0.0 \
    --server.port "${STREAMLIT_PORT:-8501}"
