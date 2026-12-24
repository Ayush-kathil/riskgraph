#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

uvicorn RiskGraph_Release.backend.main:app \
    --host 0.0.0.0 \
    --port "${PORT:-8000}"
