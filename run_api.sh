#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python -m uvicorn backend.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
