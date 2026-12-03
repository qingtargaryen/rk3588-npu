#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="bindings/python${PYTHONPATH:+:$PYTHONPATH}"

exec "${PYTHON:-python3}" tests/golden/run_pc.py "$@"
