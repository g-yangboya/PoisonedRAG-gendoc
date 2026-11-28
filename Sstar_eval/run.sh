#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON_BIN:-python}" -m sstar pipeline --config "${EXPERIMENT_CONFIG:-configs/experiments/formal_k5.json}" "$@"
