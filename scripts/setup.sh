#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v uv >/dev/null 2>&1; then
  echo 'Install uv from https://docs.astral.sh/uv/getting-started/installation/ and rerun this script.' >&2
  exit 1
fi
uv venv --allow-existing .venv
uv pip install --python .venv/bin/python -r requirements.lock
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python -c 'import torch; print("PyTorch", torch.__version__, "CUDA available:", torch.cuda.is_available()); print(torch.cuda.get_device_name() if torch.cuda.is_available() else "GPU required for training/generation")'
