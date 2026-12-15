#!/usr/bin/env bash
# One-time setup for the autoresearch audit on an Apple Silicon Mac.
#  1. clones the MLX port of autoresearch at the pinned commit into upstream-mlx/
#  2. creates upstream-mlx/.venv from its uv.lock
#  3. downloads 10 ClimbMix shards + the val shard (about 1 GB) into ~/.cache/autoresearch
#     and trains the tokenizer
# Safe to re-run: each step is skipped when already done.
set -euo pipefail
cd "$(dirname "$0")"

REPO=https://github.com/trevin-creator/autoresearch-mlx.git
COMMIT=766a25ff22afa799efd8d0aa450a4348e4749df2

[ "$(uname -s)-$(uname -m)" = "Darwin-arm64" ] || { echo "needs an Apple Silicon Mac (MLX)"; exit 1; }
PY=""
for v in 3.11 3.12 3.13 3.10; do
  if command -v "python$v" >/dev/null; then PY="python$v"; break; fi
done
[ -n "$PY" ] || { echo "needs Python 3.10-3.13 (mlx/upstream do not support 3.14): brew install python@3.11"; exit 1; }

if [ ! -d upstream-mlx/.git ]; then
  git clone "$REPO" upstream-mlx
fi
git -C upstream-mlx fetch --quiet origin
git -C upstream-mlx checkout --quiet "$COMMIT"
echo "upstream-mlx at $(git -C upstream-mlx rev-parse --short HEAD)"

if [ ! -x upstream-mlx/.venv/bin/python ]; then
  "$PY" -m venv upstream-mlx/.venv
fi
upstream-mlx/.venv/bin/pip install --quiet --upgrade pip
upstream-mlx/.venv/bin/pip install --quiet -r requirements.txt
upstream-mlx/.venv/bin/python -c "import mlx.core as mx; print('mlx', mx.__version__, mx.default_device())"

if [ -d ~/.cache/autoresearch/tokenizer ] && ls ~/.cache/autoresearch/data/*.parquet >/dev/null 2>&1; then
  echo "data and tokenizer already in ~/.cache/autoresearch"
else
  (cd upstream-mlx && .venv/bin/python prepare.py)
fi

sysctl -n machdep.cpu.brand_string
echo "RAM: $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
echo "next: upstream-mlx/.venv/bin/python e0_noise.py --dry"
