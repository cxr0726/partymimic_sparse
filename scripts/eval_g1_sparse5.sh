#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT=${1:?usage: bash scripts/eval_g1_sparse5.sh path/to/sparse5/checkpoint.pt}; shift
mkdir -p results/eval
export PM_LAZY_FK=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
uv run --frozen python tools/eval_chunks.py --ckpt "$CKPT" \
  --motion_dir data/motions/g1_mix_lean --out results/eval/g1_sparse5_library.json \
  --worlds 128 --group 512 "$@"
