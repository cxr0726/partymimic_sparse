#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/train.sh logs/g1_sparse5_s0 \
  --robot g1mj --motion_dir data/motions/g1_mix_lean --interface sparse5 --seed 0 "$@"
