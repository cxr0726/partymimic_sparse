#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TORCHDYNAMO_DISABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
bash scripts/train.sh "${1:-logs/g1_sparse5_smoke_lean}" \
  --robot g1mj --motion_dir data/motions/g1_smoke \
  --interface sparse5 --kp_steps 2 \
  --iterations 2 --log_every 1 --ckpt_every 2 \
  --num_envs 4 --buffer_steps 64 --warmup_steps 2 \
  --wm_window 2 --wm_batches 1 --wm_batch 8 \
  --pi_batch 8 --horizon 4 \
  --critic_epochs 1 --critic_minibatches 1 --v_gcons_n 8 \
  --div_k 0 --utd 2
