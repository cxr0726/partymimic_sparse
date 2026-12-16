#!/usr/bin/env bash
# Run from the OpenLambda training project. No repository checkout is overwritten.
set -euo pipefail
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
work=$PWD
ol="${L9_OPENLAMBDA_PYTHON:-$work/.venv/bin/python}"
export L9_OPENLAMBDA_PYTHON="$ol" L9_OPENLAMBDA_ROOT="$kit"
export L9_PARTYMIMIC_ROOT="$kit"
if [[ -z ${L9_PARTYMIMIC_PYTHON:-} ]]; then
  export L9_PARTYMIMIC_PYTHON="$(dirname "$work")/PartyMimic/.venv/bin/python"
  if [[ ! -x "$L9_PARTYMIMIC_PYTHON" ]]; then
    export L9_PARTYMIMIC_PYTHON="$kit/.venv/bin/python"
  fi
fi
export PYTHONPATH="$kit/src" PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=297
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
steps="${STEPS:-5000}"
case "$steps" in 5000|10000) ;; *) echo "Use STEPS=5000 or STEPS=10000"; exit 2;; esac
cfg="$kit/recovery_$((steps/1000))k.json"
export L9_ROUND_OUTPUT="${L9_ROUND_OUTPUT:-$work/outputs/l9_recovery_round1_lora32_${steps}_strict25}"
export L9_TRAIN_DATA="${L9_TRAIN_DATA:-$work/data/l9_v2_new}"
if [[ -z ${L9_BASE_CKPT:-} ]]; then
  for name in lora_r32 lora32; do
    trial="$work/outputs/l9_v2_p1a_sparse5_posttrain_${name}/ckpt-30000"
    if [[ -f "$trial/model.safetensors" ]]; then export L9_BASE_CKPT=$trial;break;fi
  done
fi
: "${L9_BASE_CKPT:?Set L9_BASE_CKPT to the absolute ckpt-30000 folder}"
[[ -x "$ol" && -x "$L9_PARTYMIMIC_PYTHON" ]] || { echo "Missing training or simulation Python. Check .venv paths.";exit 2; }
for path in "$L9_TRAIN_DATA" "$L9_ROUND_OUTPUT" "$L9_BASE_CKPT"; do
  [[ "$path" = /* ]] || { echo "Use absolute paths: $path"; exit 2; }
done
export L9_GROUPS="${L9_GROUPS:-val15,train50,p1a25}"
bundle="$L9_TRAIN_DATA/l9_recovery_round1"
pm=("$L9_PARTYMIMIC_PYTHON" -u "$kit/tools/eval/eval_l9_checkpoint.py")
launch=("$ol" -m lambda0 train --config "$cfg" --batch-size "${BATCH_SIZE:-2}")
case "${1:-check}" in
  check)
    (cd "$L9_TRAIN_DATA" && sha256sum --quiet -c "$kit/recovery.sha256")
    "${launch[@]}" --check-only
    "$ol" "$kit/scripts/check_sparse5_recovery.py" --bundle "$bundle" --reference-bundle "$L9_BASE_CKPT/data_bundle" --num-workers 2 --batches 8
    "${pm[@]}" --check-bundle "$bundle"
    ;;
  smoke) "${pm[@]}" --model "$L9_BASE_CKPT" --smoke --output "${L9_BASE_EVAL:-${L9_ROUND_OUTPUT}_base}" ;;
  base) "${pm[@]}" --model "$L9_BASE_CKPT" --output "${L9_BASE_EVAL:-${L9_ROUND_OUTPUT}_base}" ;;
  train) exec "${launch[@]}" ;;
  resume) exec "${launch[@]}" --resume auto ;;
  eval) "${pm[@]}" --model "${2:?Pass the checkpoint directory}" --output "$L9_ROUND_OUTPUT/vla_eval" ;;
  final) "${pm[@]}" --model "${2:?Pass the checkpoint directory}" --groups unseen20 --output "${L9_ROUND_OUTPUT}_unseen20" ;;
  *) echo "Use check, smoke, base, train, resume, eval CKPT or final CKPT";exit 2 ;;
esac
