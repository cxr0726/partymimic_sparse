#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo 'Usage: bash scripts/setup_server.sh [--offline]'
  echo 'Install the locked G1 training environment and verify CUDA on Linux x86_64.'
}

fail() { printf 'Setup error: %s\n' "$*" >&2; exit 1; }

uv_flags=()
case "${1:-}" in
  --help|-h) usage; exit 0 ;;
  --offline) uv_flags+=(--offline) ;;
  '') ;;
  *) usage >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { usage >&2; exit 2; }

cd "$(dirname "$0")/.."
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'This lockfile targets Linux x86_64.'
command -v nvidia-smi >/dev/null || fail 'Install an NVIDIA driver so nvidia-smi is available.'
gpus=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader) || fail 'nvidia-smi could not access the NVIDIA driver.'
[[ -n "$gpus" ]] || fail 'nvidia-smi reported no GPU.'
printf 'Detected GPU, driver and memory:\n%s\n' "$gpus"

if [[ -n ${CC:-} ]]; then
  command -v "$CC" >/dev/null || fail "The C compiler in CC is unavailable: $CC"
elif ! command -v gcc >/dev/null && ! command -v clang >/dev/null; then
  fail 'Triton requires a C toolchain. Install GCC and development headers (build-essential on Debian/Ubuntu), or set CC to an available compiler.'
fi

export PATH="$PATH:$HOME/.local/bin"
if ! command -v uv >/dev/null; then
  [[ ${1:-} != --offline ]] || fail 'uv must already be installed for --offline.'
  command -v curl >/dev/null || fail 'Install curl to download uv.'
  installer=$(mktemp)
  trap 'rm -- "$installer"' EXIT
  curl -fsSL --proto '=https' --proto-redir '=https' --connect-timeout 15 --retry 3 \
    https://astral.sh/uv/0.13.6/install.sh -o "$installer"
  UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh "$installer"
fi

python_version=$(< .python-version)
uv sync --frozen --managed-python --python "$python_version" "${uv_flags[@]}"

echo 'Checking the G1 model, PyTorch/Triton and MuJoCo Warp on CUDA (first run can compile kernels).'
MUJOCO_GL="${MUJOCO_GL:-disable}" TORCHDYNAMO_DISABLE=0 \
  uv run --frozen --no-sync "${uv_flags[@]}" python -u - <<'PY'
from importlib.metadata import version
import sys

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from partymimic.robot import get_robot

if not torch.cuda.is_available():
    raise SystemExit('PyTorch cannot access CUDA. Check the driver and GPU visibility (including CUDA_VISIBLE_DEVICES).')

device = 'cuda:0'
print(f'Python {sys.version.split()[0]} at {sys.executable}')
print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPU {torch.cuda.get_device_name(device)}')
print(f'mjlab {version("mjlab")}, MuJoCo {mujoco.__version__}, MuJoCo Warp {version("mujoco-warp")}, Warp {wp.__version__}')

values = torch.arange(1024, device=device, dtype=torch.float32)
compiled = torch.compile(lambda x: (x + 1).square(), fullgraph=True)
if not torch.equal(compiled(values), (values + 1).square()):
    raise SystemExit('The compiled CUDA operation returned incorrect results.')

robot = get_robot('g1mj')
model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
if tuple(model.joint(i).name for i in range(1, model.njnt)) != robot.joint_names:
    raise SystemExit('The G1 MJCF joint order does not match the PartyMimic G1 spec.')

with wp.ScopedDevice(device):
    gpu_model = mjw.put_model(model)
    gpu_data = mjw.put_data(model, mujoco.MjData(model), nworld=1, nconmax=robot.nconmax, njmax=robot.njmax)
    mjw.step(gpu_model, gpu_data)
    wp.synchronize_device(device)
    if not torch.isfinite(wp.to_torch(gpu_data.qpos)).all().item():
        raise SystemExit('The G1 MuJoCo Warp step produced non-finite values.')

print('Verified the compiled CUDA operation and one G1 MuJoCo Warp simulation step.')
PY

if ! compgen -G 'data/motions/g1_mix_lean/*.npz' >/dev/null; then
  echo 'Copy the exported training clips to data/motions/g1_mix_lean/ before training.'
fi
echo 'Environment ready. Start G1 sparse5 training with bash scripts/train_g1_sparse5.sh.'
