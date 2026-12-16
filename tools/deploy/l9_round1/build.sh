#!/usr/bin/env bash
# Assemble only runtime inputs. Run from the PartyMimic repo using the paired
# OpenLambda checkout and a *new* destination. No model or training data copied.
set -euo pipefail
cd "$(dirname "$0")/../../.."
ol=${L9_OPENLAMBDA_ROOT:-"$(dirname "$PWD")/openlambda"}
data=${L9_TRAIN_DATA:-"$PWD/data_vla/l9_v2_new"}
dst=${1:-results/humano_l9/round1_server}
mkdir -p "$dst"
dst=$(cd "$dst" && pwd -P)
k="$dst/L9Round1"
mkdir "$k"
mkdir -p "$k"/{src/lambda0,tools/eval}
git archive HEAD src/partymimic pyproject.toml LICENSE THIRD_PARTY_NOTICES.md README.md uv.lock .python-version \
    manifests/humano_l9_module3_{train50,p1a25,val15,unseen20}.json | tar xf - -C "$k"
cp tools/eval/eval_l9_checkpoint.py "$k/tools/eval/"
cp tools/deploy/l9_round1/run.sh "$k/"
cp tools/deploy/l9_round1/README.md "$k/ROUND1.md"
git -C "$ol" archive HEAD:src/openlambda | tar xf - -C "$k/src/lambda0"
git -C "$ol" archive HEAD scripts/{sparse5_eval_worker,check_sparse5_recovery}.py | tar xf - -C "$k"
cp "$ol/LICENSE" "$k/LICENSE-OpenLambda"
cp "$ol/NOTICE" "$k/NOTICE-OpenLambda"
# Dereference the local robots symlink. Package paths relative to the runtime.
tar -chf - results/humano_a3/sparse5.{onnx,yaml} data/humano_l9/{skills/episode_000002.json,p1a_starts,resources/robots/g1_sonic,resources/objects} | tar xf - -C "$k"
.venv/bin/python - "$k" "$ol" <<'PY'
import json
import sys
from pathlib import Path
k,ol=map(Path,sys.argv[1:])
cfg=json.loads((ol/"configs/lambda0/posttrain/partymimic_l9/sparse5_lora32_recovery_round1.train.json").read_text())
if cfg["training"]["sparse5_block_weights"] is not False:
    raise ValueError("Use the paired dev revision with the original unweighted action loss.")
cfg.update(model="$L9_BASE_CKPT",data="$L9_TRAIN_DATA/l9_recovery_round1",
           data_root="$L9_TRAIN_DATA",output="$L9_ROUND_OUTPUT")
for n in (5,10):
    cfg["training"].update(l9_checkpoint_eval=True,iters=n*1000)
    (k/f"recovery_{n}k.json").write_text(json.dumps(cfg,indent=2)+"\n")
PY
(cd "$data" && find l9_recovery_round1 -type f -print0 | sort -z | xargs -0 sha256sum) > "$k/recovery.sha256"
(cd "$dst" && tar czf L9Round1.tar.gz L9Round1 && sha256sum L9Round1.tar.gz > L9Round1.tar.gz.sha256)
