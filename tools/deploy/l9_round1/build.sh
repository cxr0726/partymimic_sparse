#!/usr/bin/env bash
# Optional assets for a clean simulation host. Code and configs come from Git.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
dst=${1:-results/humano_l9/round1_runtime}
mkdir -p "$dst"
dst=$(cd "$dst" && pwd -P)
archive=l9_round1_runtime.tar.gz
tmp=$(mktemp -d "$dst/.build.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

python3 - <<'PY' > "$tmp/files"
import json
from pathlib import Path

data = Path("data/humano_l9")
res = data / "resources"
for path in (
    Path("results/humano_a3/sparse5.onnx"),
    Path("results/humano_a3/sparse5.yaml"),
    data / "skills/episode_000002.json",
):
    print(path)
for folder in (
    res / "robots/g1_sonic",
    res / "objects/rigid/apple/apple_001/original/output_mjcf",
    res / "objects/rigid/picnic_basket/picnic_basket_009/original/output_mjcf",
):
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".stl", ".obj", ".xml"})
    if not files:
        raise FileNotFoundError(folder)
    for path in files:
        print(path)

cases = json.loads(Path("manifests/humano_l9_module3_p1a25.json").read_text())
names = {row["case"] for row in cases}
if len(names) != 25 or any(Path(name).name != name for name in names):
    raise ValueError("Expected 25 unique P1-A starts")
for name in sorted(names):
    print(data / "p1a_starts" / f"{name}.npz")
PY
# Follow the local robot symlink, without packing unselected episodes or directories.
tar --dereference --no-recursion --verbatim-files-from --owner=0 --group=0 --numeric-owner \
    --mtime=@0 -czf "$tmp/$archive" -T "$tmp/files"
(cd "$tmp" && sha256sum "$archive" > "$archive.sha256")
mv "$tmp/$archive" "$tmp/$archive.sha256" "$dst/"
echo "Packed $(wc -l < "$tmp/files") files in $dst/$archive"
