"""Package verified 1-D L-9 repairs and the original P1-A split for OpenLambda."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from partymimic.evokeypoint.l9.recovery_utils.training_data import export_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="Frozen LoRA round-0 checkpoint"
    )
    parser.add_argument("--data-root", type=Path, default=Path("data_vla/l9_v2_new"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=Path("data/humano_l9"))
    parser.add_argument(
        "--onnx", type=Path, default=Path("results/humano_a3/sparse5.onnx")
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifests/humano_l9_module3_train50.json"),
    )
    parser.add_argument(
        "--fm-report",
        type=Path,
        help="Optional FM annotation, never used for filtering",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--fm-cache",
        type=Path,
        help="Optionally save only the four raw FM observation frames per new episode",
    )
    parser.add_argument("--recovery-share", type=float, default=0.30)
    parser.add_argument(
        "--base-bundle",
        type=Path,
        help="Carry forward prior repairs, keeping episode indices and media unchanged",
    )
    parser.add_argument(
        "runs",
        type=Path,
        nargs="+",
        help="P0 train repair directories. Render directly if rgb.npy is absent.",
    )
    args = parser.parse_args()
    manifests = Path(__file__).resolve().parents[2] / "manifests"
    forbidden = {
        x["case"]
        for suffix in ("val15", "unseen20")
        for x in json.loads(
            (manifests / f"humano_l9_module3_{suffix}.json").read_text()
        )
    }
    cases = json.loads(args.manifest.read_text())
    del args.manifest
    if args.fm_cache:
        from tools.eval.l9_recovery_fm import NoDiagnosticWindow, recovery_starts

        folder = args.fm_cache
        folder.mkdir(exist_ok=True, parents=True)
        args.fm_cache = {}
        for path in args.runs:
            md = json.loads((path / "metadata.json").read_text())
            try:
                ticks = recovery_starts(md["length"], md["segments"], certified=True)
            except NoDiagnosticWindow:
                continue
            args.fm_cache[md["case"]] = (folder, ticks)
    info = export_bundle(**vars(args), cases=cases, forbidden=forbidden)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
