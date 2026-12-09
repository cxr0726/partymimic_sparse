#!/usr/bin/env python3
"""Export 50/15 & 50/20 validated HUMANO L-9 runs to Parquet + 640x360 MP4 for OpenLambda."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from partymimic.evokeypoint.l9.vla_export import export_l9_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export validated L-9 plan_a runs into LeRobot/OpenLambda Parquet + MP4."
    )
    parser.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more validated L-9 run directories containing report.json & reference_1d.npz.",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/humano_l9"))
    parser.add_argument(
        "--onnx", type=Path, default=Path("results/humano_a3/sparse5.onnx")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset-name", type=str, default="humano_l9_sparse5")
    parser.add_argument("--no-rgb", action="store_true", help="Skip MP4 rendering (diagnostics).")
    args = parser.parse_args()

    summary = export_l9_dataset(
        args.runs,
        data_root=args.data_root,
        onnx=args.onnx,
        out_root=args.out,
        dataset_name=args.dataset_name,
        render_rgb=not args.no_rgb,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
