"""Copy the reference fields PartyMimic reads from existing 50 Hz G1 NPZ clips."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def export_clip(source: Path, output: Path) -> tuple[int, int, int]:
    with np.load(source, allow_pickle=False) as data:
        fields = {
            "fps": data["fps"],
            "joint_pos": data["joint_pos"],
            "body_pos_w": data["body_pos_w"][:, :1],
            "body_quat_w": data["body_quat_w"][:, :1],
        }
    fps = fields["fps"]
    if fps.size != 1 or float(fps.reshape(-1)[0]) != 50.0:
        raise ValueError(f"{source}: expected 50 Hz")
    frames = len(fields["joint_pos"])
    shapes = {"joint_pos": (frames, 29), "body_pos_w": (frames, 1, 3), "body_quat_w": (frames, 1, 4)}
    for key, shape in shapes.items():
        value = fields[key]
        if frames < 2 or value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"{source}: invalid {key}, expected finite float32 with shape {shape}")

    target = output / source.name
    np.savez_compressed(target, **fields)
    with np.load(target, allow_pickle=False) as result:
        if set(result.files) != fields.keys():
            raise ValueError(f"{target}: unexpected fields")
        for key, value in fields.items():
            restored = result[key]
            if restored.shape != value.shape or restored.dtype != value.dtype or restored.tobytes() != value.tobytes():
                raise ValueError(f"{target}: {key} is not bitwise identical to the source")
    return frames, source.stat().st_size, target.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="directory of existing 50 Hz G1 NPZ clips")
    parser.add_argument("--out", type=Path, required=True, help="new directory for verified compressed clips")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    source, output = args.src.resolve(), args.out.absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"output already exists: {output}")
    files = sorted(source.glob("*.npz"))
    if not files:
        parser.error(f"no NPZ clips found in {source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as tmp:
        stage = Path(tmp) / "export"
        stage.mkdir()
        frames = source_bytes = output_bytes = 0
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for count, (n, size_in, size_out) in enumerate(executor.map(partial(export_clip, output=stage), files), 1):
                frames += n
                source_bytes += size_in
                output_bytes += size_out
                if count % 1000 == 0 or count == len(files):
                    print(f"Exported and verified {count:,}/{len(files):,} clips", flush=True)

        report = {
            "source": str(source), "output": str(output), "clips": len(files), "frames": frames,
            "fps": 50, "joint_count": 29, "reference_dtype": "float32", "compression": "ZIP deflate",
            "source_npz_bytes": source_bytes, "output_npz_bytes": output_bytes, "bitwise_verified_clips": len(files),
        }
        (stage / "export_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    print(f"Published {frames:,} frames in {output} ({output_bytes:,} NPZ bytes)")


if __name__ == "__main__":
    main()
