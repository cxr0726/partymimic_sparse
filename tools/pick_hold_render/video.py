"""Encode one complete 50 Hz episode from the renderer's pre-action images."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from partymimic.evokeypoint.skill import FPS


def check_stream(path, count, size, pix_fmt, gop, codec):
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,time_base,avg_frame_rate:frame=pts,pkt_pts,key_frame",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    (stream,) = info["streams"]
    frames = info["frames"]
    if (
        stream["codec_name"] != codec
        or stream["pix_fmt"] != pix_fmt
        or (stream["width"], stream["height"]) != size
        or Fraction(stream["avg_frame_rate"]) != FPS
        or len(frames) != count
    ):
        raise ValueError("Unexpected video format or frame count")
    tick = Fraction(stream["time_base"]) * FPS
    last_key = -gop
    for index, frame in enumerate(frames):
        # FFmpeg 4 reports this field as pkt_pts, newer releases use pts.
        pts = frame.get("pts", frame.get("pkt_pts"))
        if pts is None or pts * tick != index:
            raise ValueError(f"Presentation timestamp differs from pre[{index}]")
        if frame["key_frame"]:
            last_key = index
        if index - last_key >= gop:
            raise ValueError(f"Missing keyframe at or before pre[{index}]")
    return stream


def encoder_settings(codec, crf, gop, pix_fmt, bframes):
    if gop < 1 or pix_fmt not in ("yuv420p", "yuv444p"):
        raise ValueError("Invalid maximum GOP or pixel format")
    if codec == "h264":
        crf = 18 if crf is None else crf
        bframes = 3 if bframes is None else bframes
        if not 0 <= crf <= 51 or not 0 <= bframes <= 3:
            raise ValueError("Expected H.264 CRF 0..51 and 0..3 B-frames")
        settings = {"encoder": "libx264", "preset": "medium", "max_b_frames": bframes}
        options = ["-preset", "medium", "-bf", str(bframes)]
    elif codec == "av1":
        crf = 28 if crf is None else crf
        if not 0 <= crf <= 63 or bframes is not None or pix_fmt != "yuv420p":
            raise ValueError(
                "AV1 export uses CRF 0..63, yuv420p and no --bframes option"
            )
        settings = {"encoder": "libaom-av1", "cpu_used": 7, "row_mt": True}
        options = ["-b:v", "0", "-cpu-used", "7", "-row-mt", "1"]
    else:
        raise ValueError("Unknown video codec")
    settings.update(crf=crf, max_gop=gop)
    return settings, options


def encode_episode(
    rgb_dir,
    dest,
    count,
    size,
    *,
    codec="h264",
    crf=None,
    gop=15,
    pix_fmt="yuv420p",
    bframes=None,
    raw=False,
):
    """Accept only complete sequences. Publish the MP4 after decoding every PTS."""
    settings, options = encoder_settings(codec, crf, gop, pix_fmt, bframes)
    if count < 1:
        raise ValueError("Expected a nonempty episode")
    source = ["-framerate", str(FPS), "-start_number", "0", "-i", "%04d.png"]
    if raw:
        w, h = size
        if (rgb_dir / "frames.rgb").stat().st_size != count * w * h * 3:
            raise ValueError("RGB24 size disagrees with the control timeline")
        source = [
            "-f",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(FPS),
            "-i",
            "frames.rgb",
        ]
    elif sorted(p.name for p in rgb_dir.glob("*.png")) != sorted(
        f"{i:04d}.png" for i in range(count)
    ):
        raise ValueError("Expected one RGB PNG per control tick, starting at zero")
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp).resolve() / "ego.mp4"
        # A relative template avoids interpreting '%' in the parent directory.
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-filter_threads",
                "1",
                "-threads",
                "1",
                *source,
                "-vf",
                "format=rgb24",
                "-an",
                "-c:v",
                settings["encoder"],
                *options,
                "-crf",
                str(settings["crf"]),
                "-pix_fmt",
                pix_fmt,
                "-g",
                str(gop),
                "-threads",
                "2",
                "-movflags",
                "+faststart",
                str(path),
            ],
            cwd=rgb_dir,
            check=True,
        )
        stream = check_stream(path, count, size, pix_fmt, gop, codec)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        path.rename(dest)
    return {
        **stream,
        "frames": count,
        **settings,
        "bytes": dest.stat().st_size,
        "sha256": sha,
    }
