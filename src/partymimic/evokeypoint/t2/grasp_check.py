"""Probe T2 pickup robustness with deterministic right-wrist reference errors."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..controller import Sparse5Controller
from ..l9.replay import sliding_windows
from ..skill import FPS, _quintic
from . import DEFAULT_ONNX, metrics
from .replay import load_reference, require_accepted
from .scene import T2Scene

AXES = {
    "front": (1, 0, 0),
    "back": (-1, 0, 0),
    "left": (0, 1, 0),
    "right": (0, -1, 0),
    "up": (0, 0, 1),
    "down": (0, 0, -1),
}


DIAGONALS = {
    f"{x_name}_{y_name}": np.array([x, y, 0]) / np.sqrt(2.0)
    for x_name, x in (("front", 1), ("back", -1))
    for y_name, y in (("left", 1), ("right", -1))
}


def perturb(cmd, yaw, close, delta):
    """Ramp the bias in the archived pelvis heading frame before closure."""
    ramp = _quintic(np.clip((np.arange(len(cmd)) - (close - 25)) / 20, 0, 1))
    result = cmd.copy()
    result[:, 3, :3] += ramp[:, None] * yaw.apply(delta)
    return result


def _result(loads, height, upright):
    peaks = loads.max(axis=1)
    contact = peaks[:, metrics.RIGHT] > 0.1
    picked = contact & (height >= 0.05)
    if not picked.any():
        return {"passed": False, "failure": "no_lift"}
    lift = np.flatnonzero(picked)[0]
    gap = np.diff(np.flatnonzero(np.r_[True, contact[lift:], True])).max() - 1
    passed = (
        picked[-1]
        and gap <= 2
        and peaks[lift:, metrics.OUTSIDE].max() <= 1
        and upright.all()
    )
    return {
        "passed": bool(passed),
        "max_gap_ticks": int(gap),
        "end_lift_m": float(height[-1]),
        "continuous_contact_200hz": bool((loads[lift:, :, metrics.RIGHT] > 0.1).all()),
    }


def check(run, onnx=DEFAULT_ONNX, *, diagonal=False):
    """Only perturb the pickup and early carry. Never export these as IK labels."""
    report = json.loads((run / "report.json").read_text())
    require_accepted(report)
    scene = T2Scene(anchors=report["anchors"])
    ctrl = Sparse5Controller(onnx, scene)
    initial, cmd, hand, _, expected, _ = load_reference(run / "reference_1d.npz", scene)
    scene.restore(initial)
    z0 = scene.data.qpos[scene.bottle_qadr + 2]
    with np.load(run / "reference_1d.npz", allow_pickle=False) as z:
        angles = Rotation.from_quat(
            z["obs_meas_pelvis_pose_w"][:, 3:], scalar_first=True
        ).as_euler("ZYX")[:, 0]
    yaw = Rotation.from_euler("z", angles[:, None])
    close = int(np.flatnonzero(hand[:, 1] > 0)[0])
    begin = close - 25 - ctrl.future
    end = report["replay"]["lift_frame"] + 2 * FPS + 1
    if begin < 0 or end + ctrl.future > len(cmd):
        raise ValueError("Incomplete T2 pickup window")
    # Share only the prefix before the error enters the controller lookahead.
    for i, window in enumerate(sliding_windows(cmd)[:begin]):
        scene.step(ctrl.act(window), hand[i])
        np.testing.assert_array_equal(scene.data.qpos, expected[i])
    prefix = scene.snapshot(), ctrl.snapshot()
    channels = metrics._channels(scene)

    def trial(delta):
        scene.restore(prefix[0])
        ctrl.restore(prefix[1])
        edited = perturb(cmd, yaw, close, delta)
        windows = sliding_windows(edited, ctrl.future)
        loads = np.zeros((end - begin, 4, 8))
        heights = np.empty(end - begin)
        upright = np.empty(end - begin, dtype=bool)

        def observer(current, k):
            loads[j, k] = metrics._loads(current, channels)

        for j, i in enumerate(range(begin, end)):
            scene.step(ctrl.act(windows[i]), hand[i], substep_observer=observer)
            pelvis = scene.data.body("pelvis")
            heights[j] = scene.data.qpos[scene.bottle_qadr + 2] - z0
            upright[j] = pelvis.xpos[2] > 0.34 and pelvis.xmat[8] > 0.4
            if not np.any(delta):
                np.testing.assert_array_equal(scene.data.qpos, expected[i])
        return _result(loads, heights, upright)

    baseline = trial(np.zeros(3))
    trials = {
        f"{axis}_{cm}cm": trial(np.array(vector) * 0.01 * cm)
        for cm in (1, 2)
        for axis, vector in (DIAGONALS if diagonal else AXES).items()
    }
    return {
        "baseline": baseline,
        "passed": sum(t["passed"] for t in trials.values()),
        "total": len(trials),
        "trials": trials,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument(
        "--diagonal", action="store_true", help="Use four held-out XY diagonals"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            check(args.run, args.onnx, diagonal=args.diagonal),
            indent=2,
            allow_nan=False,
        )
    )
