"""Certify and archive a T2 episode on the same strict 1D clock as L9."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from partymimic.g1.g1_constants import G1_JOINT_NAMES

from ..l9.collector import _fk_certificate_1d
from ..l9.replay import sliding_windows
from ..l9.vla_check import vla_command_steps
from ..vla_chunk import ACTION_CONTRACT, ReplayChunkSource
from .metrics import DELIVERY_GATES

STAGE_NAMES = ("approach", "grasp", "carry", "place", "settle")
EXECUTE = (15, 20)


def _finite(array, shape, name):
    values = np.asarray(array, dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite {name} with shape {shape}")
    return values


def _inputs(scene, initial_state, cmd, hand, witness):
    n = len(cmd)
    if not n or not np.isclose(scene.model.opt.timestep, 0.005):
        raise ValueError("Expected nonempty commands in the 200 Hz T2 scene")
    indices = [scene.model.joint(j).qposadr.item() for j in G1_JOINT_NAMES]
    if not np.array_equal(indices, scene.q_indices):
        raise ValueError("IK and controller joint orders disagree")
    initial = _finite(initial_state, scene.snapshot().shape, "initial state")
    cmd = _finite(cmd, (n, 6, 7), "Sparse5 reference")
    hand = _finite(hand, (n, 2), "Dex3 targets")
    witness = _finite(witness, (n, 36), "FK witnesses")
    if np.any((hand < 0) | (hand > 1)):
        raise ValueError("Hand closures must lie in [0,1]")
    for quat in (cmd[..., 3:], witness[:, 3:7]):
        if not np.allclose(np.linalg.norm(quat, axis=-1), 1.0, atol=1e-6, rtol=0):
            raise ValueError("Expected unit wxyz quaternions")
    return initial, cmd, hand, witness


def certify(
    scene,
    controller,
    initial_state,
    cmd,
    hand,
    witness,
    evaluate,
    *,
    expected_qpos=None,
):
    """Re-run the physical task from reset, then from the two Oracle clocks.

    evaluate(scene, controller, steps) must execute each (window, hand) as it
    is yielded, and return an 'accepted' flag with T2 task metrics. The decoder
    reads the live pelvis at each query. expected_qpos contains POST-step rows.
    """
    initial, cmd, hand, witness = _inputs(scene, initial_state, cmd, hand, witness)
    if controller.future != 10:
        raise ValueError("T2 expects the current reference plus ten future ticks")
    n = len(cmd)
    shape = (n, scene.model.nq)
    fk = _fk_certificate_1d(scene, cmd, witness)

    def run(steps, record=None):
        scene.restore(initial)
        controller.reset()
        count = 0

        def tracked():
            nonlocal count
            for window, target in steps:
                yield window, target
                if record is not None:
                    record[count] = scene.data.qpos
                count += 1

        result = evaluate(scene, controller, tracked())
        if count != n and result["accepted"]:
            raise ValueError(f"Incomplete replay ({count}/{n}) cannot pass")
        return result

    previous = scene.snapshot(), controller.snapshot()
    try:
        windows = sliding_windows(cmd)
        actual = np.full(shape, np.nan)
        replay = run(zip(windows, hand, strict=True), actual)
        if expected_qpos is None:
            expected = np.full(shape, np.nan)
            repeated = run(zip(windows, hand, strict=True), expected)
            replay["repeat_accepted"] = bool(repeated["accepted"])
        else:
            expected = _finite(expected_qpos, shape, "post-step qpos")
        difference = np.max(np.abs(expected - actual))
        deterministic = bool(difference == 0 and replay.get("repeat_accepted", True))
        variants = {}
        for execute in EXECUTE:
            metrics = {}
            steps = vla_command_steps(
                cmd,
                hand,
                lambda: scene.keypoints()[0],
                execute=execute,
                future=controller.future,
                blend=4,
                audit=metrics,
            )
            task = run(steps)
            bridge = all(
                metrics.get(key, np.inf) <= 1e-6
                for key in (
                    "max_relative_position_error_m",
                    "max_orientation_error_rad",
                    "max_hand_error",
                )
            )
            variants[f"50_{execute}"] = {
                "passed": bool(task["accepted"] and bridge),
                "task_passed": bool(task["accepted"]),
                "representation_passed": bridge,
                "task": task,
                **metrics,
            }
    finally:
        scene.restore(previous[0])
        controller.restore(previous[1])
    vla = {
        "contract": ACTION_CONTRACT,
        "evaluated": True,
        "passed": all(v["passed"] for v in variants.values()),
        "variants": variants,
    }
    return {
        "accepted": bool(
            replay["accepted"] and deterministic and fk["passed"] and vla["passed"]
        ),
        "deterministic": deterministic,
        "max_qpos_error": float(difference) if np.isfinite(difference) else None,
        "reference_certificate": fk,
        "replay": replay,
        "vla_replay": vla,
    }


def require_accepted(report):
    vla = report.get("vla_replay", {})
    variants = vla.get("variants", {})
    if not (
        report.get("accepted")
        and report.get("deterministic")
        and report.get("replay", {}).get("accepted")
        and report.get("reference_certificate", {}).get("passed")
        and vla.get("passed")
        and vla.get("evaluated")
        and vla.get("contract") == ACTION_CONTRACT
        and all(variants.get(f"50_{k}", {}).get("passed") for k in EXECUTE)
    ):
        raise ValueError(
            "T2 requires deterministic physics, FK and both Oracle replays"
        )
    # Older archives predate the delivery gate and always used strict speed.
    gate = report.get("delivery_gate", report["replay"].get("delivery_gate", "strict"))
    runs = [
        report["replay"],
        *(variants[f"50_{k}"].get("task", {}) for k in EXECUTE),
    ]
    if "trial" in report:
        runs.append(report["trial"])
    if gate not in DELIVERY_GATES or any(
        row.get("delivery_gate", "strict") != gate for row in runs
    ):
        raise ValueError("Inconsistent T2 delivery gates across replays")


def _stages(values, n):
    stages = np.asarray(values)
    if (
        stages.shape != (n,)
        or not np.issubdtype(stages.dtype, np.integer)
        or np.any(stages < 0)
        or np.any(stages >= len(STAGE_NAMES))
    ):
        raise ValueError("Expected one T2 stage index per command")
    return stages.astype(np.int32)


def _pelvis(scene, initial, qpos):
    previous = scene.snapshot()
    try:
        scene.restore(initial)
        first = scene.keypoints()[0]
    finally:
        scene.restore(previous)
    root = scene.root_qadr
    return np.vstack((first, qpos[:-1, root : root + 7]))


def save_reference(
    path, scene, initial_state, cmd, hand, witness, qpos, stage_id, cert
):
    """Write the common ReplayChunkSource keys plus the reproducible T2 state."""
    require_accepted(cert)
    initial, cmd, hand, witness = _inputs(scene, initial_state, cmd, hand, witness)
    qpos = _finite(qpos, (len(cmd), scene.model.nq), "post-step qpos")
    stages = _stages(stage_id, len(cmd))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        archive = Path(staging) / "reference_1d.npz"
        np.savez_compressed(
            archive,
            control_hz=50,
            vla_action_contract=ACTION_CONTRACT,
            vla_chunk_replay_passed=True,
            cmd_ref_kp_pose_w=cmd,
            cmd_hand=hand,
            fk_witness=witness,
            obs_meas_pelvis_pose_w=_pelvis(scene, initial, qpos),
            initial_state=initial,
            qpos=qpos,
            stage_id=stages,
        )
        archive.replace(path)
    return path


def load_reference(path, scene):
    """Check the stored pre-step observations against the post-step state clock."""
    source = ReplayChunkSource(path)
    with np.load(path, allow_pickle=False) as z:
        initial, cmd, hand, witness = _inputs(
            scene, z["initial_state"], source.command, source.hand, z["fk_witness"]
        )
        qpos = _finite(z["qpos"], (len(cmd), scene.model.nq), "post-step qpos")
        stages = _stages(z["stage_id"], len(cmd))
    if not np.array_equal(source.measured, _pelvis(scene, initial, qpos)):
        raise ValueError("T2 archived pelvis observations are out of sync")
    return initial, cmd, hand, witness, qpos, stages


def verify_reference(path, scene, controller, evaluate):
    initial, cmd, hand, witness, qpos, _ = load_reference(path, scene)
    return certify(
        scene, controller, initial, cmd, hand, witness, evaluate, expected_qpos=qpos
    )
