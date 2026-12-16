"""Module 3 quarantine artifacts. Only a fresh start-to-end replay can pass gate 3."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from ...controller import Sparse5Controller
from ...gait_metrics import interfoot_force
from ..collector import _fk_certificate_1d
from ..replay import sliding_windows
from ..vla_eval import build_l9_scene_from_case, extract_live_proprio46
from .ik import project_reference, replay_fk_certificate
from .monitor import Monitor
from .stream import LOOKAHEAD


def write_json(file, data):
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))

    Path(file).write_text(
        json.dumps(data, indent=2, default=convert, allow_nan=False) + "\n"
    )


def replay(scene, controller, poses, hands, *, finish=None):
    """No calls to restore, policy, IK, or teacher. Record observations before acting."""
    window = sliding_windows(poses)
    if hands.shape != (len(poses), 2) or not np.all((hands >= 0) & (hands <= 1)):
        raise ValueError("Hand labels must be finite and synchronized")
    monitor = Monitor(scene)
    wrench = np.empty(6)
    states, actual, proprio, objects, qpos = [], [], [], [], []
    peak = 0.0

    def substep(s, step):
        nonlocal peak
        peak = max(peak, interfoot_force(s, wrench))
        if finish is not None and t >= finish[0]:
            finish[1].observe(s, step)

    controller.reset()
    for t, packet in enumerate(window):
        states.append(scene.snapshot())
        actual.append(scene.keypoints())
        proprio.append(extract_live_proprio46(scene))
        qpos.append(scene.data.qpos.copy())
        objects.append(np.stack([scene.data.body(k).xpos for k in ("basket", "apple")]))
        peak = 0.0
        scene.step(controller.act(packet), hands[t], substep_observer=substep)
        monitor.step(scene, t, hands[t], peak)
    return monitor.summary(), {
        "cmd": poses,
        "hands": hands,
        "measured": np.stack(actual),
        "proprio": np.stack(proprio),
        "objects": np.stack(objects),
        "state": np.stack(states),
        "qpos": np.stack(qpos),
    }


def verify(trace, case, skill, root, onnx):
    scene, _ = build_l9_scene_from_case(skill, case, root)
    cmd = trace.arrays()
    # These last ten references already affected the final real action. Keep
    # them in the file and execute them too rather than truncating lookahead.
    poses = np.concatenate((cmd.pose, trace.tail.pose[:LOOKAHEAD]))
    hands = np.concatenate((cmd.hands, trace.tail.hands[:LOOKAHEAD]))
    certified_stream = trace.locked_q is not None
    if certified_stream:
        witness = np.vstack([*[x.witness for x in trace.rows], trace.locked_q])
    else:
        # Historical native evaluation rewrote future frames at chunk seams.
        # Flatten only for a counterfactual check, never certify a changed prefix.
        poses, witness, _ = project_reference(scene, poses)
    fk = _fk_certificate_1d(scene, poses, witness)
    finish = None
    if trace.spans and trace.spans[-1].get("terminal"):
        from .terminal import Safety

        finish = (trace.spans[-1]["takeover_t"], Safety())
    stats, pack = replay(
        scene, Sparse5Controller(onnx, scene), poses, hands, finish=finish
    )
    safety = {} if finish is None else finish[1].summary()
    pack["witness"] = witness
    live = np.stack([x.actual for x in trace.rows])
    d = np.abs(pack["measured"][1 : len(live) + 1] - live)
    objs = np.array([[x.basket, x.apple] for x in trace.rows])
    obj_error = float(np.max(abs(pack["objects"][1 : len(live) + 1] - objs)))
    observed = replay_fk_certificate(scene, pack["qpos"], pack["measured"])
    passed = bool(
        certified_stream
        and safety.get("ok", True)
        and stats["ok"]
        and stats["hold"] >= 10
        and fk["passed"]
        and observed["ok"]
        and obj_error < 1e-8
        and d.max() < 1e-8
    )
    return {
        "p0_passed": passed,
        **({"terminal_safety": safety} if safety else {}),
        "certified_stream": certified_stream,
        "replay": stats,
        "fk": fk,
        "measured_fk": observed,
        "object_error_m": obj_error,
        "max_pose_error": float(d.max()),
        "length": len(poses),
    }, pack


def render_rgb(scene, states, folder):
    """Separate pass, so diagnostic graphics never alter the policy's EGL context."""
    rgb = np.lib.format.open_memmap(
        folder / "rgb.npy", mode="w+", dtype=np.uint8, shape=(len(states), 360, 640, 3)
    )
    with mj.Renderer(scene.model, 360, 640) as renderer:
        for t, state in enumerate(states):
            scene.restore(state)
            renderer.update_scene(scene.data, camera="ego")
            rgb[t] = renderer.render()
    rgb.flush()


def save_failure(folder, trace, node, stage):
    """Keep the rejected suffix separate, with the physical and controller fork state."""
    folder.mkdir(parents=True, exist_ok=True)
    fault = trace.event()
    # The physical evidence may lag the causal tick (e.g. a missed lift).
    # Retain that evidence, not the long idle suffix after detection.
    end = trace.monitor.detected.get(fault.stage, len(trace.rows) - 1) + 1
    rows = trace.rows[node.t : end]
    future = np.concatenate(
        (
            np.asarray([x.pose for x in trace.rows[end : end + LOOKAHEAD]]).reshape(
                -1, 6, 7
            ),
            trace.tail.pose[:LOOKAHEAD],
        )
    )[:LOOKAHEAD]
    p, o, prev, fresh = node.tracker
    np.savez_compressed(
        folder / "branch.npz",
        cmd=[x.pose for x in rows],
        hands=[x.hands for x in rows],
        post_measured=[x.actual for x in rows],
        apple=[x.apple for x in rows],
        basket=[x.basket for x in rows],
        mj_state=node.state,
        history=p,
        orientations=o,
        previous=prev,
        fresh=fresh,
        queue=node.tail.pose,
        queue_hands=node.tail.hands,
        future=future,
    )
    write_json(
        folder / "metadata.json",
        {
            "takeover_t": node.t,
            "stage_id": stage,
            "event": vars(fault),
            "end_t": end,
            "lookahead_locked": node.locked_q is not None,
            "outcome": trace.monitor.summary(),
        },
    )
