"""Evaluate the full approach, pickup and hold with the VLA in control from tick 0."""

from collections import Counter
from time import monotonic

import mujoco as mj
import numpy as np

from ..controller import Sparse5Controller
from ..l9.strict_eval.rollout import project_queue
from ..l9.strict_eval.stream import EXECUTE, LOOKAHEAD, predict
from ..l9.vla_eval import extract_live_proprio46
from ..l9.vla_export import EGO_HEIGHT, EGO_WIDTH
from ..t2.checkpoint_eval import AuditPolicy, History
from .entries import EDGE, require
from .scene import SingleScene


class HoldMonitor:
    """Task outcomes from physics only. Never expose these signals to the policy."""

    def __init__(self, scene):
        m = scene.model
        self.table = m.body("table").id
        self.base = m.body("pelvis").id
        self.robot = m.body_rootid == self.base
        self.target = scene.object_id
        self.groups = np.full(m.ngeom, 4, int)
        for i, body in enumerate(m.geom_bodyid):
            name = m.body(body).name
            if name.startswith("right_hand_"):
                self.groups[i] = {"thumb": 0, "index": 1, "middle": 2}.get(
                    name.split("_")[2], 3
                )
        self.groups[m.geom("right_dex3_palm_collision").id] = 3
        self.shapes = {}
        for g in np.flatnonzero((m.geom_bodyid == self.target) & (m.geom_contype != 0)):
            if m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER:
                self.shapes[g] = None
            else:
                i = m.geom_dataid[g]
                require(
                    i >= 0 and m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH,
                    "Expected a target mesh or cylinder",
                )
                a = m.mesh_vertadr[i]
                self.shapes[g] = m.mesh_vert[a : a + m.mesh_vertnum[i]]
        require(self.shapes, "Target has no collision shape")
        self.loads = np.zeros((4, 6))
        self.wrench = np.zeros(6)
        self.world, self.local = [], []
        self.steps = self.longest = 0
        self.lift = self.success = self.fall = False
        self.table_N = 0.0
        self.drift = self.slip = None

    def bottom(self, scene):
        d, m = scene.data, scene.model
        low = np.inf
        for g, vertices in self.shapes.items():
            axis = d.geom_xmat[g].reshape(3, 3)[2]
            if vertices is None:
                dz = (
                    -np.linalg.norm(axis[:2]) * m.geom_size[g, 0]
                    - abs(axis[2]) * m.geom_size[g, 1]
                )
            else:
                dz = (vertices @ axis).min()
            low = min(low, d.geom_xpos[g, 2] + dz)
        return low - scene.table_top_z

    def observe(self, scene, substep):
        d, m = scene.data, scene.model
        row = self.loads[substep]
        row.fill(0)
        for j, c in enumerate(d.contact):
            a, b = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self.target in (a, b):
                index = self.groups[c.geom1 if b == self.target else c.geom2]
            elif self.table in (a, b) and (self.robot[a] or self.robot[b]):
                index = 5
            else:
                continue
            mj.mj_contactForce(m, d, j, self.wrench)
            row[index] += max(0.0, self.wrench[0])

    def tick(self, scene):
        d = scene.data
        require(
            np.isfinite(d.qpos).all() and np.isfinite(self.loads).all(),
            "Non-finite simulation",
        )
        self.steps += 1
        self.fall = bool(d.xmat[self.base, 8] <= 0.70 or d.xpos[self.base, 2] < 0.45)
        self.table_N = max(self.table_N, float(self.loads[:, 5].max()))
        if self.fall or self.table_N >= 0.05:
            return True
        thumb, index, middle = (self.loads[:, :3] > 0.1).T
        if (
            (thumb & (index | middle)).any()
            and self.loads[:, 4].max() < 0.05
            and self.bottom(scene) >= 0.05
        ):
            self.lift = True
            w = scene.body_ids[3]
            pos = d.xpos[self.target].copy()
            self.world.append(pos)
            if scene.asset == "milk":
                pos = pos + d.xmat[self.target].reshape(3, 3)[:, 2] * 0.092
            self.local.append((pos - d.xpos[w]) @ d.xmat[w].reshape(3, 3))
            self.longest = max(self.longest, len(self.world))
            if len(self.world) >= 100:
                self.drift = float(
                    np.linalg.norm(self.world[-50:] - self.world[-1], axis=1).max()
                )
                self.slip = float(
                    np.percentile(
                        np.linalg.norm(self.local[-100:] - self.local[-100], axis=1), 90
                    )
                )
                self.success = self.drift < 0.01 and self.slip <= 0.015
        else:
            self.world.clear()
            self.local.clear()
        return self.success

    def report(self):
        reason = (
            "success"
            if self.success
            else "fall"
            if self.fall
            else "robot_table"
            if self.table_N >= 0.05
            else "no_lift"
            if not self.lift
            else "short_hold"
            if self.longest < 100
            else "unstable_hold"
        )
        return {
            "success": self.success,
            "reason": reason,
            "fall": self.fall,
            "lift": self.lift,
            "max_hold": self.longest,
            "steps": self.steps,
            "table_N": self.table_N,
            "drift_m": self.drift,
            "slip_p90_m": self.slip,
        }


class Ego:
    """Adapter for the shared strict25 predictor, refreshed at every query."""

    def __init__(self, renderer):
        self.renderer = renderer

    def update_scene(self, data, *, camera):
        require(camera == "ego", "Expected fixed ego camera")
        self.qpos = data.qpos.copy()

    def render(self):
        return self.renderer.render(self.qpos)


class Policy(AuditPolicy):
    def __init__(self, client, stats):
        super().__init__(client, stats["action"])
        self.lo, self.scale = (np.array(stats["proprio"][k]) for k in ("q01", "scale"))

    def predict(self, rgb, proprio, instruction, **kwargs):
        z = np.abs((proprio - self.lo) / self.scale - 1)
        require(np.isfinite(z).all(), "Invalid proprio")
        result = super().predict(rgb, proprio, instruction, **kwargs)
        self.queries[-1].update(
            max_abs_proprio=float(z.max()), max_abs_left_fingers=float(z[22:29].max())
        )
        return result


def gap(scene):
    """Signed pelvis distance to the front edge along the table normal."""
    return float(EDGE - scene.data.xpos[scene.body_ids[0], 0])


def prepare(onnx, case, renderer):
    scene = SingleScene(case["asset"], case["height"], case["object_xy"], case["yaw"])
    scene.reset(np.asarray(case["spawn"]), np.asarray(case["ready_joints"]), [0, 0])
    ctrl = Sparse5Controller(onnx, scene)
    ctrl.reset()
    require(
        ctrl.future == LOOKAHEAD
        and np.isclose(scene.model.opt.timestep, 0.005)
        and scene.data.time == 0
        and np.isclose(gap(scene), case["gap"], atol=1e-8, rtol=0),
        f"Unexpected reset or control clock for {case['case']}",
    )
    renderer.reset(scene, seed=0)
    return scene, ctrl, History()


def preflight(root, onnx, cases, renderer):
    """Render the first observation before any physics step or policy call."""
    starts = []
    for case in cases:
        scene, _, _ = prepare(onnx, case, renderer)
        rgb = renderer.render(scene.data.qpos)
        proprio = extract_live_proprio46(scene)
        require(
            rgb.shape == (EGO_HEIGHT, EGO_WIDTH, 3)
            and rgb.dtype == np.uint8
            and np.ptp(rgb) > 10,
            "Invalid Three.js RGB",
        )
        require(
            proprio.shape == (46,) and np.isfinite(proprio).all(), "Invalid live state"
        )
        starts.append(
            {"case": case["case"], "group": case["group"], "initial_gap_m": gap(scene)}
        )
    return {
        "entries": len(starts),
        "policy_start_tick": 0,
        "resets": starts,
        "renderer": renderer.info,
    }


def rollout(root, onnx, case, renderer, client, stats, max_steps):
    start = monotonic()
    scene, ctrl, history = prepare(onnx, case, renderer)
    initial_gap = minimum_gap = gap(scene)
    first_lift = None
    monitor = HoldMonitor(scene)
    policy = Policy(client, stats)
    ego = Ego(renderer)
    for tick in range(0, max_steps, EXECUTE):
        count = min(EXECUTE, max_steps - tick)
        seed = case["seed_base"] + tick // EXECUTE
        new = predict(
            scene, ego, policy, seed, history.tail, instruction=case["instruction"]
        )
        policy.queries[-1].update(start_frame=tick, pelvis_gap_m=gap(scene))
        queue, q = project_queue(scene, history, new, count)
        steps = (
            (queue.pose[i : i + LOOKAHEAD + 1], queue.hands[i]) for i in range(count)
        )
        for window, hands in policy.track_executed(steps):
            scene.step(ctrl.act(window), hands, substep_observer=monitor.observe)
            minimum_gap = min(minimum_gap, gap(scene))
            done = monitor.tick(scene)
            if first_lift is None and monitor.lift:
                first_lift = monitor.steps - 1
            if done:
                break
        else:
            history.tail = queue.tail(count)
            history.locked_q = q[count : count + LOOKAHEAD]
            continue
        break
    return {
        **{
            k: case[k]
            for k in ("case", "asset", "group", "training_start", "seed_base")
        },
        "split": "eval",
        "policy_start_tick": 0,
        "initial_gap_m": initial_gap,
        "min_gap_m": minimum_gap,
        "final_gap_m": gap(scene),
        "max_forward_m": initial_gap - minimum_gap,
        "first_lift_tick": first_lift,
        "queries": policy.queries,
        "renderer": renderer.info,
        "seconds": monotonic() - start,
        **monitor.report(),
    }


def summarize(rows):
    groups = {}
    for r in rows:
        for k in ("val", r["asset"], r["group"], r["asset"] + "_" + r["group"]):
            groups.setdefault(k, []).append(r)

    def summary(group):
        n = len(group)
        ok = sum(x["success"] for x in group)
        return {
            "count": n,
            "success": ok,
            "success_rate": ok / n,
            "falls": sum(x["fall"] for x in group),
            "lift": sum(x["lift"] for x in group),
            "reasons": dict(Counter(x["reason"] for x in group)),
        }

    return {k: summary(v) for k, v in groups.items()}
