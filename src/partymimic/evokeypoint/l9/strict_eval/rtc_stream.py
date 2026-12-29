"""Simulate RTC inference latency on the 50 Hz L-9 / T2 reference queue.

Inference runs on the query observation. Its result becomes visible to the
controller only at the scheduled installation tick. No physics thread is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from time import perf_counter

import numpy as np

from ...skill import _interpolate, _quintic
from ...vla_chunk import ACTION_DIM, CHUNK_FRAMES, decode_queued_chunk, encode_chunk
from ..vla_eval import CONTROL_HZ, extract_live_proprio46
from .projection import project_reference
from .stream import EXECUTE, LOOKAHEAD


@dataclass(frozen=True)
class RtcConfig:
    replan_period: int = EXECUTE
    sim_delay: int = 0  # fixed delay or maximum installation delay, in control ticks
    lock_buffer: int = LOOKAHEAD
    seam_blend: int = 0
    ode_steps: int = 10
    ankle_z_min: float = 0.032
    delay_mode: str = "fixed"

    # None preserves standard RTC. Shorter conditioning never unlocks the queue.
    condition_prefix: int | None = None
    blend_endpoints: bool = False

    @property
    def protected_len(self) -> int:
        return self.sim_delay + self.lock_buffer

    @property
    def prefix_len(self) -> int:
        return self.protected_len if self.condition_prefix is None else self.condition_prefix

    def validate(self, training_max_delay: int | None = None) -> None:
        s, d, b = self.replan_period, self.sim_delay, self.seam_blend
        if not all(type(x) is int for x in (s, d, b, self.lock_buffer, self.ode_steps)):
            raise ValueError("RTC tick counts and ode_steps must be integers")
        if self.delay_mode not in ("fixed", "measured") or not 0 <= d < s:
            raise ValueError(
                "Expected fixed or measured delay with 0 <= sim_delay < replan_period"
            )
        if not 0 <= self.lock_buffer <= LOOKAHEAD or b not in (0, 2, 4):
            raise ValueError("Invalid RTC lock_buffer or seam_blend")
        if type(self.prefix_len) is not int or not 0 <= self.prefix_len <= self.protected_len:
            raise ValueError("Conditioning prefix must fit within the protected queue")
        if type(self.blend_endpoints) is not bool:
            raise ValueError("blend_endpoints must be a boolean")
        if self.ode_steps < 1 or not isfinite(self.ankle_z_min) or self.ankle_z_min < 0:
            raise ValueError("Invalid RTC ode_steps or ankle_z_min")
        if s + d + LOOKAHEAD > CHUNK_FRAMES:
            raise ValueError("RTC old queue expires before the last Sparse5 preview")
        if s + self.protected_len + b > CHUNK_FRAMES:
            raise ValueError("RTC prefix and blend exceed the old queue")
        if training_max_delay is not None and self.prefix_len > training_max_delay:
            raise ValueError(
                f"RTC prefix {self.prefix_len} exceeds training maximum {training_max_delay}. "
                "Reduce --condition-prefix, --lock-buffer or --sim-delay, or use a longer-prefix checkpoint."
            )


@dataclass(frozen=True)
class _Chunk:
    # Row zero always refers to query_tick, even if installation is delayed.
    query_tick: int
    arrive_tick: int
    pose: np.ndarray
    hands: np.ndarray
    witness: np.ndarray
    audit: dict


def _position_error(a, b):
    # The torso XYZ placeholder is not part of the 53D labels.
    delta = (a - b)[..., [0, 2, 3, 4, 5], :3]
    return float(np.linalg.norm(delta, axis=-1).max(initial=0))


def _prepare(scene, renderer, policy, instruction, seed, tick, old, cfg):
    start = perf_counter()
    renderer.update_scene(scene.data, camera="ego")
    rgb = renderer.render()
    proprio = extract_live_proprio46(scene)
    d = scene.data
    pelvis = np.r_[
        d.qpos[scene.root_qadr : scene.root_qadr + 3], d.xquat[scene.body_ids[0]]
    ]

    p = 0 if old is None else cfg.prefix_len
    lock = 0 if old is None else cfg.protected_len
    offset = 0 if old is None else tick - old.query_tick
    anchor = None if old is None else old.pose[offset]
    rows = slice(offset, offset + p)
    prefix = None
    if p:
        prefix = encode_chunk(old.pose[rows], old.hands[rows], pelvis).astype(
            np.float32
        )
        prefix.flags.writeable = False
    labels, infer_ms, _ = policy.predict(
        rgb,
        proprio,
        instruction,
        seed=seed,
        ode_steps=cfg.ode_steps,
        action_prefix_phys=prefix,
    )
    labels = np.asarray(labels)
    if labels.shape != (CHUNK_FRAMES, ACTION_DIM) or not np.isfinite(labels).all():
        raise ValueError("Expected a finite 50x53 RTC prediction")
    if not isfinite(infer_ms) or infer_ms < 0:
        raise ValueError("Invalid RTC inference time")
    echo_error = float(np.abs(labels[:p] - prefix).max()) if p else 0.0
    if echo_error > 1e-5:
        raise ValueError(f"RTC worker changed the conditioned prefix by {echo_error}")

    # Use the query-time measured yaw and previous commanded XY, even at P=0.
    pose, hands = decode_queued_chunk(labels, pelvis, previous_pose=anchor)
    prefix_error = _position_error(pose[:p], old.pose[rows]) if p else 0.0
    seam_error = None
    seed_q = d.qpos.copy()
    if old is not None:
        splice = offset + lock
        if splice < CHUNK_FRAMES:
            seam_error = _position_error(pose[lock], old.pose[splice])
        if cfg.seam_blend:
            # Default to interior samples. Legacy strict25 includes both endpoints.
            n = cfg.seam_blend
            u = np.linspace(0., 1., n) if cfg.blend_endpoints else np.arange(1, n + 1) / (n + 1)
            w = _quintic(u)[:, None]
            before = slice(splice, splice + n)
            after = slice(lock, lock + n)
            pose[after] = _interpolate(old.pose[before], pose[after], w[..., None])
            hands[after] = old.hands[before] * (1 - w) + hands[after] * w
        last = old.witness[splice - 1]
        seed_q[scene.root_qadr : scene.root_qadr + 7] = last[:7]
        seed_q[scene.q_indices] = last[7:]

    if cfg.ankle_z_min:
        pose[lock:, 4:6, 2] = np.maximum(pose[lock:, 4:6, 2], cfg.ankle_z_min)
    projected, witness, cert = project_reference(scene, pose[lock:], start_qpos=seed_q)
    if not cert["ok"]:
        raise ValueError(f"Invalid RTC FK certificate: {cert}")
    pose[lock:] = projected
    if lock:
        rows = slice(offset, offset + lock)
        # Use original bytes here, not the diagnostic encode/decode round trip.
        pose[:lock], hands[:lock] = old.pose[rows], old.hands[rows]
        witness = np.concatenate((old.witness[rows], witness))
    pose.flags.writeable = hands.flags.writeable = witness.flags.writeable = False
    # The disagreement at a common timestamp is not the step actually issued.
    # Measure the latter after blending and FK, even for a zero-length prefix.
    seam_step = seam_accel = None
    if old is not None:
        seam_step = _position_error(pose[lock], old.pose[splice - 1])
        if splice >= 2:
            seam_accel = _position_error(
                pose[lock] - old.pose[splice - 1],
                old.pose[splice - 1] - old.pose[splice - 2],
            )

    elapsed = (perf_counter() - start) * 1000
    delay = cfg.sim_delay
    if old is None:
        delay = 0  # No prior queue at reset. Start the simulation when ready.
    elif cfg.delay_mode == "measured":
        delay = ceil(elapsed * CONTROL_HZ / 1000)
        if delay > cfg.sim_delay:
            raise RuntimeError(
                f"RTC delay overrun at query {tick}: {elapsed:.3f} ms needs {delay} ticks, "
                f"budget {cfg.sim_delay}. Refusing to overwrite the protected queue."
            )
    audit = {
        "query_tick": tick,
        "arrive_tick": tick + delay,
        "splice_tick": tick + lock,
        "prefix_len": p,
        "protected_len": lock,
        "effective_l_buf": lock - delay,
        "delay_ticks": delay,
        "delay_budget": cfg.sim_delay,
        "wall_budget_miss": bool(
            old is not None
            and cfg.sim_delay
            and elapsed > cfg.sim_delay * 1000 / CONTROL_HZ
        ),
        "infer_ms": float(infer_ms),
        "end_to_end_ms": elapsed,
        "prefix_max_abs_error": echo_error,
        "prefix_recon_err_m": prefix_error,
        "seam_jump_at_P_m": seam_error,
        "splice_step_m": seam_step,
        "splice_second_difference_m": seam_accel,
    }
    return _Chunk(tick, tick + delay, pose, hands, witness, audit)


def rtc_policy_steps(
    scene,
    renderer,
    policy,
    *,
    instruction,
    seed0,
    max_steps,
    cfg: RtcConfig,
    audit_log=None,
):
    """Yield a world-frame (11,6,7) Sparse5 window and the current two hand commands.

    The caller advances the scene once between yields and may stop at any tick.
    The prefix length is fixed at query time. An early measured completion keeps
    more of the queue intact; it never advances the splice point.
    """
    cfg.validate()
    if max_steps < 1:
        raise ValueError("RTC needs a positive evaluation horizon")
    active = pending = previous = None
    for tick in range(max_steps):
        if tick % cfg.replan_period == 0:
            pending = _prepare(
                scene,
                renderer,
                policy,
                instruction,
                seed0 + tick // cfg.replan_period,
                tick,
                active,
                cfg,
            )
        installing = pending is not None and tick == pending.arrive_tick
        if installing:
            active, pending = pending, None
        if active is None:
            raise RuntimeError("Missing synchronous RTC cold start")
        i = tick - active.query_tick
        window = active.pose[i : i + LOOKAHEAD + 1]
        if len(window) != LOOKAHEAD + 1:
            raise RuntimeError(f"Missing RTC preview at tick {tick}")
        changed = 0
        if previous is not None:
            same = np.all(window[:-1] == previous[1:], axis=(1, 2))
            changed = int(LOOKAHEAD - same.sum())
            protected = (
                min(LOOKAHEAD, active.audit["effective_l_buf"])
                if installing
                else LOOKAHEAD
            )
            if not same[:protected].all():
                raise RuntimeError(
                    f"RTC rewrote a protected Sparse5 reference at tick {tick}"
                )
        if installing and audit_log is not None:
            audit_log.append(
                {
                    **active.audit,
                    "changed_overlap_frames": changed,
                    "strict_1d_violations": int(changed > 0),
                    "overlap_max_delta_m": (
                        _position_error(window[:-1], previous[1:])
                        if previous is not None
                        else 0.0
                    ),
                }
            )
        previous = window
        yield window, active.hands[i]
