"""Shared protocol selection and diagnostics for the L-9 and T2 evaluators."""

import hashlib
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .rtc_stream import RtcConfig

RTC_PROTOCOLS = ("rtc_sync", "rtc_async")


class ActionAudit:
    """Monitor physical command scale without modifying predictions or control."""

    def __init__(self, client, action_stats=None):
        self.client = client
        self.queries = []
        self.stats = None
        if action_stats is not None:
            lo, scale = (
                np.asarray(action_stats[k], dtype=float) for k in ("q01", "scale")
            )
            if (
                any(v.shape != (53,) or not np.isfinite(v).all() for v in (lo, scale))
                or (scale <= 0).any()
            ):
                raise ValueError("Invalid Sparse5 normalization")
            self.stats = lo, scale

    def record_scale(self, action, prefix):
        if self.stats is None:
            return
        lo, scale = self.stats
        query = self.queries[-1]
        forecast = (action[:, 49:51] - lo[49:51]) / scale[49:51] - 1
        query["forecast_max_abs_z49_z50"] = np.max(abs(forecast), axis=0).tolist()
        if prefix is not None and len(prefix):
            query["prefix_max_abs_z"] = float(np.max(abs((prefix - lo) / scale - 1)))

    def track_executed(self, steps, audit_log=None):
        """Charge commands to the installed plan, even while a new one is in flight."""
        for frame, (window, hands) in enumerate(steps):
            if self.stats is not None:
                lo, scale = self.stats
                w, x, y, z = window[0, 5, 3:]
                # R[2,0:2] is unchanged by the yaw-only chunk anchor.
                ankle = 2 * np.array([x * z - w * y, y * z + w * x])
                values = abs((ankle - lo[49:51]) / scale[49:51] - 1)
                query = self.queries[-1 if audit_log is None else len(audit_log) - 1]
                query.setdefault("start_frame", frame)
                key = "executed_max_abs_z49_z50"
                query[key] = np.maximum(query.get(key, 0), values).tolist()
                if audit_log is not None:
                    audit_log[-1].update(
                        {
                            k: query[k]
                            for k in (
                                "prefix_max_abs_z",
                                "forecast_max_abs_z49_z50",
                                key,
                            )
                            if k in query
                        }
                    )
            yield window, hands


def add_rtc_options(parser, task):
    """No RTC flags are needed by existing strict25 and legacy15 launchers."""
    options = parser.add_argument_group("Training-time RTC")
    for name, help_text in (
        ("replan-period", "Control ticks between queries (default 25)"),
        (
            "sim-delay",
            "Ticks before installation, or measured delay budget (async default 7)",
        ),
        ("lock-buffer", "Minimum overlap to preserve, 10 for strict sliding windows"),
        ("condition-prefix", "Number of protected actions shown to the model (default all)"),
        ("seam-blend", "Optional transition after the protected prefix (default 0)"),
        ("ode-steps", "Denoising steps (default 10)"),
    ):
        var = f"{task}_RTC_{name.replace('-', '_').upper()}"
        options.add_argument(
            "--" + name, type=int, default=os.getenv(var), help=help_text
        )
    options.add_argument(
        "--blend-endpoints", action="store_true", default=None,
        help="Include both quintic endpoints like strict25 (default interior samples)",
    )
    options.add_argument(
        "--delay-mode",
        choices=("fixed", "measured"),
        default=os.getenv(f"{task}_RTC_DELAY_MODE"),
        help="Simulate fixed latency or count 20 ms ticks from measured planning time",
    )


def resolve_rtc(args):
    """Bind a relative prefix to the control clock, independently of training M."""
    if args.protocol not in RTC_PROTOCOLS:
        if any(
            getattr(args, k, None) is not None
            for k in (
                "replan_period",
                "sim_delay",
                "lock_buffer",
                "seam_blend",
                "condition_prefix",
                "blend_endpoints",
                "ode_steps",
                "delay_mode",
            )
        ):
            raise ValueError("RTC options require --protocol rtc_sync or rtc_async")
        return None
    asynchronous = args.protocol == "rtc_async"
    delay = args.sim_delay if args.sim_delay is not None else (7 if asynchronous else 0)
    mode = args.delay_mode or "fixed"
    if mode not in ("fixed", "measured"):
        raise ValueError("Expected fixed or measured delay")
    if (asynchronous and delay <= 0) or (
        not asynchronous and (delay or mode != "fixed")
    ):
        raise ValueError(
            "rtc_sync requires zero fixed delay; rtc_async needs a positive budget"
        )
    cfg = RtcConfig(
        replan_period=25 if args.replan_period is None else args.replan_period,
        sim_delay=delay,
        lock_buffer=10 if args.lock_buffer is None else args.lock_buffer,
        seam_blend=0 if args.seam_blend is None else args.seam_blend,
        ode_steps=10 if args.ode_steps is None else args.ode_steps,
        delay_mode=mode,
        condition_prefix=getattr(args, "condition_prefix", None),
        blend_endpoints=bool(getattr(args, "blend_endpoints", False)),
    )
    cfg.validate()
    return cfg


def rtc_manifest(cfg, state, openlambda_root=None):
    if cfg is None:
        return {}
    maximum = state["rtc_max_delay"]
    if type(maximum) is not int or not 0 < maximum < 50:
        raise ValueError("RTC evaluation requires a checkpoint trained with RTC")
    cfg.validate(training_max_delay=maximum)
    code = {}
    if openlambda_root is not None:
        here = Path(__file__).parent
        ol = Path(openlambda_root)
        for path in (
            here / "rtc_eval.py",
            here / "rtc_stream.py",
            here / "projection.py",
            here.parent / "vla_eval.py",
            here.parents[1] / "vla_chunk.py",
            ol / "scripts/sparse5_eval_worker.py",
            ol / "src/openlambda/inference/sparse5_graph.py",
        ):
            code[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "rtc": {
            "code_sha256": code,
            **asdict(cfg),
            "prefix_len": cfg.prefix_len,
            "protected_len": cfg.protected_len,
            "training_max_delay": maximum,
            "requested_backend": os.getenv("L9_ACTION_BACKEND", "eager"),
        }
    }


def check_worker(info, pinned):
    if (
        "rtc" in pinned
        and info.get("rtc_training_max_delay") != pinned["rtc"]["training_max_delay"]
    ):
        raise ValueError("Worker and checkpoint disagree on RTC training support")


def summarize_rtc(results):
    """Keep cold starts out of steady-state queue and latency statistics."""
    installs = [
        event
        for row in results
        for event in row["rtc_audit"]
        if event["query_tick"] > 0
    ]
    backends = Counter(
        query["action_backend"] for row in results for query in row["queries"]
    )
    summary = {"installations": len(installs), "backend_queries": dict(backends)}
    summary["strict_1d_violations"] = sum(r["strict_1d_violations"] for r in installs)
    summary["overrun_count"] = sum(
        r["delay_ticks"] > r["delay_budget"] for r in installs
    )
    summary["wall_budget_misses"] = sum(r["wall_budget_miss"] for r in installs)
    for name in (
        "prefix_max_abs_z",
        "forecast_max_abs_z49_z50",
        "executed_max_abs_z49_z50",
    ):
        values = [q[name] for row in results for q in row["queries"] if name in q]
        if values:
            summary[name] = np.max(values, axis=0).tolist()
    if installs:
        for name in (
            "end_to_end_ms",
            "prefix_recon_err_m",
            "seam_jump_at_P_m",
            "splice_step_m",
            "splice_second_difference_m",
            "overlap_max_delta_m",
        ):
            values = [r[name] for r in installs if r[name] is not None]
            if values:
                summary[name] = dict(
                    zip(
                        ("p50", "p95", "p99", "max"),
                        np.percentile(values, (50, 95, 99, 100)).tolist(),
                    )
                )
        summary["min_effective_l_buf"] = min(r["effective_l_buf"] for r in installs)
        summary["revised_windows"] = sum(
            r["changed_overlap_frames"] > 0 for r in installs
        )
        summary["max_revised_overlap"] = max(
            r["changed_overlap_frames"] for r in installs
        )
    return summary
