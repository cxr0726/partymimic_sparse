"""Bounded, cost-ordered layout scheduling for Sparse5 collection tasks."""

from argparse import BooleanOptionalAction
from collections import deque
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import nullcontext
from pathlib import Path


def add_gpu_options(parser):
    group = parser.add_argument_group(
        "Sparse5 search (certification stays on CPU ONNX)"
    )
    group.add_argument(
        "--sparse5-pt", type=Path, help="Optional matching PyTorch weights"
    )
    group.add_argument("--gpu-device", default="cuda:0")
    group.add_argument("--gpu-batch-wait-us", type=float, default=100.0)
    group.add_argument("--gpu-eager-geometry", action="store_true")
    group.add_argument(
        "--gpu-cpu-fallback",
        action=BooleanOptionalAction,
        default=True,
        help="Re-collect a rejected GPU proposal on CPU before redrawing (default on)",
    )


def sparse5_service(ctx, workers, onnx, args):
    """Supply one CUDA Graph service per pool, or no CUDA dependency on CPU."""
    if args.sparse5_pt is None:
        return nullcontext()
    import yaml

    from .sparse5_gpu import Sparse5GpuService

    cfg = yaml.safe_load(Path(onnx).with_suffix(".yaml").read_text())
    history = cfg["observation"]["proprio"]["proprio"]["history_steps"]
    widths = (history * 93, history * 8, len(cfg["motion"]["future_steps"]) * 42)
    return Sparse5GpuService(
        ctx,
        workers,
        args.sparse5_pt.resolve(),
        Path(onnx).resolve(),
        args.gpu_device,
        widths,
        args.gpu_batch_wait_us * 1e-6,
        not args.gpu_eager_geometry,
    )


def accepted_layouts(pool, worker, layouts, *, workers, effort, redraw, cpu_fallback):
    """Yield certified layouts as they finish, with at most one job per worker.

    worker(layout, cpu_fallback) returns a boolean after committing its evidence.
    A physical rejection can retry on CPU, then redraw within the same stratum.
    redraw(layout) returns a fresh layout or None if the budget is exhausted.
    Infrastructure errors propagate, never counting as a failed physical trial.
    """
    if workers < 1:
        raise ValueError("Expected at least one worker")
    queue = deque((case, False) for case in sorted(layouts, key=effort, reverse=True))
    pending = {}
    try:
        while queue or pending:
            while queue and len(pending) < workers:
                case, retry = queue.popleft()
                pending[pool.submit(worker, case, retry)] = (case, retry)
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                case, retry = pending.pop(future)
                if future.result():
                    yield case
                elif cpu_fallback and not retry:
                    queue.appendleft((case, True))
                else:
                    replacement = redraw(case)
                    if replacement is not None:
                        queue.appendleft((replacement, False))
    finally:
        for future in pending:
            future.cancel()
