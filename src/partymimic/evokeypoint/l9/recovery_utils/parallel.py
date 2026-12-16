"""Independent MuJoCo simulations sharing one synchronous Sparse5 VLA worker."""

from __future__ import annotations

import multiprocessing as mp
import time
import traceback
from collections import Counter
from multiprocessing.connection import wait


class _Client:
    """Never advance this environment while its own VLA request is outstanding."""

    def __init__(self, pipe):
        self.pipe = pipe

    def predict(self, rgb, proprio, instruction, *, seed, ode_steps):
        self.pipe.send(("query", (rgb, proprio, instruction, seed, ode_steps)))
        return self.pipe.recv()


def _simulate(pipe, runner, args):
    client = _Client(pipe)
    try:
        while (job := pipe.recv()) is not None:
            pipe.send(("done", runner(args, client, *job)))
    except Exception:  # noqa: BLE001 - relay worker exceptions to the parent
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def predict_group(policy, requests):
    """Every query retains its own observation, seed and simulator state."""
    rgb, states, prompts, seeds, steps = zip(*requests, strict=True)
    if len(set(prompts)) != 1 or len(set(steps)) != 1:
        raise ValueError("Expected a single L-9 instruction and ODE schedule")
    if len(requests) == 1:
        return [
            policy.predict(
                rgb[0], states[0], prompts[0], seed=seeds[0], ode_steps=steps[0]
            )
        ]
    labels, milliseconds, memory = policy.predict_batch(
        rgb, states, prompts[0], seeds=seeds, ode_steps=steps[0]
    )
    return [(y, milliseconds, memory) for y in labels]


def shared_rollouts(policy, runner, args, jobs):
    """Stop at the requested number of accepted episodes without racing the last slot."""
    context = mp.get_context("spawn")
    workers = {}
    pending = iter(jobs)
    active = {}
    accepted = 0
    hist = Counter()

    def assign(pipe):
        if args.target_passed is None or accepted + len(active) < args.target_passed:
            job = next(pending, None)
            if job is not None:
                active[pipe] = job[0]["case"]
                pipe.send(job)
                return
        pipe.send(None)

    try:
        for _ in range(min(args.workers, len(jobs), args.target_passed or len(jobs))):
            parent, child = context.Pipe()
            process = context.Process(target=_simulate, args=(child, runner, args))
            process.start()
            child.close()
            workers[parent] = process
            assign(parent)
        while active:
            requests = {}
            deadline = None
            while active.keys() - requests.keys():
                timeout = (
                    None if deadline is None else max(0, deadline - time.monotonic())
                )
                ready = wait(active.keys() - requests.keys(), timeout)
                if not ready:
                    break
                for pipe in ready:
                    message, payload = pipe.recv()
                    if message == "error":
                        raise RuntimeError(f"{active[pipe]} failed\n{payload}")
                    if message == "done":
                        if payload["case"] != active.pop(pipe):
                            raise RuntimeError("Mismatched simulator identity")
                        accepted += int(payload["p0_passed"])
                        assign(pipe)
                        yield payload
                    elif message == "query":
                        requests[pipe] = payload
                        if deadline is None:
                            deadline = time.monotonic() + 0.020
                    else:
                        raise RuntimeError(f"Unknown simulator message {message}")
                    if requests and not args.batch_inference:
                        break
                if requests and not args.batch_inference:
                    break
            if requests:
                hist[len(requests)] += 1
                replies = predict_group(policy, list(requests.values()))
                for pipe, reply in zip(requests, replies, strict=True):
                    pipe.send(reply)
    finally:
        for pipe, process in workers.items():
            if pipe in active and process.is_alive():
                process.terminate()
            pipe.close()
            process.join()
        print("Inference batches", dict(hist), flush=True)
