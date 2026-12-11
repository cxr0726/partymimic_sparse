"""One CUDA Graph for a pool of CPU MuJoCo workers.

Each worker owns a fixed input and output slot. Pipe messages transfer slot
ownership, while the policy inputs and actions use shared memory.
"""

from __future__ import annotations

import os
import queue
import signal
import time
import traceback
from multiprocessing.connection import wait

import numpy as np


class Sparse5CudaGraph:
    def __init__(self, deployment, batch_size, device, *, compile_geometry=False):
        import torch

        self.torch = torch
        self.widths = deployment.input_sizes
        self.inputs = torch.zeros((batch_size, sum(self.widths)), device=device)
        self.host_inputs = torch.zeros_like(self.inputs, device="cpu", pin_memory=True)
        self.host_actions = torch.empty((batch_size, deployment.J), pin_memory=True)
        self.host_inputs[:, self.widths[0]:sum(self.widths[:2])].view(batch_size, -1, 8)[..., ::4] = 1
        self.host_inputs[:, sum(self.widths[:2]):].view(batch_size, -1, 7)[..., 3] = 1
        self.inputs.copy_(self.host_inputs)
        inputs = self.inputs.split(self.widths, dim=-1)
        forward = deployment
        if compile_geometry:
            features = torch.compile(deployment.features, fullgraph=True, dynamic=False)

            def forward(*batch):
                return deployment.pi(*features(*batch))

        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            for _ in range(3):
                forward(*inputs)
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph, stream=self.stream):
            self.actions = forward(*inputs)

    def run(self):
        with self.torch.cuda.stream(self.stream):
            self.inputs.copy_(self.host_inputs, non_blocking=True)
            self.graph.replay()
            self.host_actions.copy_(self.actions, non_blocking=True)
        self.stream.synchronize()
        return self.host_actions.numpy()


def _match_onnx(graph, onnx, deployment):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx), opts, providers=["CPUExecutionProvider"])
    names = ("proprio", "root_quat_hist", "ref_kp")
    dims = {source.name: source.shape for source in session.get_inputs()}
    if dims != {name: [size] for name, size in zip(names, graph.widths, strict=True)}:
        raise ValueError("Sparse5 checkpoint and ONNX input dimensions differ")

    probe_path = onnx.with_suffix(".check.npz")
    host = graph.host_inputs.numpy()
    if probe_path.is_file():
        with np.load(probe_path) as sample:
            host[0] = np.concatenate([sample[name] for name in names])
    else:
        rng = np.random.default_rng(12)
        host[0, :deployment.H * deployment.P] = rng.normal(
            0, 0.3, deployment.H * deployment.P,
        )
    host[:] = host[0]
    inputs = dict(zip(names, np.split(host[0], np.cumsum(graph.widths)[:-1]), strict=True))
    reference = session.run(["action"], inputs)[0]
    actions = graph.run()
    np.testing.assert_allclose(actions[0], reference, atol=3e-5, rtol=1e-5)
    # All requests from one worker always keep the same row and graph shape.
    # A cross-row check also makes the numerical contract independent of worker assignment.
    np.testing.assert_array_equal(actions, np.broadcast_to(actions[0], actions.shape))
    return float(np.max(np.abs(actions[0] - reference)))


def _serve(control, endpoints, shared_in, shared_out, checkpoint, onnx, device, widths, dwell_s, compile_geometry):
    try:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
        import torch

        from .. import rotations
        from ..sparse5_deploy import load_sparse5_deployment

        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.use_deterministic_algorithms(True)
        rotations.ELEMENTWISE = compile_geometry
        deployment = load_sparse5_deployment(checkpoint, device)
        if deployment.input_sizes != widths or deployment.J != 29:
            raise ValueError("Sparse5 checkpoint differs from the requested rollout interface")

        size = len(endpoints)
        graph = Sparse5CudaGraph(deployment, size, device, compile_geometry=compile_geometry)
        parity = _match_onnx(graph, onnx, deployment)
        requests = np.frombuffer(shared_in, np.float32).reshape(size, sum(widths))
        responses = np.frombuffer(shared_out, np.float32).reshape(size, deployment.J)
        host = graph.host_inputs.numpy()
        active = {conn: slot for slot, conn in enumerate(endpoints)}
        histogram = [0] * (size + 1)
        run_s = 0.0
        control.send(("ready", parity))
        while active:
            sources = (control, *active)
            ready = wait(sources)
            if control in ready:
                break
            if dwell_s and 1 < len(active) and len(ready) < len(active):
                time.sleep(dwell_s)
                ready = wait(sources, timeout=0)
                if control in ready:
                    break
            batch = []
            for conn in ready:
                try:
                    conn.recv_bytes()
                except EOFError:
                    active.pop(conn)
                    conn.close()
                else:
                    slot = active[conn]
                    host[slot] = requests[slot]
                    batch.append(conn)
            if not batch:
                continue
            start = time.perf_counter()
            actions = graph.run()
            run_s += time.perf_counter() - start
            histogram[len(batch)] += 1
            for conn in batch:
                slot = active[conn]
                responses[slot] = actions[slot]
                try:
                    conn.send_bytes(b"")
                except (BrokenPipeError, ConnectionResetError):
                    active.pop(conn)
                    conn.close()
        control.send(("stopped", {
            "graph_rows": size,
            "compiled_geometry": compile_geometry,
            "batch_histogram": {i: n for i, n in enumerate(histogram) if n},
            "requests": sum(i * n for i, n in enumerate(histogram)),
            "graph_and_copy_s": run_s,
            "startup_max_onnx_action_error": parity,
        }))
    except Exception:
        control.send(("error", traceback.format_exc()))
        raise
    finally:
        for conn in endpoints:
            conn.close()
        control.close()


class Sparse5GpuClient:
    def __init__(self, connection, slot, shared_in, shared_out, widths):
        self.connection = connection
        self.input = np.frombuffer(shared_in, np.float32).reshape(-1, sum(widths))[slot]
        self.output = np.frombuffer(shared_out, np.float32).reshape(-1, 29)[slot]
        self.widths = widths
        self.fields = np.split(self.input, np.cumsum(widths)[:-1])
        self.failed = False

    def __call__(self, proprio, orientation, reference):
        if self.failed:
            raise RuntimeError("Sparse5 GPU service slot is unavailable")
        for dst, src in zip(self.fields, (proprio, orientation, reference), strict=True):
            dst[:] = src
        # Keep slot ownership atomic even when a batch worker reaches its SIGALRM deadline.
        previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        try:
            self.connection.send_bytes(b"")
            if not self.connection.poll(15):
                raise TimeoutError("Sparse5 GPU service did not reply")
            self.connection.recv_bytes()
            return self.output.copy()
        except (OSError, EOFError):
            self.failed = True
            self.connection.close()
            raise
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


class Sparse5GpuService:
    def __init__(self, ctx, workers, checkpoint, onnx, device, widths, dwell_s, compile_geometry):
        self.widths = widths
        self.shared_in = ctx.RawArray("f", workers * sum(widths))
        self.shared_out = ctx.RawArray("f", workers * 29)
        pairs = [ctx.Pipe() for _ in range(workers)]
        self.clients, servers = zip(*pairs, strict=True)
        self.control, child_control = ctx.Pipe()
        self.servers = servers
        self.child_control = child_control
        self.slots = ctx.Queue()
        self.process = ctx.Process(
            target=_serve,
            args=(
                child_control, servers, self.shared_in, self.shared_out,
                checkpoint, onnx, device, widths, dwell_s, compile_geometry,
            ),
        )
        self.stats = None

    def __enter__(self):
        self.process.start()
        for conn in (*self.servers, self.child_control):
            conn.close()
        try:
            if not self.control.poll(300):
                raise TimeoutError("Sparse5 GPU service did not start")
            status, data = self.control.recv()
            if status != "ready":
                raise RuntimeError(f"Sparse5 GPU startup failed\n{data}")
            for slot, conn in enumerate(self.clients):
                self.slots.put((slot, conn))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    @property
    def worker_args(self):
        return self.slots, self.shared_in, self.shared_out, self.widths

    def __exit__(self, *_):
        try:
            if self.process.is_alive():
                self.control.send_bytes(b"")
            if self.control.poll(10):
                status, data = self.control.recv()
                if status == "stopped":
                    self.stats = data
        except (OSError, EOFError):
            pass
        finally:
            for conn in (*self.clients, self.control):
                conn.close()
            self.slots.close()
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()


def connect_gpu_worker(worker_args):
    slots, shared_in, shared_out, widths = worker_args
    try:
        slot, conn = slots.get(timeout=15)
    except queue.Empty as error:
        raise RuntimeError("No Sparse5 GPU slot available for collector worker") from error
    return Sparse5GpuClient(conn, slot, shared_in, shared_out, widths)
