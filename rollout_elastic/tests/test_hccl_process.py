"""CPU regression for killing a blocked communicator at a known point."""

import ast
import asyncio
import functools
import multiprocessing
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import ray
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers/rollout/fault_tolerance"))
import hccl_process

native_serve = hccl_process._serve


def load_patches(filename, names, namespace):
    source = Path(__file__).parents[1] / f"patch/{filename}.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    functions = [
        fn for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name in names
    ]
    for fn in functions:
        fn.decorator_list = []
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *functions],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace


def mark_hccl_entry(markers, parent_pid, pipe, host_bucket, device, address, port, rank, world_size):
    from verl.utils import distributed

    init = distributed.stateless_init_process_group

    def instrument(*args):
        comm = init(*args)
        broadcast = comm.broadcast

        def marked(*args, **kwargs):
            markers[rank].set()
            return broadcast(*args, **kwargs)

        comm.broadcast = marked
        return comm

    with patch.object(distributed, "stateless_init_process_group", instrument):
        native_serve(parent_pid, pipe, host_bucket, device, address, port, rank, world_size)


def cpu_collective(entered, block, parent_pid, pipe, host_bucket, device, address, port, rank, world_size):
    pipe.send(None)
    while True:
        command = pipe.recv()
        if command == "broadcast":
            entered.set()
            if block:
                threading.Event().wait()
            host_bucket.fill_(37)
        pipe.send(None)
        if command == "close":
            return


class EntryMarker:
    def __init__(self, path):
        self.path = Path(path)

    def set(self):
        self.path.touch()


@ray.remote(num_cpus=0)
class CommWorker:
    def transfer(self, signal_refs, entered, block):
        target = functools.partial(cpu_collective, EntryMarker(entered), block)
        with patch.object(hccl_process, "_serve", target):
            group = hccl_process.HcclProcess(
                32,
                0,
                SimpleNamespace(dist_ip="localhost", dist_port=0),
                1,
                2,
                functools.partial(hccl_process.cancellation_ready, signal_refs[0]),
            )
        try:
            bucket = torch.zeros(32, dtype=torch.uint8)
            group.broadcast(bucket, 0)
            return bucket.tolist()
        finally:
            group.stop()

    def reset(self):
        return os.getpid()


class TestHcclRecovery(unittest.TestCase):
    def test_generation_is_pinned_to_manager_node(self):
        with patch.object(ray, "get_runtime_context") as context, patch.object(hccl_process, "HcclGeneration") as actor:
            node_id = ray.NodeID.from_random().hex()
            context.return_value.get_node_id.return_value = node_id
            generation = hccl_process.create_hccl_generation()
            strategy = actor.options.call_args.kwargs["scheduling_strategy"]
            self.assertEqual(strategy.node_id, node_id)
            self.assertFalse(strategy.soft)
            self.assertIs(generation, actor.options.return_value.remote.return_value)

    def test_isolated_broadcast_owns_completion_on_actor_thread(self):
        patches = load_patches(
            "checkpoint", {"init_broadcast", "wait_broadcast"}, {"HcclProcess": hccl_process.HcclProcess}
        )
        for isolated in (True, False):
            group = Mock(spec=hccl_process.HcclProcess) if isolated else object()
            operation = Mock(pyhccl=group)
            native_init, native_wait = Mock(), AsyncMock(return_value="native metadata")
            socket = Mock()
            socket.poll.side_effect = [False, True]
            patches["init_broadcast"](native_init, operation, 1, group, "bucket", "metadata", socket, "topic")
            result = asyncio.run(patches["wait_broadcast"](native_wait, operation))
            if isolated:
                group.check_cancelled.assert_called_once()
                operation._run.assert_called_once()
                native_wait.assert_not_awaited()
                self.assertEqual(result, "metadata")
            else:
                native_init.assert_called_once()
                native_wait.assert_awaited_once()
                self.assertEqual(result, "native metadata")

    @unittest.skipUnless(os.environ.get("ROLLOUT_ELASTIC_RUN_NPU_TEST") == "1", "requires three dedicated NPUs")
    def test_real_hccl_peer_loss(self):
        import torch_npu  # noqa: F401

        ctx = multiprocessing.get_context("spawn")
        markers = [ctx.Event() for _ in range(3)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            for size in (3, 2):
                signal = threading.Event()
                deadline = time.monotonic() + 120
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                metadata = SimpleNamespace(dist_ip="127.0.0.1", dist_port=port)

                def create(rank, metadata=metadata, size=size, signal=signal, deadline=deadline):
                    return hccl_process.HcclProcess(
                        4096, rank, metadata, rank, size, lambda: signal.is_set() or time.monotonic() > deadline
                    )

                groups = []
                try:
                    with patch.object(hccl_process, "_serve", functools.partial(mark_hccl_entry, markers)):
                        for group in pool.map(create, range(size)):
                            groups.append(group)
                    for result in [pool.submit(group.command, "barrier") for group in groups]:
                        result.result(timeout=120)
                    buckets = [torch.zeros(4096, dtype=torch.uint8, device=f"npu:{i}") for i in range(2)]
                    if size == 3:
                        # Withhold rank 2 at this bucket. Kill only our test peer
                        # once both surviving processes have entered the collective.
                        old = [pool.submit(groups[i].broadcast, buckets[i], 0) for i in range(2)]
                        self.assertTrue(all(event.wait(30) for event in markers[:2]))
                        self.assertTrue(any(not result.done() for result in old))
                        groups[2].stop()
                        signal.set()
                        for result in old:
                            try:
                                result.result(timeout=30)
                            except hccl_process.HcclProcessError:
                                pass
                        self.assertEqual((buckets[0].int() + 1).sum().item(), 4096)
                    else:
                        for value in range(1, 11):
                            buckets[0].fill_(value)
                            results = [pool.submit(groups[i].broadcast, buckets[i], 0) for i in range(2)]
                            for result in results:
                                result.result(timeout=30)
                            self.assertTrue(torch.all(buckets[1] == value).item())
                finally:
                    signal.set()
                    for group in groups:
                        group.stop()

    def test_interrupted_ipc_receiver_acknowledges_without_applying_weights(self):
        namespace = {
            "HcclProcessError": hccl_process.HcclProcessError,
            "ensure_async_iterator": lambda iterator: iterator,
            "StaleWeightSyncAttempt": ValueError,
        }
        load_patches("vllm", {"async_send_weights", "receive_weights"}, namespace)

        async def broken_transfer():
            raise hccl_process.BroadcastInterrupted("cancel")
            yield

        sender = Mock(attempt_id=1, target_version=7)
        with self.assertRaises(hccl_process.BroadcastInterrupted):
            asyncio.run(namespace["async_send_weights"](sender, broken_transfer()))
        sender.socket.recv.assert_called_once()
        sender._cleanup.assert_called_once()
        (envelope,) = sender.socket.send_pyobj.call_args.args
        for attempt_id in (1, 2):
            receiver = Mock()
            receiver.socket.recv_pyobj.return_value = envelope
            apply = Mock()
            if attempt_id == 1:
                self.assertIs(namespace["receive_weights"](receiver, apply, attempt_id=1, target_version=7), False)
            else:
                with self.assertRaises(ValueError):
                    namespace["receive_weights"](receiver, apply, attempt_id=2, target_version=7)
            receiver.socket.send.assert_called_once_with(b"")
            receiver._cleanup.assert_called_once()
            apply.assert_not_called()

    def test_ray_signal_releases_queued_reset(self):
        modules = tempfile.TemporaryDirectory()
        self.addCleanup(modules.cleanup)
        shutil.copy(hccl_process.__file__, modules.name)
        paths = [str(Path(__file__).parent.resolve()), modules.name]
        ray.init(
            num_cpus=1,
            include_dashboard=False,
            runtime_env={"env_vars": {"PYTHONPATH": os.pathsep.join([*paths, os.environ.get("PYTHONPATH", "")])}},
        )
        try:
            worker = CommWorker.remote()
            original_pid = ray.get(worker.reset.remote(), timeout=60)
            control = hccl_process.create_hccl_generation()
            with tempfile.TemporaryDirectory() as tmp:
                marker = Path(tmp) / "broadcast"
                transfer = worker.transfer.remote((control.wait.remote(),), str(marker), True)
                deadline = time.monotonic() + 60
                while not marker.exists():
                    if ray.wait([transfer], timeout=0.1)[0]:
                        ray.get(transfer)
                        self.fail("injected broadcast returned before cancellation")
                    self.assertLess(time.monotonic(), deadline)
                queued = worker.reset.remote()
                self.assertFalse(ray.wait([queued], timeout=0.1)[0])
                ray.get(control.cancel.remote(), timeout=10)
                with self.assertRaises(ray.exceptions.RayTaskError) as error:
                    ray.get(transfer, timeout=10)
                self.assertIn("generation cancelled", str(error.exception))
                self.assertEqual(ray.get(queued, timeout=10), original_pid)
                fresh = hccl_process.create_hccl_generation()
                retry = worker.transfer.remote((fresh.wait.remote(),), str(marker), False)
                self.assertEqual(ray.get(retry, timeout=60), [37] * 32)
        finally:
            ray.shutdown()

    def test_cancel_inflight_and_rebuild_on_same_worker(self):
        ctx = multiprocessing.get_context("spawn")
        entered = ctx.Event()
        metadata = SimpleNamespace(dist_ip="localhost", dist_port=0)
        bucket = torch.zeros(32, dtype=torch.uint8)
        for block in (True, False):
            entered.clear()
            target = functools.partial(cpu_collective, entered, block)
            with patch.object(hccl_process, "_serve", target):
                group = hccl_process.HcclProcess(
                    bucket.numel(),
                    0,
                    metadata,
                    1,
                    2,
                    lambda block=block: block and entered.is_set(),
                )
            try:
                group.command("barrier")
                if block:
                    with self.assertRaises(hccl_process.BroadcastInterrupted):
                        group.broadcast(bucket, 0)
                    self.assertTrue(entered.is_set())
                    self.assertIsNotNone(group.process.exitcode)
                    self.assertFalse(bucket.any())
                else:
                    for _ in range(10):
                        bucket.zero_()
                        group.broadcast(bucket, 0)
                        self.assertTrue(torch.all(bucket == 37))
                    group.command("close")
            finally:
                group.stop()


if __name__ == "__main__":
    unittest.main()
