"""Process boundary for a weight-sync HCCL communicator."""

import asyncio
import ctypes
import logging
import multiprocessing
import os
import signal
import sys
import traceback

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

logger = logging.getLogger(__name__)


@ray.remote(num_cpus=0)
class HcclGeneration:
    """Shared cancellation signal that runs outside the blocked workers."""

    def __init__(self):
        self.cancelled = asyncio.Event()

    async def wait(self):
        await self.cancelled.wait()

    async def cancel(self):
        self.cancelled.set()


def create_hccl_generation():
    # The checkpoint manager must survive a rollout node failure to run recovery.
    node_id = ray.get_runtime_context().get_node_id()
    strategy = NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
    logger.info("Placing HcclGeneration on checkpoint manager node %s", node_id)
    return HcclGeneration.options(scheduling_strategy=strategy).remote()


def cancellation_ready(signal_ref):
    ready, _ = ray.wait([signal_ref], timeout=0, fetch_local=False)
    return bool(ready)


class HcclProcessError(RuntimeError):
    """The isolated communicator could not finish the operation."""


class BroadcastInterrupted(HcclProcessError):
    """The manager invalidated this communicator while an operation was pending."""


def _serve(parent_pid, pipe, host_bucket, device, address, port, rank, world_size):
    try:
        if sys.platform == "linux":
            # Clean up a stuck native call even if Ray kills the owning worker.
            if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
                raise RuntimeError("cannot install parent-death signal")
            if os.getppid() != parent_pid:
                return

        import torch
        import torch_npu  # noqa: F401

        from verl.utils.distributed import stateless_init_process_group

        torch.npu.set_device(device)
        comm = stateless_init_process_group(address, port, rank, world_size, device)
        bucket = torch.empty_like(host_bucket, device="npu")
        pipe.send(None)
        while True:
            op = pipe.recv()
            if op == "close":
                comm.destroyComm(comm.comm)
                pipe.send(None)
                return
            if op == "barrier":
                barrier = torch.ones(1, dtype=torch.int8, device="npu")
                comm.all_reduce(barrier)
            elif op == "broadcast":
                if rank == 0:
                    bucket.copy_(host_bucket)
                comm.broadcast(bucket, src=0)
                if rank > 0:
                    torch.npu.synchronize()
                    host_bucket.copy_(bucket)
            else:
                raise ValueError(f"unknown HCCL command {op}")
            torch.npu.synchronize()
            pipe.send(None)
    except EOFError:
        pass
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


class HcclProcess:
    def __init__(self, bucket_size, device, metadata, rank, world_size, cancelled):
        import torch

        self.cancelled = cancelled
        self.rank = rank
        self.world_size = world_size
        self.host_bucket = torch.empty(bucket_size, dtype=torch.uint8).share_memory_()
        ctx = multiprocessing.get_context("spawn")
        self.pipe, child_pipe = ctx.Pipe()
        self.process = ctx.Process(
            target=_serve,
            args=(
                os.getpid(),
                child_pipe,
                self.host_bucket,
                device,
                metadata.dist_ip,
                metadata.dist_port,
                rank,
                world_size,
            ),
            daemon=True,
        )
        try:
            self.process.start()
        finally:
            child_pipe.close()
        try:
            self._wait()
        except BaseException:
            self.stop()
            raise

    def check_cancelled(self):
        if self.cancelled():
            logger.warning("Stopping cancelled HCCL process pid=%s rank=%s", self.process.pid, self.rank)
            self.stop()
            raise BroadcastInterrupted("HCCL generation cancelled by checkpoint manager")

    def _wait(self):
        while not self.pipe.poll(0.25):
            self.check_cancelled()
        try:
            error = self.pipe.recv()
        except (EOFError, OSError) as exc:
            raise HcclProcessError(f"HCCL process exited on rank {self.rank}") from exc
        if error is not None:
            raise HcclProcessError(error)

    def command(self, name):
        self.check_cancelled()
        try:
            self.pipe.send(name)
            self._wait()
        except OSError as exc:
            self.stop()
            raise HcclProcessError(f"HCCL process unavailable on rank {self.rank}") from exc
        except HcclProcessError:
            self.stop()
            raise

    def broadcast(self, bucket, src):
        if self.rank == src:
            self.host_bucket.copy_(bucket)
        self.command("broadcast")
        if self.rank != src:
            bucket.copy_(self.host_bucket)

    def stop(self):
        if self.process.is_alive():
            self.process.kill()
        # The manager bounds the stage wait. A reset ACK must never precede
        # actual child exit, even when the driver takes longer to reclaim it.
        self.process.join()
        self.pipe.close()
