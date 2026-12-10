"""Exercise transfer failure attribution without starting Ray workers."""

import asyncio
import runpy
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_patch_native_dispatch import load_functions


class TestTransferRecovery(unittest.TestCase):
    def test_isolated_rollout_errors_across_sync_stages(self):
        module = Path(__file__).parents[1] / "workers/rollout/fault_tolerance/weight_sync.py"
        exceptions = SimpleNamespace(is_transient_fault=lambda error: False)
        with patch.dict(sys.modules, {"verl.workers.rollout.fault_tolerance.exceptions": exceptions}):
            sync = SimpleNamespace(**runpy.run_path(str(module)))

        members = [("trainer", None), ("rollout", "A"), ("rollout", "A"), ("rollout", "B")]
        refs = [sync.StageRef(i, sync.SyncMember(side, i, rid)) for i, (side, rid) in enumerate(members)]
        for stage, failed, retryable in [
            (sync.WeightSyncStage.TRANSFER, {1, 2}, True),
            (sync.WeightSyncStage.TRANSFER, {0, 1}, False),
            (sync.WeightSyncStage.TRANSFER, {1, 3}, False),
            (sync.WeightSyncStage.FINALIZE, {1, 2}, True),
            (sync.WeightSyncStage.RESET_GROUP, {1, 2}, True),
        ]:
            with self.subTest(stage=stage, failed=failed):

                def get(ref, failed=failed):
                    if ref in failed:
                        raise RuntimeError("remote worker error")

                result = asyncio.run(
                    sync.wait_ray_stage(
                        refs,
                        stage=stage,
                        timeout_s=5,
                        ray_wait_fn=lambda refs, **kwargs: (refs, []),
                        ray_get_fn=get,
                        attempt_valid=lambda: True,
                    )
                )
                self.assertEqual(result.retryable, retryable)
                if retryable:
                    self.assertEqual(result.failed_replica_ids, ("A",))

        for stage, errors, retryable in [
            (sync.WeightSyncStage.TRANSFER, {1: RuntimeError(), 2: TimeoutError()}, True),
            (sync.WeightSyncStage.TRANSFER, {1: TimeoutError()}, True),
            (sync.WeightSyncStage.TRANSFER, {1: RuntimeError(), 3: TimeoutError()}, False),
            (sync.WeightSyncStage.RESET_GROUP, {1: RuntimeError(), 2: TimeoutError()}, True),
        ]:
            with self.subTest(stage=stage, errors=errors):

                def read(ref, errors=errors):
                    if ref in errors:
                        raise errors[ref]

                result = asyncio.run(
                    sync.wait_ray_stage(
                        refs,
                        stage=stage,
                        timeout_s=5,
                        ray_wait_fn=lambda refs, **kwargs: (refs, []),
                        ray_get_fn=read,
                        attempt_valid=lambda: True,
                    )
                )
                self.assertEqual(result.retryable, retryable)
                if retryable:
                    self.assertEqual(result.failed_replica_ids, ("A",))

        async def run_replica_stage(stage):
            async def operation(member):
                if member.replica_id == "A":
                    raise RuntimeError("replica unavailable")

            return await sync.wait_replica_stage(
                [(entry.member, operation(entry.member)) for entry in refs[1:]],
                stage=stage,
                timeout_s=5,
                attempt_valid=lambda: True,
            )

        for stage in (sync.WeightSyncStage.SLEEP, sync.WeightSyncStage.VERIFY_VERSION, sync.WeightSyncStage.WAKE_UP):
            with self.subTest(stage=stage):
                result = asyncio.run(run_replica_stage(stage))
                self.assertTrue(result.retryable)
                self.assertEqual(result.failed_replica_ids, ("A",))

    def test_last_failed_replica_stops_the_attempt(self):
        module = Path(__file__).parents[1] / "workers/rollout/fault_tolerance/weight_sync.py"
        exceptions = SimpleNamespace(is_transient_fault=lambda error: False)
        with patch.dict(sys.modules, {"verl.workers.rollout.fault_tolerance.exceptions": exceptions}):
            sync = SimpleNamespace(**runpy.run_path(str(module)))
        member = sync.SyncMember("rollout", 0, "A")
        result = asyncio.run(
            sync.wait_ray_stage(
                [sync.StageRef(1, member)],
                stage=sync.WeightSyncStage.TRANSFER,
                timeout_s=5,
                ray_wait_fn=lambda refs, **kwargs: (refs, []),
                ray_get_fn=Mock(side_effect=RuntimeError("NPU error")),
                attempt_valid=lambda: True,
            )
        )
        self.assertTrue(result.retryable)
        self.assertEqual(result.failed_replica_ids, ("A",))

        class Failure(Exception):
            trainer_failed = membership_changed = False
            retryable = result.retryable
            failures = result.failures
            failed_replica_ids = result.failed_replica_ids

        manager = SimpleNamespace(
            replicas=["A"],
            _pending_replicas=[],
            _replica_id=str,
            _dead_lock=threading.Lock(),
            _membership_epoch=0,
        )
        namespace = {}
        load_functions("checkpoint.py", {"_handle_stage_failure"}, namespace)
        failure = Failure()
        with self.assertRaises(Failure) as raised:
            namespace["_handle_stage_failure"](manager, SimpleNamespace(replicas=[member]), failure)
        self.assertIs(raised.exception, failure)
        self.assertEqual(manager.replicas, [])
