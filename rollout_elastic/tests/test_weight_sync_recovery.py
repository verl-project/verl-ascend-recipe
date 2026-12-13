"""Exercise transfer failure attribution without starting Ray workers."""

import asyncio
import runpy
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from test_patch_native_dispatch import load_functions


class TestTransferRecovery(unittest.TestCase):
    def test_manager_drains_only_survivors_before_reset_and_retry(self):
        class Failure(Exception):
            trainer_failed = False
            retryable = membership_changed = True
            failures = ()

        async def run():
            ready = asyncio.Event()
            events = []

            def cancel():
                events.append("cancel")
                ready.set()

            def wait(refs, **kwargs):
                self.assertTrue(ready.is_set())
                self.assertEqual(refs, ["trainer", "B"])
                events.append("drain")
                return refs, []

            attempts = []

            async def execute(attempt):
                attempts.append((attempt.target_version, [member.replica_id for member in attempt.replicas]))
                if len(attempts) == 1:
                    raise Failure()

            manager = Mock(
                backend="nccl",
                _sync_lock=threading.Lock(),
                _dead_lock=threading.Lock(),
                membership_changed=False,
                replicas=["A", "B"],
                _pending_replicas=[],
                _hccl_cancelled=asyncio.create_task(ready.wait()),
                fault_tolerance=SimpleNamespace(max_weight_sync_retries=1, weight_sync_transfer_timeout_s=20),
            )
            manager._snapshot_replica.side_effect = lambda rid: SimpleNamespace(replica_id=rid)
            manager._create_attempt.side_effect = lambda v, members: SimpleNamespace(target_version=v, replicas=members)
            manager._execute_attempt = execute
            manager._hccl_generation.cancel.remote = AsyncMock(side_effect=cancel)
            manager._handle_stage_failure.side_effect = lambda attempt, failure: tuple(attempt.replicas[1:])
            manager._hccl_transfers = [
                SimpleNamespace(ref=ref, member=SimpleNamespace(side=side, replica_id=ref))
                for ref, side in [("trainer", "trainer"), ("A", "rollout"), ("B", "rollout")]
            ]
            manager._reset_surviving_groups = AsyncMock(side_effect=lambda attempt: events.append("reset"))
            manager._wake_and_resume = AsyncMock()
            manager._publish_promoted_replicas = AsyncMock()
            namespace = {"asyncio": asyncio, "ray": SimpleNamespace(wait=wait), "WeightSyncStageFailure": Failure}
            load_functions("checkpoint.py", {"_mgr_update_weights"}, namespace)
            await namespace["_mgr_update_weights"](manager, global_steps=8)
            self.assertEqual(events, ["cancel", "drain", "reset"])
            self.assertEqual(attempts, [(8, ["A", "B"]), (8, ["B"])])
            manager._commit_attempt.assert_called_once()
            manager._wake_and_resume.assert_awaited_once()

        asyncio.run(run())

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
