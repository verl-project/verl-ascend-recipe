import asyncio
import json
import os
from time import perf_counter

from verl.checkpoint_engine.base import CheckpointEngineManager as BaseCheckpointEngineManager
from verl.utils.ray_utils import auto_await


class CheckpointEngineManager(BaseCheckpointEngineManager):
    @auto_await
    async def update_weights(self, global_steps=None):
        started = perf_counter()
        metrics = await super().update_weights(global_steps)
        sync_seconds = perf_counter() - started
        from hy4_top64_ep_ipc import enabled, verify_delivery

        if enabled():
            from hy4_top64_rl_gate import save_json, sync_directory

            version, audit = sync_directory(global_steps)
            if version != global_steps:
                raise RuntimeError(f"EP delivery version {version} differs from step {global_steps}")
            report = verify_delivery(audit, version)
            from hy4_top64_direct_expert_export import enabled as direct_export_enabled

            if direct_export_enabled() and version == 0 and os.environ.get("HY4_TOP64_FAST_RETRY") != "1":
                if os.environ.get("HY4_TOP64_LONG_REWARD") == "1":
                    from hy4_top64_long_reward import compare_cold_signature

                    report["cold_resident_comparison"] = compare_cold_signature(audit)
                else:
                    from hy4_top64_local_ipc import compare_initial_resident

                    report["old_resident_comparison"] = compare_initial_resident(audit)
            save_json(audit / "ipc-ep-verification.json", report)
            print("HY4 destination EP IPC " + json.dumps(report, sort_keys=True), flush=True)
        if self.backend == "naive" and os.environ.get("HY4_TOP32_SHM_CPU") == "1":
            started_cleanup = perf_counter()
            results = await asyncio.gather(
                *(
                    server.release_weight_spool.remote(global_steps)
                    for replica in self.replicas
                    for server in replica.servers
                )
            )
            expected = set(os.environ["HY4_TOP64_NODES"].split())
            actual = {row["ip"] for row in results}
            if actual != expected:
                raise RuntimeError(f"HY4 weight spool cleanup expected {expected}, got {actual}")
            print(
                "HY4 weight sync phases "
                + json.dumps(
                    {
                        "step": global_steps,
                        "transfer_and_wakeup_s": sync_seconds,
                        "cleanup_s": perf_counter() - started_cleanup,
                        "spools": results,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        return metrics
