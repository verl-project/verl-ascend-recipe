"""CPU contracts for the follow-up patch; no model or NPU dependencies."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from collections import namedtuple
from pathlib import Path
from unittest.mock import patch

RECIPE = Path(__file__).resolve().parents[1]


def archived_source(name):
    text = (RECIPE / "patch/run144/verl.patch").read_text(encoding="utf-8")
    section = next(part for part in text.split("diff --git ") if part.startswith(f"a/{name} b/{name}\n"))
    lines = [line[1:] for line in section.splitlines() if line.startswith("+") and not line.startswith("+++")]
    return "\n".join(lines) + "\n"


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Runner:
    def __init__(self, eager):
        self.model_config = types.SimpleNamespace(
            enforce_eager=eager, hf_config=types.SimpleNamespace(n_routed_experts=256, num_hidden_layers=43)
        )
        self.pointer = 1
        parameter = types.SimpleNamespace(data_ptr=lambda: self.pointer, shape=(2,), stride=lambda: (1,), dtype="bf16")
        self.model = types.SimpleNamespace(named_parameters=lambda: [("weight", parameter)])
        self.input_batch = types.SimpleNamespace(req_ids=[])

    def execute_model(self, scheduler_output):
        return "executed"

    def _dummy_run(self):
        return "dummy"

    def _determine_batch_execution_and_padding(self, num_tokens):
        return "mode", types.SimpleNamespace(num_tokens=num_tokens)


class RuntimeCompatibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        manifest = json.loads((RECIPE / "PATCH_MANIFEST.json").read_bytes())
        cls.row = next(row for row in manifest["patches"] if row["patch"] == "patch/runtime-compat/verl.patch")
        compatibility = RECIPE / cls.row["patch"]
        assert hashlib.sha256(compatibility.read_bytes()).hexdigest() == cls.row["sha256"]
        for source in cls.row["files"]:
            raw = archived_source(source["path"]).encode()
            assert hashlib.sha256(raw).hexdigest() == source["before_sha256"]
            (cls.root / source["path"]).write_bytes(raw)
        for flags in [("--check",), ()]:
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "apply", *flags, str(compatibility)],
                cwd=cls.root,
                check=True,
                capture_output=True,
            )
        for source in cls.row["files"]:
            assert hashlib.sha256((cls.root / source["path"]).read_bytes()).hexdigest() == source["after_sha256"]
        subprocess.run(
            ["git", "-c", "core.autocrlf=false", "apply", "--reverse", "--check", str(compatibility)],
            cwd=cls.root,
            check=True,
            capture_output=True,
        )

    def setUp(self):
        self.lifecycle = load_module(self.root / "rollout_lifecycle112.py")
        self.events, self.installed = [], []
        self.lifecycle.emit = lambda runner, event, **values: self.events.append((event, values))
        self.lifecycle.witness = lambda model: {"weight": {"sha256": "sample"}}
        candidates = {}
        for name in ("projection100", "canonical103", "indexer_projection111"):
            candidates[name] = types.SimpleNamespace(
                install=lambda runner, name=name: self.installed.append(name) or {"installed": True},
                __file__=__file__,
                __name__=name,
            )
        candidates["vllm_ascend.worker.model_runner_v1"] = types.SimpleNamespace(
            __file__=__file__, __name__="vllm_ascend.worker.model_runner_v1"
        )
        self.enterContext(patch.dict(sys.modules, candidates))

    def install(self, eager):
        runner = Runner(eager)
        self.lifecycle.install(runner)
        return runner

    def warmup(self, runner):
        worker = types.SimpleNamespace(model_runner=runner)
        result = self.lifecycle.capture_done(lambda worker: "warmed")(worker)
        self.assertEqual(result, "warmed")
        return worker

    def graph_wrappers(self, sizes=(2, 4, 8, 16)):
        descriptor = namedtuple("Descriptor", "num_tokens")
        entries = {
            descriptor(size): types.SimpleNamespace(aclgraph=types.SimpleNamespace(replay=lambda: "replayed"))
            for size in sizes
        }
        module = types.ModuleType("vllm_ascend.compilation.acl_graph")
        module._acl_graph_wrappers = [types.SimpleNamespace(concrete_aclgraph_entries=entries, runtime_mode="FULL")]
        self.enterContext(patch.dict(sys.modules, {module.__name__: module}))
        return entries

    def test_eager_keeps_all_numerical_controls_without_graph_capture(self):
        runner = self.install(True)
        self.assertEqual(self.installed, ["projection100", "canonical103", "indexer_projection111"])
        self.assertFalse(runner._lifecycle112["graph_enabled"])
        self.warmup(runner)
        self.assertEqual(self.events[-1][0], "native_eager_warmup_complete")
        self.assertEqual(self.events[-1][1]["captured"], [])
        self.assertEqual(runner._dummy_run(), "dummy")
        scheduled = types.SimpleNamespace(num_scheduled_tokens={})
        self.assertEqual(runner.execute_model(scheduled), "executed")
        self.assertEqual(runner._determine_batch_execution_and_padding(7)[1].num_tokens, 7)

    def test_graph_keeps_numerical_controls_and_counts_stub_replay(self):
        runner = self.install(False)
        self.assertEqual(self.installed, ["projection100", "canonical103", "indexer_projection111"])
        entries = self.graph_wrappers()
        self.warmup(runner)
        self.assertEqual(self.events[-1][0], "native_capture_complete")
        self.assertEqual(len(runner._lifecycle112["graph_ids"]), 4)
        self.assertEqual(next(iter(entries.values())).aclgraph.replay(), "replayed")
        self.assertEqual(sum(runner._lifecycle112["counts"].values()), 1)

    def test_graph_missing_capture_shape_still_fails(self):
        runner = self.install(False)
        self.graph_wrappers((2, 4, 8))
        with self.assertRaises(AssertionError):
            self.warmup(runner)

    def test_mode_cannot_change_after_initialization(self):
        for eager in (True, False):
            with self.subTest(eager=eager):
                runner = self.install(eager)
                runner.model_config.enforce_eager = not eager
                with self.assertRaises(AssertionError):
                    runner._determine_batch_execution_and_padding(7)

    def test_full_model_scope_guard_still_fails(self):
        runner = Runner(True)
        runner.model_config.hf_config.n_routed_experts = 16
        with self.assertRaises(AssertionError):
            self.lifecycle.install(runner)

    def test_graph_weight_reload_keeps_layout_assertion(self):
        runner = self.install(False)
        self.graph_wrappers()
        worker = self.warmup(runner)

        def sync(worker):
            runner.pointer = 2

        with self.assertRaisesRegex(AssertionError, "Captured parameter layout changed"):
            self.lifecycle.phase("ipc_weight_sync")(sync)(worker)

    def test_eager_weight_reload_records_without_claiming_graph_reuse(self):
        runner = self.install(True)
        worker = self.warmup(runner)

        def sync(worker):
            runner.pointer = 2
            return "synced"

        self.assertEqual(self.lifecycle.phase("ipc_weight_sync")(sync)(worker), "synced")
        self.assertEqual(runner._lifecycle112["generation"], 1)
        self.assertIsNone(self.events[-1][1]["graph_reuse_layout_safe"])

    def test_native_phase_failure_propagates(self):
        runner = self.install(True)
        worker = self.warmup(runner)

        def fail(worker):
            raise RuntimeError("native failure")

        with self.assertRaisesRegex(RuntimeError, "native failure"):
            self.lifecycle.phase("sleep")(fail)(worker)
        self.assertEqual(self.events[-1][0], "sleep_failed")

    def test_worker_loggers_create_nested_log_directories(self):
        timer = load_module(self.root / "dsv4_perf_timer.py")
        torch = types.SimpleNamespace(
            distributed=types.SimpleNamespace(is_initialized=lambda: False, get_rank=lambda: 0)
        )
        with tempfile.TemporaryDirectory() as directory:
            logs = Path(directory) / "worker" / "new-run"
            with patch.dict(sys.modules, {"torch": torch}), patch.dict(os.environ, {"DSV4_PERF_DIR": str(logs)}):
                value = timer.phase("probe")(lambda: "unchanged")()
            self.assertEqual(value, "unchanged")
            log = next((logs / "phase-timings").glob("*.jsonl"))
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([row["edge"] for row in rows], ["before", "after"])

            lifecycle = load_module(self.root / "rollout_lifecycle112.py")
            logs = Path(directory) / "other-worker" / "new-run"
            torch.npu = types.SimpleNamespace(
                mem_get_info=lambda: (8, 16),
                memory_allocated=lambda: 4,
                memory_reserved=lambda: 8,
                max_memory_allocated=lambda: 4,
                max_memory_reserved=lambda: 8,
            )
            with patch.dict(sys.modules, {"torch": torch}), patch.dict(os.environ, {"DSV4_PERF_DIR": str(logs)}):
                lifecycle.emit(None, "probe")
            row = json.loads((logs / "rollout-lifecycle-rank0.jsonl").read_text())
            self.assertEqual(row["event"], "probe")


if __name__ == "__main__":
    unittest.main()
