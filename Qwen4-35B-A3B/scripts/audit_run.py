"""Audit both independent FP32 logprob comparisons and time real rollout work."""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict, deque
from pathlib import Path

import torch


def signature(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).digest()


def audit(run, steps, *, prefix=False, final_policy_probe=False):
    step_metrics = {}
    published = {"old": [], "update": []}
    # Concurrent Ray workers can split a print into multiple log lines.
    event = re.compile(r"((old|update)--?[0-9]+-[a-f0-9]{32}[.]pt)")
    metric = re.compile(r"(?:^|\s)([\w./@-]+):([-+0-9.eE]+)(?=\s|$)")
    with (run / "stdout.log").open(errors="replace") as log:
        for line in log:
            if prefix:
                for filename, phase in event.findall(line):
                    published[phase].append(filename)
            if "timing_s/gen:" not in line or "timing_s/step:" not in line:
                continue
            values = {k: float(v) for k, v in metric.findall(line)}
            if "step" in values:
                step_metrics[int(values["step"])] = values
                if prefix and int(values["step"]) == steps:
                    break
    result = {}
    unmatched = defaultdict(deque)
    root = run / "evidence"
    probe_step = None
    skipped_probe_files = 0
    if final_policy_probe:
        probe = json.loads((root / "final-policy-probe.json").read_text())
        if probe["policy_version"] != steps or probe["score_step"] != steps + 1:
            raise ValueError("The final score was not recorded after the last training step")
        probe_step = probe["score_step"]
    for phase in ("old", "update"):
        files = sorted(root / name for name in set(published[phase])) if prefix else sorted(root.glob(phase + "-*.pt"))
        for file in files:
            data = torch.load(file, map_location="cpu", weights_only=True)
            assert data["phase"] == phase
            if phase == "old" and probe_step is not None and data["step"] == probe_step:
                assert data["policy_version"] == steps and probe["responses"] == 16
                assert probe["rollout_versions"] == [[steps, steps]] * 16
                # The trainer pads the final 16-row batch to a multiple of 80.
                # Only accept it with the explicit trainer event, a single
                # repeated synthetic prompt and no valid padding token.
                assert len(data["rows"]) == 80
                notice = "Upsampled batch from 16 to 80 with 64 synthetic padding samples for required_multiple=80"
                with (run / "stdout.log").open(errors="replace") as stream:
                    assert any(notice in line for line in stream)
                prompt_ids = torch.load(root / f"prompts-{probe_step:04d}.pt", map_location="cpu", weights_only=True)
                hashes = json.loads((root / f"prompts-{probe_step:04d}.json").read_text())
                assert len(prompt_ids) == len(hashes) == len(data["rows"])
                assert hashes == [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in prompt_ids]
                padding, real = [], []
                counted = 0
                for row, digest in zip(data["rows"], hashes, strict=True):
                    a, b = row["base"], row["independent"]
                    assert a.shape == b.shape == row["positions"].shape == row["ids"].shape
                    assert a.dtype == b.dtype == torch.float32 and a.isfinite().all()
                    assert torch.equal(a.view(torch.int32), b.view(torch.int32))
                    (real if a.numel() else padding).append(digest)
                    counted += a.numel()
                assert len(padding) == 64 and len(set(padding)) == 1
                assert len(real) == len(set(real)) == 16 and not set(padding).intersection(real)
                assert counted == data["total"] > 0 and data["bad"] == data["peak"] == 0
                probe.update(valid_rows=len(real), valid_tokens=counted, masked_padding_rows=len(padding))
                skipped_probe_files += 1
                continue
            assert data["step"] is not None and data["policy_version"] == data["step"] - 1
            for row in data["rows"]:
                a, b = row["base"], row["independent"]
                assert a.shape == b.shape == row["positions"].shape and a.numel()
                assert a.dtype == b.dtype == torch.float32 and a.isfinite().all() and b.isfinite().all()
                if phase == "old":
                    assert row["ids"].shape == a.shape
                    step = data["step"]
                    unmatched[(step, signature(b), signature(row["ids"].long()), signature(row["positions"]))].append(
                        step
                    )
                else:
                    known = unmatched.get(
                        (data["step"], signature(a), signature(row["ids"].long()), signature(row["positions"]))
                    )
                    if not known:
                        raise ValueError(f"Update row does not match any independently scored response: {file}")
                    step = known.popleft()
                r = result.setdefault(
                    step,
                    dict(
                        old_tokens=0, update_tokens=0, old_rows=0, update_rows=0, old_bad=0, update_bad=0, ranks=set()
                    ),
                )
                r[phase + "_tokens"] += a.numel()
                r[phase + "_bad"] += int((a.view(torch.int32) != b.view(torch.int32)).sum())
                r[phase + "_rows"] += 1
                if phase == "update":
                    r["ranks"].add(data["rank"])
    if final_policy_probe and skipped_probe_files != 1:
        raise ValueError("Expected one score-only probe after the last policy publication")
    unpaired = sum(map(len, unmatched.values()))
    expected = set(range(1, steps + 1))
    complete = set(step_metrics) == set(result) == expected and not unpaired
    zero = True
    positive_gradients = []
    zero_signal_warmup = []
    for step, r in result.items():
        values = step_metrics.get(step, {})
        r["ranks"] = sorted(r["ranks"])
        r["metrics"] = {
            k: values.get(k)
            for k in (
                "timing_s/gen",
                "timing_s/old_log_prob",
                "timing_s/ref",
                "timing_s/update_actor",
                "timing_s/update_weights",
                "timing_s/step",
                "actor/lr",
                "actor/grad_norm",
                "actor/loss",
                "actor/pg_loss",
                "actor/kl_loss",
                "critic/advantages/min",
                "critic/advantages/max",
                "perf/throughput",
                "perf/total_num_tokens",
                "response_length/mean",
                "response_length/min",
                "response_length/max",
                "response_length/clip_ratio",
            )
        }
        complete &= (
            r["ranks"] == list(range(8))
            and r["old_rows"] == r["update_rows"] == 80
            and r["old_tokens"] == r["update_tokens"] == round(values.get("response_length/mean", 0) * 80)
        )
        complete &= all(
            math.isfinite(values.get(k, 0)) and values.get(k, 0) > 0
            for k in ("actor/lr", "timing_s/gen", "timing_s/update_actor", "timing_s/update_weights", "timing_s/step")
        )
        grad = values.get("actor/grad_norm")
        if grad is not None and math.isfinite(grad) and grad > 0:
            positive_gradients.append(step)
        elif step in (1, 2) and all(
            values.get(k) == 0.0
            for k in (
                "actor/grad_norm",
                "actor/loss",
                "actor/pg_loss",
                "actor/kl_loss",
                "critic/advantages/min",
                "critic/advantages/max",
            )
        ):
            zero_signal_warmup.append(step)
        prompt_file = root / f"prompts-{step:04d}.pt"
        complete &= prompt_file.is_file()
        if prompt_file.is_file():
            prompts = torch.load(prompt_file, map_location="cpu", weights_only=True)
            hashes = [signature(row).hex() for row in prompts]
            if hashes != json.loads(prompt_file.with_suffix(".json").read_text()):
                raise ValueError(f"Saved prompt token digests disagree at step {step}")
            prompt_tokens = sum(row.numel() for row in prompts)
            complete &= len(prompts) == 80 and prompt_tokens + r["old_tokens"] == round(values["perf/total_num_tokens"])
            r["input_batch_sha256"] = hashlib.sha256("".join(sorted(hashes)).encode("ascii")).hexdigest()
        zero &= r["old_bad"] == r["update_bad"] == 0
        if values.get("timing_s/gen", 0) > 0:
            r["generation_output_tok_s"] = r["old_tokens"] / values["timing_s/gen"]
            r["end_to_end_output_tok_s"] = r["old_tokens"] / values["timing_s/step"]
    exit_path = run / "exit"
    all_positive = set(positive_gradients) == expected
    if prefix:
        return dict(
            run=str(run),
            expected_steps=steps,
            scope="completed_prefix",
            coverage_complete=False,
            exact_pass=False,
            prefix_coverage_complete=bool(complete and all_positive),
            prefix_exact=bool(complete and all_positive and zero),
            unmatched_old_rows=unpaired,
            records=result,
        )
    complete &= not (root / "first_logprob_difference.json").exists()
    complete &= exit_path.is_file() and exit_path.read_text().strip() == "0"
    report = dict(
        run=str(run),
        expected_steps=steps,
        coverage_complete=bool(complete and all_positive),
        exact_pass=bool(complete and all_positive and zero),
        score_coverage_complete=bool(complete),
        scores_bitwise_equal=bool(complete and zero),
        positive_gradient_steps=sorted(positive_gradients),
        zero_signal_warmup_steps=sorted(zero_signal_warmup),
        unmatched_old_rows=unpaired,
        records=result,
    )
    if final_policy_probe:
        report["final_probe_score_step"] = probe_step
        report["probe_coverage"] = probe
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("steps", type=int)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prefix", action="store_true", help="Audit a completed prefix of an ongoing run")
    mode.add_argument(
        "--final-policy-probe",
        action="store_true",
        help="Count the final score-only probe separately from training steps",
    )
    args = parser.parse_args()
    report = audit(args.run, args.steps, prefix=args.prefix, final_policy_probe=args.final_policy_probe)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}))

    if not report["prefix_exact" if args.prefix else "exact_pass"]:
        raise SystemExit(1)
