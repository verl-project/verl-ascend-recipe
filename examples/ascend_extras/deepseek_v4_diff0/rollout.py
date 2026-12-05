import json
import os
from pathlib import Path

import torch
from support import experiment_config, publish, wait_json
from vllm import LLM, SamplingParams


def main():
    config = experiment_config()
    root = Path(os.environ["DIFF0_ROOT"])
    run = root / "runs" / os.environ["DIFF0_RUN"]
    settings = dict(
        model=str(root / "proxy4"),
        tensor_parallel_size=1,
        distributed_executor_backend="mp",
        block_size=32,
        dtype="bfloat16",
        logprobs_mode="raw_logprobs",
        trust_remote_code=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_model_len=max(4096, max(config["lengths"]) + config["response_tokens"] + 1),
        max_num_batched_tokens=max(4096, max(config["lengths"]) + config["response_tokens"] + 1),
        max_num_seqs=4,
        gpu_memory_utilization=0.95,
        seed=42,
        worker_extension_cls="verl.experimental.deepseek_v4_batch_invariant.online_worker.OnlineWorker",
    )
    publish(run / "serving-settings.json", settings)
    engine = LLM(**settings)
    print(engine.collective_rpc("install_batch_invariance"), flush=True)
    meta = wait_json(run / "sync-metadata.json")
    print(engine.collective_rpc("setup_online_sync", args=(meta,)), flush=True)
    tok = engine.get_tokenizer()
    dataset_root = Path(os.environ.get("GSM8K_JSONL_DIR", "/mnt/share/datasets/gsm8k"))
    items = [json.loads(line) for line in (dataset_root / "train.jsonl").read_text().splitlines()]
    lengths = config["lengths"]
    prompts = []
    for i, length in enumerate(lengths):
        base = tok.encode(items[i]["question"])
        prompts.append((base * (length // len(base) + 1))[:length])
    params = SamplingParams(temperature=0, max_tokens=config["response_tokens"], ignore_eos=True, logprobs=1)

    def generate(batch):
        return engine.generate([{"prompt_token_ids": p} for p in batch], params, use_tqdm=False)

    def receipt(out):
        s = out.outputs[0]
        return dict(
            tokens=list(s.token_ids),
            logprobs=[float(lp[t].logprob) for t, lp in zip(s.token_ids, s.logprobs, strict=True)],
        )

    for version in range(config["steps"] + 1):
        wait_json(run / f"ready-send-v{version}.json")
        print("RECEIVE_VERSION", version, flush=True)
        sync = engine.collective_rpc("receive_online_weights", args=(version,))
        engine.reset_prefix_cache()
        publish(run / f"sync-v{version}.json", sync)
        print("GENERATE_SINGLE", version, flush=True)
        single = [receipt(generate([p])[0]) for p in prompts]
        publish(run / f"single-v{version}.json", single)
        print("GENERATE_MIXED", version, flush=True)
        mixed = [receipt(out) for out in generate(prompts)]
        publish(run / f"mixed-v{version}.json", mixed)
        print("GENERATE_PREFILL", version, flush=True)
        replay = engine.generate(
            [{"prompt_token_ids": p + s["tokens"]} for p, s in zip(prompts, single, strict=True)],
            SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, prompt_logprobs=1),
            use_tqdm=False,
        )
        prefill = [
            [float(out.prompt_logprobs[len(p) + i][token].logprob) for i, token in enumerate(s["tokens"])]
            for out, p, s in zip(replay, prompts, single, strict=True)
        ]
        checks = []
        for p, a, b, c in zip(prompts, single, mixed, prefill, strict=True):
            x = torch.tensor(a["logprobs"])
            y = torch.tensor(b["logprobs"])
            z = torch.tensor(c)
            row = dict(
                length=len(p),
                valid=x.numel(),
                finite=bool(torch.isfinite(x).all() and torch.isfinite(y).all() and torch.isfinite(z).all()),
                same_tokens=a["tokens"] == b["tokens"],
                batch_mismatch=int((x.view(torch.int32) != y.view(torch.int32)).sum()),
                pd_mismatch=int((x.view(torch.int32) != z.view(torch.int32)).sum()),
            )
            checks.append(row)
        publish(
            run / f"rollout-v{version}.json",
            dict(version=version, prompts=prompts, single=single, mixed=mixed, prefill=prefill, checks=checks),
        )
        print("ROLLOUT_VERSION", version, checks, flush=True)
        assert all(
            row["valid"] == config["response_tokens"]
            and row["finite"]
            and row["same_tokens"]
            and row["batch_mismatch"] == 0
            and row["pd_mismatch"] == 0
            for row in checks
        ), checks
    wait_json(run / "training-complete.json")
    print("ONLINE_INFERENCE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
