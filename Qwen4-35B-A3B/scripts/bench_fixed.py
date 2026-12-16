"""Run one full TP=4 replica with fixed synthetic prompt tokens and generation lengths."""

import argparse
import hashlib
import json
import os
import random
import struct
import time
from pathlib import Path


def trace(count, width):
    rng = random.Random(24273)
    ids = [[rng.randrange(1000, 30000) for _ in range(width)] for _ in range(count)]
    digest = hashlib.sha256()
    for row in ids:
        digest.update(struct.pack(f"<{width}I", *row))
    return [{"prompt_token_ids": r} for r in ids], digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", default=os.getenv("MODEL_PATH"), required="MODEL_PATH" not in os.environ)
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 40, 64])
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    from vllm import LLM, SamplingParams

    model = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=4,
        distributed_executor_backend="mp",
        seed=42,
        max_model_len=1048576,
        max_num_seqs=256,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.5,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        logprobs_mode="processed_logprobs",
        mm_processor_cache_gb=0,
        skip_mm_profiling=True,
        additional_config={"weight_nz_mode": 0, "rl_config": {"enabled": True}},
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [4, 8, 12, 16, 24, 32, 48, 56, 64],
        },
    )
    for rep in range(args.repeat + 1):
        for count in args.sizes:
            prompts, digest = trace(count, 1024)
            params = SamplingParams(
                temperature=1.0,
                top_k=-1,
                top_p=1.0,
                logprobs=0,
                seed=42,
                ignore_eos=True,
                max_tokens=2048,
                detokenize=False,
            )
            start = time.perf_counter()
            outputs = model.generate(prompts, params, use_tqdm=False)
            elapsed = time.perf_counter() - start
            if len(outputs) != count or any(
                result.prompt_token_ids != p["prompt_token_ids"]
                or not result.finished
                or len(result.outputs[0].token_ids) != 2048
                or len(result.outputs[0].logprobs) != 2048
                for result, p in zip(outputs, prompts, strict=True)
            ):
                raise ValueError("Request count, prompt IDs, output lengths or logprobs changed")
            row = dict(
                warmup=rep == 0,
                repeat=rep,
                requests=count,
                input_length=1024,
                output_length=2048,
                prompt_sha256=digest,
                duration_s=elapsed,
                output_tokens_s=count * 2048 / elapsed,
            )
            with (args.out / "measurements.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            print("FIXED", row, flush=True)


if __name__ == "__main__":
    main()
