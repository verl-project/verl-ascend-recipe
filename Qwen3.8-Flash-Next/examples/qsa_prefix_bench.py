# SPDX-License-Identifier: Apache-2.0
"""Compare row-wise and batched block selection for an uncached, frozen QSA indexer.

Inputs are projected queries [tokens, heads, dim] and compressed keys
[tokens // ratio, dim] after rotary embedding, in FP32. This example assumes
one unpadded causal sequence and one KV head. It is not a packed-sequence or
sliding-window mask builder. Neither the model nor its forward is patched.
"""

import argparse
import math
import statistics
import time

import torch


def _reference_row(q, keys, k):
    scores = (q @ keys.T).relu().sum(0) / math.sqrt(q.shape[-1])
    return scores.topk(k).indices


@torch.no_grad()
def select_blocks(queries, keys, ratio, k, chunk_rows):
    """Select complete blocks. Zero chunk rows requests the row-wise reference.

    Each row contains up to k block IDs, padded with -1. The incomplete
    trailing block is *not* a candidate and must always be kept by attention.
    """
    if ratio < 1 or k < 1 or chunk_rows < 0:
        raise ValueError("ratio and k must be positive; chunk_rows must be non-negative")
    if queries.ndim != 3 or min(queries.shape) < 1:
        raise ValueError("expected non-empty [tokens, heads, dim] queries")
    length, heads, dim = queries.shape
    blocks = length // ratio
    if keys.shape != (blocks, dim) or queries.device != keys.device:
        raise ValueError("expected one key for each complete block on the query device")
    if queries.requires_grad or keys.requires_grad or queries.dtype != torch.float32 or keys.dtype != torch.float32:
        raise ValueError("expected frozen FP32 query and key projections")
    if not torch.isfinite(queries).all() or not torch.isfinite(keys).all():
        raise ValueError("non-finite indexer inputs")

    # Row t sees tokens [0, t]. Before (k+1) complete blocks all fit.
    device = queries.device
    counts = torch.arange(1, length + 1, device=device) // ratio
    ids = torch.arange(k, device=device).expand(length, k)
    selected = torch.where(ids < counts[:, None], ids, -1)
    start = (k + 1) * ratio - 1
    if start >= length:
        return selected, 0
    if not chunk_rows:
        for row in range(start, length):
            selected[row] = _reference_row(queries[row], keys[: (row + 1) // ratio], k)
        return selected, 0

    columns = torch.arange(blocks, device=device)
    fallback = []
    for lo in range(start, length, chunk_rows):
        hi = min(lo + chunk_rows, length)
        # The longest visible prefix of this chunk contains hi // ratio keys.
        n = hi // ratio
        logits = queries[lo:hi].reshape(-1, dim) @ keys[:n].T
        scores = logits.view(hi - lo, heads, n).relu().sum(1) / math.sqrt(dim)
        scores.masked_fill_(columns[:n] >= counts[lo:hi, None], -torch.inf)
        values, indices = scores.topk(k + 1, dim=1)
        selected[lo:hi] = indices[:, :k]
        # A padded topk may choose a different set for tied scores. Re-run
        # close boundaries with the reference shape. This is a heuristic:
        # compare the resulting sets even when no row fell back.
        gap = values[:, k - 1] - values[:, k]
        fallback.append(gap <= 1e-5 * values[:, 0].abs().clamp_min(1))

    rows = torch.cat(fallback).nonzero().flatten().tolist()
    for offset in rows:
        row = start + offset
        selected[row] = _reference_row(queries[row], keys[: (row + 1) // ratio], k)
    return selected, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "npu"], default="cpu")
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--ratio", type=int, default=4)
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--chunk-rows", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.tokens, args.heads, args.dim, args.ratio, args.topk, args.chunk_rows, args.repeats) < 1:
        parser.error("all sizes and repeats must be positive")
    if args.tokens // args.ratio <= args.topk:
        parser.error("no rows require ranking; increase --tokens or reduce --topk")
    if args.device == "npu":
        import torch_npu  # noqa: F401

        sync = torch.npu.synchronize
    else:
        torch.set_num_threads(1)

        def sync():
            pass

    rng = torch.Generator().manual_seed(17)
    q = torch.randn(args.tokens, args.heads, args.dim, generator=rng).to(args.device)
    keys = torch.randn(args.tokens // args.ratio, args.dim, generator=rng).to(args.device)

    def measure(chunk):
        select_blocks(q, keys, args.ratio, args.topk, chunk)
        times = []
        for _ in range(args.repeats):
            sync()
            start = time.perf_counter()
            ids, count = select_blocks(q, keys, args.ratio, args.topk, chunk)
            sync()
            times.append(time.perf_counter() - start)
        return ids.sort(dim=1).values, count, statistics.median(times)

    expected, _, baseline = measure(0)
    actual, count, candidate = measure(args.chunk_rows)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print(f"{args.device} tokens={args.tokens} fallback={count} block sets match")
    print(f"selection only (median): reference={baseline:.6f}s batched={candidate:.6f}s")


if __name__ == "__main__":
    main()
