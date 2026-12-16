"""Compare the convolution used only for the GDN backward recomputation."""

import json
import statistics
import time

import torch
import torch.nn.functional as F
import torch_npu
from fsdp_turbo.ops.causal_conv1d import causal_conv1d


def old(x, weight):
    padded = F.pad(x.t().unsqueeze(0), (len(weight) - 1, 0))
    conv = F.conv1d(padded, weight.t().unsqueeze(1), groups=x.size(1)).squeeze(0).t()
    return F.silu(conv.float()).to(x.dtype)


def new(x, weight):
    value, _ = causal_conv1d(x.unsqueeze(0), weight, activation="silu", head_num=64, implementation="ascendc")
    return value.squeeze(0)


def compare(n):
    x = torch.randn(n, 8192, device="npu", dtype=torch.bfloat16).requires_grad_()
    w = (0.1 * torch.randn(4, 8192, device="npu", dtype=torch.bfloat16)).requires_grad_()
    grad = torch.randn_like(x)

    def run(fn):
        y = fn(x, w)
        return y.detach(), *torch.autograd.grad(y, (x, w), grad)

    a, b = run(old), run(new)
    record = {"tokens": n}
    for tag, aa, bb in zip(("out", "dx", "dw"), a, b, strict=True):
        a32, b32 = aa.cpu().float().flatten(), bb.cpu().float().flatten()
        assert torch.isfinite(b32).all() and a32.numel() == b32.numel()
        relative_l2 = float(torch.linalg.vector_norm(a32 - b32) / torch.linalg.vector_norm(a32))
        record[tag] = dict(relative_l2=relative_l2, cosine=float(F.cosine_similarity(a32, b32, dim=0)))
    samples = {"old": [], "new": []}
    for i in range(6):
        order = (old, new) if i % 2 == 0 else (new, old)
        for fn in order:
            torch.npu.synchronize()
            start = time.perf_counter()
            run(fn)
            torch.npu.synchronize()
            samples[fn.__name__].append(1000 * (time.perf_counter() - start))
    record["ms"] = samples
    print(json.dumps(record), flush=True)
    return all(record[k]["relative_l2"] < 0.02 and record[k]["cosine"] > 0.999 for k in ("out", "dx", "dw")) and (
        statistics.median(samples["new"]) < statistics.median(samples["old"])
    )


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch_npu.npu.set_deterministic_level(3)
    torch.manual_seed(42)
    checks = [compare(length) for length in (513, 2203)]
    if not all(checks):
        raise SystemExit(1)
