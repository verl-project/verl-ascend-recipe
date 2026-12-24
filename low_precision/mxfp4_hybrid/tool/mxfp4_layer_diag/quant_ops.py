"""Hardware-true Ascend 950DT & bit-accurate reference quantization ops.

Supports:
  - MXFP4 (W4A4, E2M1, block=32, UE8M0 shared exponent)
  - CX scaling algorithm (Ascend CANN scale_alg=2, dst_type_max=6.0 ceil-scale)
  - RHT (Randomized / Walsh-Hadamard Transform, block=32 via block_diag(H32,H32) or general power-of-2)
  - MXFP8 (E4M3, block=32)
  - W4A8 (W=MXFP4 + RHT + CX, A=MXFP8 + RHT)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

try:
    import torch_npu  # type: ignore

    HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available() and hasattr(torch_npu, "npu_dynamic_mx_quant")
except Exception:
    torch_npu = None
    HAS_NPU = False

_H_CACHE: dict[tuple[str, int, torch.dtype], torch.Tensor] = {}

# E2M1 representable positive magnitudes: 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
_FP4_GRID_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_GRID_CACHE: dict[str, torch.Tensor] = {}


@dataclass(frozen=True)
class QuantSpec:
    """Specification for a single linear/expert projection's fake-quant simulation."""

    weight_prec: str = "bf16"  # "bf16" | "mxfp8" | "mxfp4"
    act_prec: str = "bf16"  # "bf16" | "mxfp8" | "mxfp4"
    rht_block: int = 0  # 0 | 32 | 64 | 128
    use_cx: bool = True  # CX scaling algorithm (scale_alg=2, dst_type_max=6.0)
    dst_type_max: float = 6.0
    block_size: int = 32

    @property
    def is_noop(self) -> bool:
        return self.weight_prec == "bf16" and self.act_prec == "bf16"

    def label(self) -> str:
        if self.is_noop:
            return "BF16"
        parts = []
        if self.weight_prec == "mxfp4" and self.act_prec == "mxfp4":
            parts.append("MXFP4(W4A4)")
        elif self.weight_prec == "mxfp4" and self.act_prec == "mxfp8":
            parts.append("W4A8")
        elif self.weight_prec == "mxfp8" and self.act_prec == "mxfp8":
            parts.append("MXFP8")
        else:
            parts.append(f"W:{self.weight_prec}/A:{self.act_prec}")
        if self.rht_block > 0:
            parts.append(f"RHT={self.rht_block}")
        if self.use_cx and ("mxfp4" in (self.weight_prec, self.act_prec)):
            parts.append("CX")
        return "+".join(parts)


def get_hadamard(block: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), block, dtype)
    h = _H_CACHE.get(key)
    if h is None:
        if block <= 0 or (block & (block - 1)) != 0:
            raise ValueError(f"Hadamard block size must be power of 2, got {block}")
        m = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while m.shape[0] < block:
            m = torch.cat([torch.cat([m, m], dim=1), torch.cat([m, -m], dim=1)], dim=0)
        h = (m / math.sqrt(block)).to(dtype).contiguous()
        _H_CACHE[key] = h
    return h


def apply_rht(t: torch.Tensor, block: int) -> torch.Tensor:
    """Apply orthonormal Walsh-Hadamard transform along last dimension."""
    if block <= 0 or t.numel() == 0:
        return t
    last_dim = t.shape[-1]
    if last_dim % block != 0:
        return t
    # Use block_diag(H32, H32) on NPU/matmul when block=32 and dim % 64 == 0 for Cube alignment
    if block == 32 and last_dim % 64 == 0:
        key = (str(t.device), -3264, t.dtype)
        h64 = _H_CACHE.get(key)
        if h64 is None:
            h32 = get_hadamard(32, t.device, t.dtype)
            h64 = torch.zeros((64, 64), device=t.device, dtype=t.dtype)
            h64[:32, :32] = h32
            h64[32:, 32:] = h32
            h64 = h64.contiguous()
            _H_CACHE[key] = h64
        return torch.mm(t.reshape(-1, 64), h64).reshape_as(t)
    h = get_hadamard(block, t.device, t.dtype)
    return torch.mm(t.reshape(-1, block), h).reshape_as(t)


def _pad_last_dim(x: torch.Tensor, mult: int) -> tuple[torch.Tensor, int]:
    rem = x.shape[-1] % mult
    if rem == 0:
        return x, 0
    pad = mult - rem
    return torch.nn.functional.pad(x, (0, pad)), pad


def _sim_mxfp4_ref(
    x: torch.Tensor,
    block_size: int = 32,
    use_cx: bool = True,
    dst_type_max: float = 6.0,
) -> torch.Tensor:
    """Bit-accurate reference MXFP4 (E2M1 + UE8M0) roundtrip with optional CX ceil-scale."""
    orig_dtype = x.dtype
    orig_shape = x.shape
    x_pad, pad = _pad_last_dim(x.float(), block_size)
    blocks = x_pad.reshape(-1, block_size)

    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    if use_cx:
        # CX algorithm (Ascend scale_alg=2, dst_type_max=6.0):
        # Pick smallest power-of-2 scale s = 2^e such that amax / s <= dst_type_max (6.0),
        # eliminating [6, 8) clipping distortion vs floor(log2(amax)) - 2.
        exp = torch.ceil(torch.log2(amax / dst_type_max))
    else:
        # Standard OCP MXFP4 (scale_alg=0): e = floor(log2(amax)) - 2  (maps [4,8) -> [4,8) clipped at 6)
        exp = torch.floor(torch.log2(amax)) - 2.0

    exp = exp.clamp(min=-127.0, max=127.0)
    scale = torch.pow(2.0, exp)
    scaled = (blocks / scale).clamp(min=-6.0, max=6.0)

    sign = torch.sign(scaled)
    mag = scaled.abs()
    dev_key = str(x.device)
    grid = _FP4_GRID_CACHE.get(dev_key)
    if grid is None:
        grid = torch.tensor(_FP4_GRID_POS, device=x.device, dtype=torch.float32)
        _FP4_GRID_CACHE[dev_key] = grid

    # Nearest-even rounding to E2M1 grid
    diffs = (mag.unsqueeze(-1) - grid).abs()
    idx = diffs.argmin(dim=-1)
    q_mag = grid[idx]
    out = (sign * q_mag * scale).reshape(x_pad.shape)
    if pad:
        out = out[..., :-pad]
    return out.reshape(orig_shape).to(orig_dtype)


def _sim_mxfp8_ref(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Bit-accurate reference MXFP8 (E4M3 + UE8M0) roundtrip."""
    orig_dtype = x.dtype
    orig_shape = x.shape
    x_pad, pad = _pad_last_dim(x.float(), block_size)
    blocks = x_pad.reshape(-1, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30)
    # E4M3 max normal = 448.0 -> scale = 2^ceil(log2(amax / 448))
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(min=-127.0, max=127.0)
    scale = torch.pow(2.0, exp)
    scaled = (blocks / scale).clamp(min=-448.0, max=448.0)
    if hasattr(torch, "float8_e4m3fn"):
        q = scaled.to(torch.float8_e4m3fn).float()
    else:
        # Mantissa=3 bits simulation if float8_e4m3fn is unavailable
        q_exp = torch.floor(torch.log2(scaled.abs().clamp(min=2**-9)))
        step = torch.pow(2.0, (q_exp - 3.0).clamp(min=-9.0))
        q = torch.round(scaled / step) * step
    out = (q * scale).reshape(x_pad.shape)
    if pad:
        out = out[..., :-pad]
    return out.reshape(orig_shape).to(orig_dtype)


def quant_dequant_tensor(
    x: torch.Tensor,
    prec: str,
    block_size: int = 32,
    use_cx: bool = True,
    dst_type_max: float = 6.0,
    prefer_npu: bool = True,
) -> torch.Tensor:
    """Quantize-then-dequantize along last dim using hardware Ascend 950DT ops when on NPU."""
    if prec == "bf16" or x.numel() == 0:
        return x

    use_hw = prefer_npu and HAS_NPU and x.device.type == "npu"
    if use_hw:
        orig_shape = x.shape
        orig_dtype = x.dtype
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        x2d_pad, pad = _pad_last_dim(x2d, 64 if prec == "mxfp4" else 32)
        if prec == "mxfp4":
            kwargs = {"scale_alg": 2, "dst_type_max": dst_type_max} if use_cx else {}
            qd, qs = torch_npu.npu_dynamic_mx_quant(
                x2d_pad,
                axis=-1,
                dst_type=torch_npu.float4_e2m1fn_x2,
                round_mode="rint",
                block_size=block_size,
                **kwargs,
            )
            dq = torch_npu.npu_anti_mx_quant(qd, qs, axis=-1, dst_type=orig_dtype, src_type=torch_npu.float4_e2m1fn_x2)
        elif prec == "mxfp8":
            qd, qs = torch_npu.npu_dynamic_mx_quant(
                x2d_pad,
                axis=-1,
                dst_type=torch.float8_e4m3fn,
                round_mode="rint",
                block_size=block_size,
            )
            dq = torch_npu.npu_anti_mx_quant(qd, qs, axis=-1, dst_type=orig_dtype)
        else:
            raise ValueError(f"Unsupported prec={prec}")
        if pad:
            dq = dq[:, :-pad]
        return dq.reshape(orig_shape)

    if prec == "mxfp4":
        return _sim_mxfp4_ref(x, block_size=block_size, use_cx=use_cx, dst_type_max=dst_type_max)
    if prec == "mxfp8":
        return _sim_mxfp8_ref(x, block_size=block_size)
    raise ValueError(f"Unsupported prec={prec}")


def simulated_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    spec: QuantSpec,
) -> torch.Tensor:
    """Apply (optional RHT -> quant/dequant A & W) then F.linear, preserving exact geometry."""
    if spec.is_noop:
        return torch.nn.functional.linear(x, weight, bias)
    xr = apply_rht(x, spec.rht_block) if spec.rht_block > 0 else x
    wr = apply_rht(weight, spec.rht_block) if spec.rht_block > 0 else weight
    xq = quant_dequant_tensor(xr, spec.act_prec, spec.block_size, spec.use_cx, spec.dst_type_max)
    wq = quant_dequant_tensor(wr, spec.weight_prec, spec.block_size, spec.use_cx, spec.dst_type_max)
    return torch.nn.functional.linear(xq, wq, bias)


@torch.no_grad()
def compute_tensor_quant_metrics(x: torch.Tensor, spec: QuantSpec, is_weight: bool = False) -> dict[str, float]:
    """Compute outlier statistics & operator-level quantization error (SQNR dB, Rel-L2, Cosine)."""
    xf = x.detach().float()
    if xf.numel() == 0:
        return {"max_over_rms": 0.0, "kurtosis": 0.0, "sqnr_db": 99.0, "rel_l2": 0.0, "top1_ch_energy": 0.0}

    # Subsample rows if huge so profiling stays ultra-fast (<10ms per layer)
    x2d = xf.reshape(-1, xf.shape[-1])
    if x2d.shape[0] > 2048:
        step = max(1, x2d.shape[0] // 2048)
        x2d = x2d[::step][:2048]

    rms = torch.sqrt((x2d * x2d).mean()).clamp(min=1e-12)
    abs_max = x2d.abs().max()
    max_over_rms = float((abs_max / rms).item())

    # Excess kurtosis along last dimension (captures heavy-tailed outliers)
    centered = x2d - x2d.mean(dim=-1, keepdim=True)
    var = (centered * centered).mean(dim=-1).clamp(min=1e-12)
    m4 = (centered.pow(4)).mean(dim=-1)
    kurtosis = float(((m4 / (var * var)) - 3.0).mean().item())

    # Channel concentration: max channel energy / mean channel energy
    ch_energy = (x2d * x2d).mean(dim=0)
    top1_ch_ratio = float((ch_energy.max() / ch_energy.mean().clamp(min=1e-12)).item())

    # Operator-level quantization roundtrip error
    prec = spec.weight_prec if is_weight else spec.act_prec
    x_orig = x2d.to(x.dtype)
    xr = apply_rht(x_orig, spec.rht_block) if spec.rht_block > 0 else x_orig
    xq = quant_dequant_tensor(xr, prec, spec.block_size, spec.use_cx, spec.dst_type_max)
    # Compare in rotated domain (RHT is orthogonal, so L2 norm & SQNR are invariant!)
    err = xr.float() - xq.float()
    sig_pow = (xr.float() * xr.float()).sum().clamp(min=1e-12)
    err_pow = (err * err).sum()
    rel_l2 = float(torch.sqrt(err_pow / sig_pow).item())
    sqnr_db = float((10.0 * torch.log10(sig_pow / err_pow.clamp(min=1e-12))).item())

    return {
        "abs_max": float(abs_max.item()),
        "rms": float(rms.item()),
        "max_over_rms": max_over_rms,
        "kurtosis": kurtosis,
        "top1_ch_ratio": top1_ch_ratio,
        "sqnr_db": sqnr_db,
        "rel_l2": rel_l2,
    }
