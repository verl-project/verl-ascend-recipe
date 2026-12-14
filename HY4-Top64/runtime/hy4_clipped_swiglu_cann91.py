"""Use the CANN 9.1 ClippedSwiGLU operator through the installed TorchNPU binding."""

import torch
import torch_npu


def _clip(gate_up, limit):
    gate, up = gate_up.chunk(2, dim=-1)
    return torch.cat((gate.clamp(max=limit), up.clamp(min=-limit, max=limit)), dim=-1)


class _ClippedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up, limit):
        ctx.save_for_backward(gate_up)
        ctx.limit = limit
        return torch_npu.npu_clipped_swiglu(
            gate_up.contiguous(), dim=-1, alpha=1.0, limit=limit, bias=0.0, interleaved=False
        )

    @staticmethod
    def backward(ctx, grad_output):
        (gate_up,) = ctx.saved_tensors
        limit = ctx.limit
        gate, up = gate_up.chunk(2, dim=-1)
        grad_gate, grad_up = torch_npu.npu_swiglu_backward(
            grad_output.contiguous(), _clip(gate_up, limit), dim=-1
        ).chunk(2, dim=-1)
        grad_gate = grad_gate.masked_fill(gate > limit, 0)
        grad_up = grad_up.masked_fill((up < -limit) | (up > limit), 0)
        return torch.cat((grad_gate, grad_up), dim=-1), None


def clipped_swiglu_cann91(gate_up, limit):
    if gate_up.numel() == 0:
        gate, up = gate_up.chunk(2, dim=-1)
        return gate * up
    return _ClippedSwiGLU.apply(gate_up, float(limit))


def verify():
    torch.npu.set_device(0)
    torch.manual_seed(21)
    for shape in ((1, 4096), (257, 4096), (0, 4096)):
        values = (torch.randn(shape) * 8).to(torch.bfloat16)
        if values.numel():
            values[0, :3] = torch.tensor([-10, 10, 11], dtype=values.dtype)
        candidate = values.npu().requires_grad_()
        reference = values.npu().requires_grad_()
        fused = clipped_swiglu_cann91(candidate, 10.0)
        separate = torch_npu.npu_swiglu(_clip(reference, 10.0), dim=-1)
        torch.testing.assert_close(fused, separate, atol=1e-3, rtol=0.01)
        fused.float().sum().backward()
        separate.float().sum().backward()
        torch.testing.assert_close(candidate.grad, reference.grad, rtol=0, atol=0)
    print("CANN 9.1 native clipped SwiGLU forward and compatibility backward passed")


if __name__ == "__main__":
    verify()
