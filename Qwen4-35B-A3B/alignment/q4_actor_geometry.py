"""Reuse immutable actor coordinates on the stream that creates them."""

from functools import lru_cache

import torch


def _key(device):
    return device, torch.npu.current_stream(device).npu_stream


@lru_cache(maxsize=8)
def _dense(device, stream):
    with torch.inference_mode(False), torch.no_grad():
        integer = dict(device=device, dtype=torch.int32)
        p = torch.arange(2048, **integer)
        groups = (p[:, None] + 1) // 4
        cols = torch.arange(512, **integer)[None]
        tail = groups * 4 + torch.arange(3, **integer)[None]
        return torch.cat((torch.where(cols < groups, cols, -1), torch.where(tail <= p[:, None], tail, -1)), dim=1)


def dense_qsa(device, n):
    return _dense(*_key(device))[: min(n, 2048)]


@lru_cache(maxsize=48)
def _sequence(device, stream, n):
    with torch.inference_mode(False), torch.no_grad():
        integer = dict(device=device, dtype=torch.int32)
        p = torch.arange(n, **integer)
        cu = torch.tensor([0, n], **integer)
        table = torch.arange((n + 127) // 128, **integer)[None]
        return p, torch.zeros_like(p), cu, table, torch.ones_like(p)


def sequence(device, n):
    return _sequence(*_key(device), n)


@lru_cache(maxsize=64)
def _packed_lengths(device, stream, rows):
    with torch.inference_mode(False), torch.no_grad():
        offsets = torch.tensor([0, rows], dtype=torch.int64, device=device)
        return offsets, offsets[1:].to(torch.int32)


def packed_lengths(device, rows):
    return _packed_lengths(*_key(device), rows)
