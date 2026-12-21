"""Write native HY4 KV rows without data-dependent tensor sizes."""

from vllm.triton_utils import tl, triton


@triton.jit
def _store_rows(slots, source, destination, CACHE_ROWS: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr):
    token = tl.program_id(0)
    slot = tl.load(slots + token).to(tl.int64)
    valid = (slot >= 0) & (slot < CACHE_ROWS)
    safe_slot = tl.where(valid, slot, 0)
    columns = tl.arange(0, TILE)
    row = tl.load(source + token * WIDTH + columns, mask=columns < WIDTH, other=0)
    tl.store(destination + safe_slot * WIDTH + columns, row, mask=valid & (columns < WIDTH))


def store_kv_rows(cache, slots, values):
    """Write valid slots in place and leave padding slots untouched during capture and replay."""
    width = cache.shape[-1]
    rows = values.reshape(-1, width).contiguous()
    cache_rows = cache.view(-1, width)
    if rows.shape[0] != slots.numel() or rows.dtype != cache.dtype:
        raise ValueError("HY4 KV slots, values, or cache dtype do not match")
    if slots.numel():
        _store_rows[(slots.numel(),)](
            slots.contiguous(), rows, cache_rows, cache_rows.shape[0], width, triton.next_power_of_2(width)
        )
