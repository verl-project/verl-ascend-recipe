"""Activation swap lifetimes across HBM and host memory."""


def schedule_activation(put, prefix, layer, saved, fs, fe, bs, be, memory):
    """Schedule activation residence, or separate transfer and reload intervals."""
    if memory.swap_activation:
        offloaded = fe + 1
        reload_at = max(offloaded, bs - 1 - memory.swap_prefetch * 5)
        put(prefix + ":saved_first", saved, "saved_activation", layer, fs, offloaded, source="activation swap out")
        put(prefix + ":host", saved, "saved_activation", layer, fe, be, "HOST", "swap activation candidate")
        put(prefix + ":saved_reload", saved, "saved_activation", layer, reload_at, be, source="activation swap in")
    else:
        put(prefix + ":saved", saved, "saved_activation", layer, fs, be, source="analytical activation")
