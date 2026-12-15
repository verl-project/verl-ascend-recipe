"""Token-budgeted continuous batching with a block-addressed prefix trie."""

from collections import OrderedDict, deque
from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Request:
    prompt: int
    context: int
    turns: tuple[tuple[int, int, int], ...]  # generated tokens, tool tokens, tool wait ticks

    @property
    def length(self):
        return self.context + sum(response + tool for response, tool, _ in self.turns)

    @property
    def generated(self):
        return sum(response for response, _, _ in self.turns)


def requests(workload):
    responses = workload.response_lengths or (workload.response_tokens,)
    profiles = workload.trajectory_profiles
    return [
        Request(
            i // workload.responses_per_prompt,
            workload.prompt_tokens,
            tuple(tuple(turn) for turn in profiles[i % len(profiles)])
            if profiles
            else ((responses[i % len(responses)], 0, 0),),
        )
        for i in range(workload.prompts * workload.responses_per_prompt)
    ]


@dataclass(frozen=True)
class BatchUsage:
    blocks: int
    window_blocks: tuple[int, ...]
    sequences: int
    tokens: int


@dataclass
class Active:
    phases: deque
    path: tuple
    position: int = 0


def simulate_requests(assigned, rollout, prefix_paths):
    """Return per-component peaks, cache occupancy over time and batch duration.

    Each prefix node is keyed by its parent and its block identity. Inactive nodes
    are retained under an LRU limit; nodes held by a live request cannot be evicted.
    Waiting tool calls keep their existing KV but free an execution slot.
    """
    r = rollout
    pending = deque(enumerate(assigned))
    active = {}
    cached = OrderedDict()
    node_ids = {}
    tick = token_peak = sequence_peak = block_peak = shared_peak = hits = 0
    prefill_peak = decode_peak = 0
    window_peaks = {window: 0 for window in r.model.attention_layers if window.kind == "swa"}
    curve = []

    while pending or active:
        busy = sum(item.phases[0][0] != "wait" for item in active.values())
        while pending and busy < r.max_num_seqs:
            identifier, request = pending.popleft()
            path = []
            if r.prefix_sharing:
                parent = 0
                full = request.context // r.block_size
                configured = prefix_paths[request.prompt] if prefix_paths else ()
                for block in range(full):
                    identity = (
                        ("prefix", configured[block]) if block < len(configured) else ("prompt", request.prompt, block)
                    )
                    key = (parent, identity)
                    parent = node_ids.setdefault(key, len(node_ids) + 1)
                    path.append(parent)
            matched = 0
            for node in path:
                if node not in cached:
                    break
                cached.move_to_end(node)
                matched += 1
            hits += matched * r.block_size
            phases = deque([["prefill", request.context - matched * r.block_size]])
            for response, tool, wait in request.turns:
                phases.extend((["decode", response], ["wait", wait], ["prefill", tool]))
            active[identifier] = Active(
                deque(phase for phase in phases if phase[1]), tuple(path), matched * r.block_size
            )
            busy += 1

        # Decode first, then batch as many prefills as the remaining token budget allows.
        prefill = decode = 0
        for phase in ("decode", "prefill"):
            slots = r.max_num_seqs - decode
            budget = r.max_num_batched_tokens - prefill - decode
            for item in active.values():
                if not slots or not budget:
                    break
                if not item.phases or item.phases[0][0] != phase:
                    continue
                remaining = item.phases[0][1]
                if phase == "prefill" and not r.prefill_chunk_tokens and remaining > budget:
                    if remaining > r.max_num_batched_tokens:
                        raise ValueError("prefill exceeds token budget; enable chunked prefill")
                    continue
                count = min(remaining, budget, 1 if phase == "decode" else r.prefill_chunk_tokens or budget)
                item.position += count
                item.phases[0][1] -= count
                budget -= count
                slots -= 1
                if phase == "decode":
                    decode += count
                else:
                    prefill += count

        referenced = set()
        private = 0
        windows = {spec: set() for spec in window_peaks}
        for identifier, item in active.items():
            shared = item.path[: item.position // r.block_size]
            referenced.update(shared)
            length = item.position + (
                r.speculative_extra_tokens if item.phases and item.phases[0][0] == "decode" else 0
            )
            end = ceil(length / r.block_size)
            private += max(0, end - len(shared))
            for spec, pages in windows.items():
                first = max(0, length - spec.window) // r.block_size
                pages.update(shared[first:end])
                pages.update((identifier, block) for block in range(max(first, len(shared)), end))
            for node in reversed(shared):
                cached[node] = None
                cached.move_to_end(node)

        retained = 0
        for node in reversed(tuple(cached)):
            if node in referenced:
                continue
            if retained < r.prefix_cache_blocks:
                retained += 1
            else:
                del cached[node]
        # An evicted ancestor invalidates descendants for future prefix lookup.
        block_peak = max(block_peak, private + len(cached))
        shared_peak = max(shared_peak, len(referenced))
        for spec, pages in windows.items():
            window_peaks[spec] = max(window_peaks[spec], len(pages) + retained)
        usage = BatchUsage(
            private + len(cached),
            tuple(len(pages) + retained for pages in windows.values()),
            len(active),
            prefill + decode,
        )
        if not curve or usage != curve[-1][1]:
            curve.append((tick, usage))
        sequence_peak = max(sequence_peak, len(active))
        token_peak = max(token_peak, prefill + decode)
        prefill_peak = max(prefill_peak, prefill)
        decode_peak = max(decode_peak, decode)

        for identifier, item in tuple(active.items()):
            if item.phases and item.phases[0][0] == "wait":
                item.phases[0][1] -= 1
            if item.phases and item.phases[0][1] == 0:
                item.phases.popleft()
            if not item.phases:
                del active[identifier]

        tick += 1

    return (
        {
            "ticks": tick,
            "blocks": block_peak,
            "shared_prompt_blocks": shared_peak,
            "active_sequences": sequence_peak,
            "prefill_tokens": prefill_peak,
            "decode_tokens": decode_peak,
            "batched_tokens": token_peak,
            "prefix_hit_tokens": hits,
        },
        window_peaks,
        curve,
    )
