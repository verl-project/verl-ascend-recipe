"""Single unpadded Actor sequence. Compute discrete selections from its own hidden states."""

from types import SimpleNamespace

import torch


@torch.no_grad()
def select(indexer, x, rotary, prompt_tokens=0):
    from vllm_ascend.models.qwen4_exp.lightning_indexer import qsa_select_paged_tokens_lightning_v2
    from vllm_ascend.ops.triton.qwen4_exp.qsa_compressed_cache import try_qsa_compress_groups_norm_rope_store
    from vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope import triton_qsa_rmsnorm_mrope

    t = len(x)
    dev = x.device
    integer = dict(device=dev, dtype=torch.int32)
    assert x.ndim == 2 and x.dtype == rotary.dtype == torch.bfloat16 and rotary.shape == (t, 64)
    assert (
        indexer.token_budget,
        indexer.compress_ratio,
        indexer.index_head_dim,
        indexer.index_n_heads,
        indexer.index_kv_heads,
    ) == (2048, 4, 128, 4, 1)
    from q4_actor_geometry import dense_qsa, sequence

    dense = dense_qsa(dev, t)
    if t <= 2048:
        return dense
    pos, req, cu, _, _ = sequence(dev, t)
    with torch.autocast("npu", enabled=False):
        qk = torch.nn.functional.linear(x, indexer.index_qk_proj.weight.bfloat16())
        q, k = qk.split([512, 128], -1)
        k = k.view(t, 1, 128)
        n_sp = t - 2048
        q_sp = triton_qsa_rmsnorm_mrope(
            q[2048:].view(n_sp, 4, 128).contiguous(),
            indexer.q_layernorm.weight.bfloat16(),
            rotary[2048:].contiguous(),
            indexer.q_layernorm.eps,
            [],
            64,
        )
        # With one full prefill every group is local. The rotary table has already selected the three image axes.
        pages = (t + 511) // 512
        table = torch.arange(pages, **integer).view(1, -1)
        slots = torch.where(pos % 4 == 3, pos // 4, -1).contiguous()
        cache = x.new_zeros((pages, 128, 1, 128))
        scratch = x.new_zeros((1, 4, 1, 128))
        xyz = pos.long().view(t, 1, 1).expand(-1, 1, 3).contiguous()
        ok = try_qsa_compress_groups_norm_rope_store(
            k,
            xyz,
            scratch,
            torch.zeros((1, 1), **integer),
            req,
            cu,
            pos,
            slots,
            4,
            None,
            indexer.k_layernorm.weight.bfloat16(),
            rotary,
            cache,
            indexer.k_layernorm.eps,
        )
        if not ok:
            raise RuntimeError("QSA compression rejected input")
        prompt_rows = min(prompt_tokens, t)
        parts = [dense]
        if prompt_rows > 2048:
            # Preserve the native prefill geometry across the dense and sparse prompt rows.
            prefix_q = triton_qsa_rmsnorm_mrope(
                q[:2048].view(2048, 4, 128).contiguous(),
                indexer.q_layernorm.weight.bfloat16(),
                rotary[:2048].contiguous(),
                indexer.q_layernorm.eps,
                [],
                64,
            )
            query = torch.cat((prefix_q, q_sp[: prompt_rows - 2048]), dim=0)
            prompt_metadata = SimpleNamespace(
                seq_lens=torch.tensor([prompt_rows], **integer),
                query_start_loc=torch.tensor([0, prompt_rows], **integer),
                num_actual_tokens=prompt_rows,
                token_to_req=req[:prompt_rows],
                logical_positions=pos[:prompt_rows],
                block_table=table,
                slot_mapping=slots[:prompt_rows],
            )
            parts.append(
                qsa_select_paged_tokens_lightning_v2(
                    query,
                    cache,
                    prompt_metadata,
                    2048,
                    4,
                )[2048:, :515].contiguous()
            )

        start = max(2048, prompt_rows)
        remaining = t - start
        if remaining:
            # Sampled positions retain the one-query metadata used by inference decode.
            response_metadata = SimpleNamespace(
                seq_lens=torch.arange(start + 1, t + 1, **integer),
                query_start_loc=torch.arange(remaining + 1, **integer),
                num_actual_tokens=remaining,
                token_to_req=torch.arange(remaining, **integer),
                logical_positions=pos[start:].contiguous(),
                block_table=table.expand(remaining, -1).contiguous(),
                slot_mapping=slots[start:].contiguous(),
            )
            parts.append(
                qsa_select_paged_tokens_lightning_v2(
                    q_sp[start - 2048 :],
                    cache,
                    response_metadata,
                    2048,
                    4,
                )[:, :515].contiguous()
            )
        return torch.cat(parts, dim=0).contiguous()
