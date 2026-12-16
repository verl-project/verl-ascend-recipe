import torch
import torch.nn.functional as F


class Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, idx, prompt_prefix=0):
        from q4_order22 import _ordered_qsa_gbsa

        ctx.save_for_backward(q, k, v, idx)
        dev = q.device
        t = len(q)
        pages = (t + 127) // 128
        from q4_actor_geometry import sequence

        pos, zeros, cu, table, _ = sequence(dev, t)
        lens = cu[1:]

        def pad(z):
            return F.pad(z, (0, 0, 0, pages * 128 - t)).view(pages, 128, 1, 256)

        kc = pad(k)
        vc = pad(v)
        out = torch.empty_like(q)
        with torch.autocast("npu", enabled=False):
            grouped_prefix = min(t, 2048)
            if grouped_prefix >= 256:
                from q4_actor_geometry import packed_lengths
                from q4_gbsa import qsa_gbsa_attention

                offsets, ends = packed_lengths(dev, grouped_prefix)
                qsa_gbsa_attention(
                    q[:grouped_prefix],
                    kc,
                    vc,
                    idx[:grouped_prefix],
                    table[:, : (grouped_prefix + 127) // 128],
                    zeros[:grouped_prefix],
                    pos[:grouped_prefix],
                    ends,
                    out[:grouped_prefix],
                    query_start_loc=offsets,
                    max_query_len=grouped_prefix,
                    packed_stable=True,
                )
            else:
                _ordered_qsa_gbsa(
                    q[:grouped_prefix],
                    kc,
                    vc,
                    idx[:grouped_prefix],
                    table,
                    zeros[:grouped_prefix],
                    pos[:grouped_prefix],
                    lens,
                    out[:grouped_prefix],
                )
            from q4_prompt_qsa import MAX_CANONICAL_TOKENS

            prompt_end = max(grouped_prefix, min(t, prompt_prefix, MAX_CANONICAL_TOKENS))
            if prompt_end > grouped_prefix:
                from q4_prompt_qsa import prompt_qsa

                rows = slice(grouped_prefix, prompt_end)
                prompt_qsa(q[rows], kc, vc, idx[rows], table, grouped_prefix, out[rows])
            grouped_prefix = prompt_end
            if t > grouped_prefix:
                from q4_sparse_attention import sparse_rows

                if t - grouped_prefix >= 256:
                    from q4_actor_geometry import packed_lengths
                    from q4_logical_sparse import logical

                    offsets, _ = packed_lengths(dev, t - grouped_prefix)
                    logical(
                        q[grouped_prefix:],
                        kc,
                        vc,
                        idx[grouped_prefix:],
                        table,
                        zeros[grouped_prefix:],
                        pos[grouped_prefix:],
                        lens,
                        out[grouped_prefix:],
                        cu=offsets,
                        max_query=t - grouped_prefix,
                    )
                else:
                    sparse_rows(
                        q[grouped_prefix:],
                        kc,
                        vc,
                        idx[grouped_prefix:],
                        table,
                        zeros[grouped_prefix:],
                        pos[grouped_prefix:],
                        lens,
                        out[grouped_prefix:],
                    )
        return out

    @staticmethod
    def backward(ctx, dy):
        from q4_sparse_backward import backward

        grads = backward(*ctx.saved_tensors, dy)
        return (*grads, None) if len(ctx.needs_input_grad) == 5 else grads
