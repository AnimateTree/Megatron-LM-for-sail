# Adapter from the Megatron QSA block selection to the vendored miles Triton kernel.
#
# The kernel (``block_sparse_attention.py``) is vendored from radixark/miles and
# needs no Blackwell/CuTe support, so it is the PPU path for QSA sparse attention.
"""QSA sparse attention on the vendored miles Triton kernel (PPU compatible)."""

import torch

from .block_sparse_attention import qsa_block_sparse_attention


def miles_qsa_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    selection,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    scale: float,
    block_size: int,
) -> torch.Tensor:
    """Attention over the selected blocks of ``q``/``k``/``v``.

    ``q``/``k``/``v`` are ``[b, s, h, d]`` with ``b == 1`` (the training path uses
    MBS 1). ``block_indices`` are the global attention-block ids ``[b, s, k+1]``
    (own block first); ``block_counts`` marks their valid prefix.

    The kernel indexes a key token by ``blk_base + (token - tok_base) // block_size``:
    ``tok_base`` is the document's first token and ``blk_base`` its first global
    attention block, both carried per query token by the selection. ``lo``/``hi`` are
    the inclusive key token range (document start .. query token), which removes the
    tokens of the query's own block that the block bitmap alone would expose.
    """
    b, s, hq, d = q.shape
    if b != 1:
        raise NotImplementedError("the miles QSA kernel serves one sequence; got batch %d" % b)
    t = s
    q_f = q.reshape(t, hq, d).contiguous()
    k_f = k.reshape(t, k.shape[2], d).contiguous()
    v_f = v.reshape(t, v.shape[2], d).contiguous()

    ids = block_indices.reshape(t, -1).to(torch.long)
    counts = block_counts.reshape(t).to(torch.long)
    valid = torch.arange(ids.shape[1], device=ids.device)[None, :] < counts[:, None]
    rows = torch.arange(t, device=ids.device)[:, None].expand_as(ids)

    num_blocks = selection.attn_block_bases.numel()
    sel = torch.zeros(t, num_blocks, dtype=torch.uint8, device=ids.device)
    sel[rows[valid], ids[valid]] = 1

    # BSHD leaves token_offsets unset; its single document starts at token 0.
    if selection.token_offsets is None:
        tok_base = torch.zeros(t, dtype=torch.int32, device=ids.device)
    else:
        tok_base = selection.token_offsets.reshape(t).to(torch.int32)
    if selection.attn_block_offsets is None:
        attn_base = torch.zeros(t, dtype=torch.int32, device=ids.device)
    else:
        attn_base = selection.attn_block_offsets.reshape(t).to(torch.int32)
    hi = torch.arange(t, device=ids.device, dtype=torch.int32)
    block_first = selection.attn_block_bases.to(torch.int32)
    block_last = (selection.attn_block_ends.to(torch.int64) - 1).to(torch.int32)

    out = qsa_block_sparse_attention(
        q_f,
        k_f,
        v_f,
        sel,
        tok_base,
        hi,
        attn_base,
        tok_base,
        block_first,
        block_last,
        scale,
        block_size,
    )
    return out.view(b, s, hq, d)
