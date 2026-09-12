"""Joint FastWAM attention and ToCa incoming-score reduction.

The inference-only Triton path evaluates QK once.  The same logits feed both
the attention output and the per-future-key incoming probability mass used by
ToCa.  It supports FastWAM's arbitrary two-dimensional boolean attention mask.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _joint_forward(
    Q,
    K,
    V,
    Mask,
    O,
    Logits,
    Lse,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SQ0: tl.constexpr,
    SQ1: tl.constexpr,
    SQ2: tl.constexpr,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SK2: tl.constexpr,
    SV0: tl.constexpr,
    SV1: tl.constexpr,
    SV2: tl.constexpr,
    SM0: tl.constexpr,
    SM1: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    qi = tl.program_id(0) * BM + tl.arange(0, BM)
    head = tl.program_id(1)
    di = tl.arange(0, BD)
    q = tl.load(
        Q + qi[:, None] * SQ0 + head * SQ1 + di[None, :] * SQ2,
        (qi[:, None] < NQ) & (di[None, :] < D),
        other=0,
    )
    row_max = tl.full((BM,), -float("inf"), tl.float32)
    row_sum = tl.full((BM,), 0, tl.float32)
    accumulator = tl.full((BM, BD), 0, tl.float32)
    for block in range(tl.cdiv(NK, BN)):
        ki = block * BN + tl.arange(0, BN)
        k = tl.load(
            K + ki[None, :] * SK0 + head * SK1 + di[:, None] * SK2,
            (ki[None, :] < NK) & (di[:, None] < D),
            other=0,
        )
        logits = tl.dot(q, k).to(tl.float32) * (SCALE * 1.4426950408889634)
        allowed = tl.load(
            Mask + qi[:, None] * SM0 + ki[None, :] * SM1,
            (qi[:, None] < NQ) & (ki[None, :] < NK),
            other=0,
        )
        logits = tl.where((ki[None, :] < NK) & allowed, logits, -float("inf"))
        tl.store(
            Logits + (head * NQ + qi[:, None]) * NK + ki[None, :],
            logits,
            (qi[:, None] < NQ) & (ki[None, :] < NK),
        )
        new_max = tl.maximum(row_max, tl.max(logits, 1))
        alpha = tl.exp2(row_max - new_max)
        probabilities = tl.exp2(logits - new_max[:, None])
        row_sum = row_sum * alpha + tl.sum(probabilities, 1)
        accumulator = accumulator * alpha[:, None]
        v = tl.load(
            V + ki[:, None] * SV0 + head * SV1 + di[None, :] * SV2,
            (ki[:, None] < NK) & (di[None, :] < D),
            other=0,
        )
        accumulator = tl.dot(probabilities.to(v.dtype), v, accumulator)
        row_max = new_max
    accumulator = accumulator / row_sum[:, None]
    tl.store(
        O + (qi[:, None] * H + head) * D + di[None, :],
        accumulator,
        (qi[:, None] < NQ) & (di[None, :] < D),
    )
    tl.store(Lse + head * NQ + qi, row_max + tl.log2(row_sum), qi < NQ)


@triton.jit
def _column_partials(
    Logits,
    Lse,
    Future,
    Partial,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    NF: tl.constexpr,
    NPART: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    fi = tl.program_id(0) * BN + tl.arange(0, BN)
    part = tl.program_id(1)
    head = tl.program_id(2)
    qi = part * BM + tl.arange(0, BM)
    ki = tl.load(Future + fi, fi < NF, other=0)
    lse = tl.load(Lse + head * NQ + qi, qi < NQ, other=0)
    logits = tl.load(
        Logits + (head * NQ + qi[:, None]) * NK + ki[None, :],
        (qi[:, None] < NQ) & (fi[None, :] < NF),
        other=-float("inf"),
    )
    mass = tl.sum(tl.exp2(logits - lse[:, None]), 0)
    tl.store(Partial + (head * NPART + part) * NF + fi, mass, fi < NF)


@triton.jit
def _finish_columns(
    Partial,
    Score,
    NF: tl.constexpr,
    NPART: tl.constexpr,
    H: tl.constexpr,
    NQ: tl.constexpr,
    BR: tl.constexpr,
    BN: tl.constexpr,
):
    fi = tl.program_id(0) * BN + tl.arange(0, BN)
    ri = tl.arange(0, BR)
    values = tl.load(
        Partial + ri[:, None] * NF + fi[None, :],
        (ri[:, None] < H * NPART) & (fi[None, :] < NF),
        other=0,
    )
    tl.store(Score + fi, tl.sum(values, 0) / (H * NQ), fi < NF)


def joint_attention_score(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: torch.Tensor,
    future_positions: torch.Tensor,
    *,
    num_heads: int,
    block_m: int = 32,
    block_n: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return attention output ``[1,S,H*D]`` and FP32 future scores."""
    if q.ndim != 3 or q.shape[0] != 1 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("Joint ToCa attention requires equal [1,S,D] Q/K/V")
    if not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Joint ToCa attention requires CUDA BF16/FP16 inputs")
    if q.shape[-1] % num_heads:
        raise ValueError("Attention width must be divisible by num_heads")
    seq = q.shape[1]
    head_dim = q.shape[-1] // num_heads
    if head_dim not in (32, 64, 128):
        raise ValueError(f"Unsupported attention head dimension {head_dim}")
    if tuple(attention_mask.shape) != (seq, seq):
        raise ValueError("Joint ToCa attention mask must be [S,S]")
    if future_positions.ndim != 1 or future_positions.dtype != torch.long:
        raise ValueError("Future positions must be an int64 vector")
    if future_positions.device != q.device:
        raise ValueError("Future positions must share the Q/K/V device")

    qh = q[0].view(seq, num_heads, head_dim)
    kh = k[0].view(seq, num_heads, head_dim)
    vh = v[0].view(seq, num_heads, head_dim)
    mask = attention_mask.to(device=q.device, dtype=torch.bool)
    logits = torch.empty((num_heads, seq, seq), dtype=torch.float32, device=q.device)
    lse = torch.empty((num_heads, seq), dtype=torch.float32, device=q.device)
    output = torch.empty_like(qh)
    _joint_forward[(triton.cdiv(seq, block_m), num_heads)](
        qh,
        kh,
        vh,
        mask,
        output,
        logits,
        lse,
        seq,
        seq,
        num_heads,
        head_dim,
        *qh.stride(),
        *kh.stride(),
        *vh.stride(),
        *mask.stride(),
        float(head_dim**-0.5),
        block_m,
        block_n,
        triton.next_power_of_2(head_dim),
        num_warps=4,
        num_stages=2,
    )
    num_parts = triton.cdiv(seq, 128)
    partial = torch.empty((num_heads * num_parts, len(future_positions)), dtype=torch.float32, device=q.device)
    score = torch.empty(len(future_positions), dtype=torch.float32, device=q.device)
    _column_partials[(triton.cdiv(len(future_positions), 32), num_parts, num_heads)](
        logits,
        lse,
        future_positions,
        partial,
        seq,
        seq,
        len(future_positions),
        num_parts,
        128,
        32,
        num_warps=4,
    )
    _finish_columns[(triton.cdiv(len(future_positions), 16),)](
        partial,
        score,
        len(future_positions),
        num_parts,
        num_heads,
        seq,
        triton.next_power_of_2(num_heads * num_parts),
        16,
        num_warps=4,
    )
    return output.reshape(1, seq, -1), score
