import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_joint_attention_matches_reference_output_and_score() -> None:
    from qi.models.wan22.fastwam_joint_toca_attention import joint_attention_score

    torch.manual_seed(7)
    seq, heads, head_dim = 19, 4, 32
    q = torch.randn(1, seq, heads * head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    mask = torch.ones(seq, seq, device="cuda", dtype=torch.bool).tril()
    future = torch.tensor([5, 8, 12, 18], device="cuda", dtype=torch.long)

    output, score = joint_attention_score(q, k, v, mask, future, num_heads=heads)
    qh = q.view(1, seq, heads, head_dim).transpose(1, 2)
    kh = k.view(1, seq, heads, head_dim).transpose(1, 2)
    vh = v.view(1, seq, heads, head_dim).transpose(1, 2)
    reference_output = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask)
    reference_output = reference_output.transpose(1, 2).reshape_as(q)
    logits = torch.matmul(qh.float(), kh.float().transpose(-1, -2)) * (head_dim**-0.5)
    probabilities = logits.masked_fill(~mask[None, None], -torch.inf).softmax(dim=-1)
    reference_score = probabilities.index_select(-1, future).mean(dim=(0, 1, 2))

    output_relative_l2 = torch.linalg.vector_norm(output.float() - reference_output.float()) / torch.linalg.vector_norm(
        reference_output.float()
    )
    score_relative_l2 = torch.linalg.vector_norm(score - reference_score) / torch.linalg.vector_norm(reference_score)
    assert output_relative_l2 < 3e-3
    assert score_relative_l2 < 2e-5
