import math

import pytest
import torch
import torch.nn.functional as F

from qi.models.wan22.fastwam_step0_profile import (
    aligned_action_future_profile_from_lse,
    efficient_attention_with_lse,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel test")
def test_fused_step0_profile_matches_reference_and_preserves_attention() -> None:
    torch.manual_seed(7)
    q_cat = torch.randn((1, 326, 3072), device="cuda", dtype=torch.bfloat16)
    k_cat = torch.randn_like(q_cat)
    v_cat = torch.randn_like(q_cat)
    attention_mask = torch.zeros((326, 326), device="cuda", dtype=torch.bool)
    attention_mask[:294, :294] = True
    attention_mask[:98, 98:294] = False
    attention_mask[294:, :] = True
    controller = type("Controller", (), {})()

    output, logsumexp = efficient_attention_with_lse(
        q_cat=q_cat,
        k_cat=k_cat,
        v_cat=v_cat,
        attention_mask=attention_mask,
        num_heads=24,
        controller=controller,
    )
    q = q_cat.view(1, 326, 24, 128).permute(0, 2, 1, 3)
    k = k_cat.view(1, 326, 24, 128).permute(0, 2, 1, 3)
    v = v_cat.view(1, 326, 24, 128).permute(0, 2, 1, 3)
    reference_output = (
        F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        .permute(0, 2, 1, 3)
        .reshape_as(q_cat)
    )
    torch.testing.assert_close(output, reference_output, rtol=0, atol=0)

    q_action = q_cat[:, 294:326].reshape(1, 32, 24, 128).permute(0, 2, 1, 3)
    k_all = k_cat.reshape(1, 326, 24, 128).permute(0, 2, 1, 3)
    logits = torch.matmul(
        q_action.float(), k_all.float().transpose(-1, -2)
    ) / math.sqrt(128)
    probability = torch.softmax(logits, dim=-1)
    future = probability[..., 98:294].reshape(1, 24, 32, 2, 98)
    head_mean = future.mean(dim=1)[0]
    reference_profile = torch.stack(
        [head_mean[:16, 0].mean(dim=0), head_mean[16:, 1].mean(dim=0)]
    )

    partial = torch.empty((2, 7, 6, 16), device="cuda", dtype=torch.float32)
    candidate_profile = torch.empty((2, 98), device="cuda", dtype=torch.float32)
    aligned_action_future_profile_from_lse(
        q_cat=q_cat,
        k_cat=k_cat,
        attention_logsumexp=logsumexp,
        partial_workspace=partial,
        output=candidate_profile,
    )
    torch.testing.assert_close(
        candidate_profile, reference_profile, rtol=1e-5, atol=2e-9
    )
    for latent in range(2):
        assert torch.equal(
            torch.topk(candidate_profile[latent], 31).indices.sort().values,
            torch.topk(reference_profile[latent], 31).indices.sort().values,
        )
