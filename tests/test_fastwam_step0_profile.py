import math

import pytest
import torch
import torch.nn.functional as F

from qi.models.wan22.fastwam_step0_profile import (
    ACTION_WEIGHTS,
    aligned_action_future_profile_from_lse,
    efficient_attention_with_lse,
    weighted_aligned_action_future_profile,
)
from qi.models.wan22.fastwam_joint_version1 import FastWAMJointVersion1Controller
from types import SimpleNamespace


def test_action_weights_are_normalized_and_latent_aligned() -> None:
    head_mean = torch.zeros((32, 2, 98))
    # Opposite-latent queries must not leak into the aligned profile.
    head_mean[:16, 1] = 10
    head_mean[16:, 0] = 20
    for action in range(16):
        head_mean[action, 0, action] = 1
        head_mean[16 + action, 1, 32 + action] = 1
    expected_weights = torch.tensor([1.] * 4 + [2.] * 8 + [1.] * 4) / 24
    expected = torch.zeros((2, 98))
    expected[0, :16] = expected_weights
    expected[1, 32:48] = expected_weights
    profile = weighted_aligned_action_future_profile(head_mean)
    torch.testing.assert_close(profile, expected)
    torch.testing.assert_close(profile.sum(-1), torch.ones(2))
    torch.testing.assert_close(torch.tensor(ACTION_WEIGHTS), expected_weights)
    assert profile[0, 4] == 2 * profile[0, 0]
    assert not torch.allclose(profile[0, :16], torch.full((16,), 1 / 16))


def test_action_weighting_preserves_raw_mass_not_spatially_normalized() -> None:
    head_mean = torch.zeros((32, 2, 98))
    head_mean[:16, 0] = 0.001
    head_mean[16:, 1] = 0.002
    profile = weighted_aligned_action_future_profile(head_mean)
    torch.testing.assert_close(profile[0], torch.full((98,), 0.001))
    torch.testing.assert_close(profile[1], torch.full((98,), 0.002))
    torch.testing.assert_close(profile.sum(-1), torch.tensor([0.098, 0.196]))


def test_action_weighting_rejects_wrong_alignment_shape() -> None:
    with pytest.raises(ValueError, match="Expected head-mean"):
        weighted_aligned_action_future_profile(torch.zeros(16, 2, 98))


def test_controller_fallback_uses_weighted_complete_softmax() -> None:
    torch.manual_seed(41)
    q, k, v = [torch.randn(1, 326, 8) for _ in range(3)]
    mask = torch.ones((326, 326), dtype=torch.bool)
    mask[294:, :17] = False
    controller = FastWAMJointVersion1Controller(mot=SimpleNamespace(num_layers=30), num_steps=10)
    controller.current_step = 0
    controller.observe_dense_block(
        layer_index=0, q_cat=q, k_cat=k, v_cat=v,
        attention_mask=mask, num_heads=2,
        expert_order=["video", "action"], seq_lens=[294, 32],
    )
    queries = q[:, 294:].reshape(1, 32, 2, 4).permute(0, 2, 1, 3)
    keys = k.reshape(1, 326, 2, 4).permute(0, 2, 1, 3)
    logits = (queries @ keys.transpose(-1, -2)) / 2
    probs = logits.masked_fill(~mask[294:][None, None], -torch.inf).softmax(-1)
    # Independent oracle: average each group of four, then weight the groups.
    expected = []
    for latent in range(2):
        aligned = probs[0, :, latent * 16:(latent + 1) * 16,
                        98 * (latent + 1):98 * (latent + 2)].mean(0)
        groups = aligned.reshape(4, 4, 98).mean(1)
        expected.append((groups * torch.tensor([1/6, 1/3, 1/3, 1/6])[:, None]).sum(0))
    torch.testing.assert_close(controller._step0_profiles[0], torch.stack(expected))
    assert not controller._fused_step0_profile_used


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
    weights = torch.tensor([1.] * 4 + [2.] * 8 + [1.] * 4, device="cuda") / 24
    reference_profile = torch.stack([
        (head_mean[:16, 0] * weights[:, None]).sum(0),
        (head_mean[16:, 1] * weights[:, None]).sum(0),
    ])
    fallback_controller = FastWAMJointVersion1Controller(
        mot=SimpleNamespace(num_layers=30), num_steps=10
    )
    fallback_controller.current_step = 0
    fallback_controller.observe_dense_block(
        layer_index=0, q_cat=q_cat, k_cat=k_cat, v_cat=v_cat,
        attention_mask=attention_mask, num_heads=24,
        expert_order=["video", "action"], seq_lens=[294, 32],
    )
    torch.testing.assert_close(fallback_controller._step0_profiles[0], reference_profile)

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
    torch.testing.assert_close(
        candidate_profile, fallback_controller._step0_profiles[0], rtol=1e-5, atol=2e-9
    )
    for latent in range(2):
        assert torch.equal(
            torch.topk(candidate_profile[latent], 31).indices.sort().values,
            torch.topk(reference_profile[latent], 31).indices.sort().values,
        )
