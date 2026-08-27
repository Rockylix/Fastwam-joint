import math

import torch

from qi.models.wan22.action_future_attention_capture import compute_action_future_statistics


def test_complete_softmax_then_future_selection_and_spatial_mass() -> None:
    torch.manual_seed(7)
    heads = 2
    head_dim = 4
    grid = (3, 2, 2)
    video_len = math.prod(grid)
    action_len = 3
    total = video_len + action_len
    q = torch.randn(1, total, heads * head_dim)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    mask = torch.zeros(total, total, dtype=torch.bool)
    mask[:video_len, :video_len] = True
    mask[video_len:, :] = True

    qh = q.reshape(1, total, heads, head_dim).permute(0, 2, 1, 3)
    kh = k.reshape(1, total, heads, head_dim).permute(0, 2, 1, 3)
    vh = v.reshape(1, total, heads, head_dim).permute(0, 2, 1, 3)
    logits = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(head_dim)
    logits = logits.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    probability = torch.softmax(logits, dim=-1)
    output = torch.matmul(probability, vh).permute(0, 2, 1, 3).reshape(1, total, heads * head_dim)

    score, mass, validation = compute_action_future_statistics(
        q_cat=q,
        k_cat=k,
        v_cat=v,
        mixed_output=output,
        attention_mask=mask,
        num_heads=heads,
        expert_order=["video", "action"],
        seq_lens=[video_len, action_len],
        grid_size=grid,
    )

    expected = probability[:, :, video_len:, 4:video_len].reshape(1, heads, action_len, 2, 2, 2)
    torch.testing.assert_close(score, expected.mean(dim=1)[0].cpu())
    torch.testing.assert_close(mass, expected.sum(dim=(-1, -2))[0].cpu())
    spatial = score / score.sum(dim=(-1, -2), keepdim=True)
    torch.testing.assert_close(spatial.sum(dim=(-1, -2)), torch.ones(action_len, 2))
    assert validation["probability_sum_error_max"] < 1e-6
    assert validation["score_mass_consistency_error_max"] < 1e-6
    assert validation["actual_output_relative_l2"] < 1e-6
