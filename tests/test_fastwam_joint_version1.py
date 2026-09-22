from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from qi.models.wan22.fastwam_joint_version1 import (
    FastWAMJointVersion1Controller,
    build_fastwam_joint_version1_plan,
)
from qi.models.wan22.mot import MoT
from qi.models.wan22.fastwam_sparse_graph import FastWAMSparseGraphManager


def _profiles() -> torch.Tensor:
    raw = torch.full((30, 2, 98), 1e-5, dtype=torch.float32)
    for block in range(30):
        scale = float(block + 1)
        raw[block, 0, block % 98] = scale
        raw[block, 1, (block + 37) % 98] = scale * 0.9
    return raw


def test_global_b0_b29_plan_selects_top6_and_fixed_k56() -> None:
    plan = build_fastwam_joint_version1_plan(_profiles())

    assert plan.selected_blocks_ranked.tolist() == [29, 28, 27, 26, 25, 24]
    assert plan.core_masks.sum(dim=-1).tolist() == [19, 19]
    assert int(plan.stable_mask.sum()) == 37
    assert plan.fixed_masks.sum(dim=-1).tolist() == [56, 56]
    assert not bool((plan.core_masks & plan.stable_mask.unsqueeze(0)).any())
    torch.testing.assert_close(
        plan.spatial_profiles.sum(dim=-1),
        torch.ones((30, 2), dtype=torch.float32),
    )


def test_summary_records_action_weighting_and_k56_budget() -> None:
    controller = FastWAMJointVersion1Controller(mot=SimpleNamespace(num_layers=30), num_steps=10)
    controller.plan = build_fastwam_joint_version1_plan(_profiles())
    summary = controller.summary()
    assert summary["schema_version"] == 3
    assert summary["action_weighting"] == "aligned16-group4-middle2x"
    assert summary["strategy_version"].endswith("-aligned16-group4-middle2x")
    assert summary["action_weights_per_future"] == [1/24] * 4 + [1/12] * 8 + [1/24] * 4
    assert sum(summary["action_weights_per_future"]) == pytest.approx(1)
    assert summary["fixed_tokens_per_future"] == 56
    assert summary["profile_blocks"] == list(range(30))
    assert summary["action_alignment"] == {"L1": [0, 16], "L2": [16, 32]}


def test_stable12_sparse_pack_is_q94_kv192_and_restores_full_video_hidden() -> None:
    mot = SimpleNamespace(num_layers=30)
    controller = FastWAMJointVersion1Controller(mot=mot, num_steps=10, stable_token_count=12)
    controller.plan = build_fastwam_joint_version1_plan(_profiles(), stable_token_count=12)
    controller._prepare_sparse_workspace()
    controller.current_step = 1
    controller.video_grid = (3, 7, 14)

    video = torch.arange(294 * 4, dtype=torch.float32).reshape(1, 294, 4)
    action = torch.arange(32 * 4, dtype=torch.float32).reshape(1, 32, 4)
    full_mask = torch.zeros((326, 326), dtype=torch.bool)
    full_mask[:294, :294] = True
    full_mask[:98, 98:294] = False
    full_mask[294:, :] = True
    embeds, mask, freqs, context, t_mod = controller.prepare_mot_inputs(
        embeds_all={"video": video, "action": action},
        attention_mask=full_mask,
        freqs_all={"video": torch.zeros((294, 1, 2)), "action": torch.zeros((32, 1, 2))},
        context_all={
            "video": {"context": torch.zeros((1, 5, 4)), "mask": torch.ones((1, 294, 5), dtype=torch.bool)},
            "action": {"context": torch.zeros((1, 5, 4)), "mask": torch.ones((1, 32, 5), dtype=torch.bool)},
        },
        t_mod_all={"video": torch.zeros((1, 294, 6, 4)), "action": torch.zeros((1, 6, 4))},
        expert_order=["video", "action"],
    )

    assert embeds["video"].shape == (1, 62, 4)
    assert embeds["action"].shape == (1, 32, 4)
    assert mask.shape == (94, 192)
    assert bool(mask[:62, :160].all())
    assert not bool(mask[:62, 160:].any())
    assert bool(mask[62:, :].all())
    assert freqs["video"].shape[0] == 62
    assert context["video"]["mask"].shape[1] == 62
    assert t_mod["video"].shape[1] == 62

    sparse_video = embeds["video"] + 1000
    restored = controller.complete_mot_forward({"video": sparse_video, "action": action})["video"]
    assert restored.shape == video.shape
    keep = controller._video_keep_positions
    assert keep is None  # restoration clears request-local packed indexes
    changed = (restored != video).any(dim=-1)[0]
    assert int(changed.sum()) == 62


def test_sparse_attention_prepends_step0_condition_kv() -> None:
    mot = SimpleNamespace(num_layers=30)
    controller = FastWAMJointVersion1Controller(mot=mot, num_steps=10)
    controller.current_step = 1
    condition_k = torch.randn((1, 98, 8))
    condition_v = torch.randn((1, 98, 8))
    controller._condition_kv_by_block[3] = (condition_k, condition_v)
    sparse_k = torch.randn((1, 120, 8))
    sparse_v = torch.randn((1, 120, 8))

    k, v = controller.prepend_condition_kv(layer_index=3, k_cat=sparse_k, v_cat=sparse_v)

    assert k.shape == (1, 218, 8)
    assert v.shape == (1, 218, 8)
    torch.testing.assert_close(k[:, :98], condition_k)
    torch.testing.assert_close(v[:, :98], condition_v)
    torch.testing.assert_close(k[:, 98:], sparse_k)
    torch.testing.assert_close(v[:, 98:], sparse_v)


def test_step0_cross_attention_kv_is_reused_without_reprojection() -> None:
    class ForbiddenProjection(nn.Module):
        def forward(self, _x):
            raise AssertionError("captured Step0 cross-attention K/V must not be recomputed")

    experts = {}
    for name in ("video", "action"):
        blocks = []
        for _ in range(30):
            cross_attn = SimpleNamespace(
                k=ForbiddenProjection(),
                v=ForbiddenProjection(),
                norm_k=ForbiddenProjection(),
            )
            blocks.append(SimpleNamespace(cross_attn=cross_attn))
        experts[name] = SimpleNamespace(
            video_attention_mask_mode="first_frame_causal" if name == "video" else None,
            blocks=blocks,
        )

    mot = SimpleNamespace(num_layers=30, mixtures=experts)
    controller = FastWAMJointVersion1Controller(mot=mot, num_steps=10)
    controller.current_step = 0
    controller._step0_context_all = {
        name: {"context": torch.zeros((1, 5, 8))}
        for name in ("video", "action")
    }
    expected = {}
    for layer in range(30):
        expected[layer] = {}
        for name in ("video", "action"):
            k = torch.randn((1, 5, 8))
            v = torch.randn((1, 5, 8))
            controller.capture_step0_cross_attention_kv(
                layer_index=layer,
                expert_name=name,
                k=k,
                v=v,
            )
            expected[layer][name] = (k, v)

    controller._prepare_cross_attention_kv_cache()

    cached = controller.cross_attention_kv_by_block()
    assert controller._cross_attention_kv_reused_from_step0
    for layer in range(30):
        for name in ("video", "action"):
            assert cached[layer][name][0].data_ptr() == expected[layer][name][0].data_ptr()
            assert cached[layer][name][1].data_ptr() == expected[layer][name][1].data_ptr()


def test_version1_fused_qkv_uses_one_shared_weight_storage() -> None:
    class SelfAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(8, 12)
            self.k = nn.Linear(8, 12)
            self.v = nn.Linear(8, 12)

    self_attn = SelfAttention().eval()
    x = torch.randn((2, 5, 8))
    reference = torch.cat((self_attn.q(x), self_attn.k(x), self_attn.v(x)), dim=-1)

    assert MoT._prepare_version1_fused_qkv(self_attn)
    fused = torch.nn.functional.linear(
        x,
        self_attn._version1_fused_qkv_weight,
        self_attn._version1_fused_qkv_bias,
    )

    torch.testing.assert_close(fused, reference)
    storage_ptr = self_attn._version1_fused_qkv_weight.untyped_storage().data_ptr()
    assert self_attn.q.weight.untyped_storage().data_ptr() == storage_ptr
    assert self_attn.k.weight.untyped_storage().data_ptr() == storage_ptr
    assert self_attn.v.weight.untyped_storage().data_ptr() == storage_ptr


def test_video_velocity_cache_reuses_step0_only_outside_fixed_future_roi() -> None:
    mot = SimpleNamespace(num_layers=30)
    controller = FastWAMJointVersion1Controller(mot=mot, num_steps=2)
    controller.plan = build_fastwam_joint_version1_plan(_profiles(), stable_token_count=12)
    controller.video_grid = (3, 7, 14)

    controller.current_step = 0
    first = torch.zeros((1, 2, 3, 14, 28))
    torch.testing.assert_close(controller.process_video_prediction(first), first)

    controller.current_step = 1
    current = torch.ones_like(first)
    combined = controller.process_video_prediction(current)
    assert bool((combined[:, :, 0] == 0).all())
    for latent in range(2):
        token_mask = controller.plan.fixed_masks[latent].reshape(7, 14)
        pixel_mask = token_mask.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
        frame = combined[0, 0, latent + 1]
        assert bool((frame[pixel_mask] == 1).all())
        assert bool((frame[~pixel_mask] == 0).all())


def test_velocity_cache_can_be_disabled_for_persistent_action_only() -> None:
    mot = SimpleNamespace(num_layers=30)
    controller = FastWAMJointVersion1Controller(
        mot=mot,
        num_steps=2,
        velocity_cache=False,
    )
    controller.enable_persistent_action_only()
    controller.current_step = 0
    controller.video_grid = (3, 7, 14)
    prediction = torch.randn((1, 2, 3, 14, 28))

    torch.testing.assert_close(controller.process_video_prediction(prediction), prediction)
    assert controller._step0_video_velocity is None


def test_persistent_video_state_packs_selected_patches_once() -> None:
    video_expert = SimpleNamespace(
        video_attention_mask_mode="first_frame_causal",
        patch_size=(1, 2, 2),
    )
    mot = SimpleNamespace(num_layers=30, mixtures={"video": video_expert})
    controller = FastWAMJointVersion1Controller(
        mot=mot,
        num_steps=10,
        stable_token_count=12,
        velocity_cache=False,
        cuda_graph=False,
    )
    controller.enable_persistent_action_only()
    controller.plan = build_fastwam_joint_version1_plan(_profiles(), stable_token_count=12)
    controller.video_grid = (3, 7, 14)
    controller._prepare_sparse_workspace()
    latents = torch.arange(1 * 3 * 3 * 14 * 28, dtype=torch.float32).reshape(1, 3, 3, 14, 28)

    packed = controller.pack_persistent_video_state(latents)

    assert packed.shape == (1, 62, 1, 2, 2, 3)
    patches = (
        latents.reshape(1, 3, 3, 1, 7, 2, 14, 2)
        .permute(0, 2, 4, 6, 3, 5, 7, 1)
        .reshape(1, 294, 1, 2, 2, 3)
    )
    torch.testing.assert_close(
        packed,
        patches.index_select(1, controller._fixed_video_keep_positions),
    )
    with pytest.raises(RuntimeError, match="only be packed once"):
        controller.pack_persistent_video_state(latents)


def test_version1_fused_qkv_fails_closed_after_dtype_move() -> None:
    class SelfAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(8, 12)
            self.k = nn.Linear(8, 12)
            self.v = nn.Linear(8, 12)

    self_attn = SelfAttention().eval()
    assert MoT._prepare_version1_fused_qkv(self_attn)
    self_attn.to(dtype=torch.float64)
    try:
        MoT._prepare_version1_fused_qkv(self_attn)
    except RuntimeError as exc:
        assert "storage was invalidated" in str(exc)
    else:
        raise AssertionError("invalidated fused QKV storage must fail closed")
    assert MoT._prepare_version1_fused_qkv(self_attn, allow_rebuild=True)
    fused_ptr = self_attn._version1_fused_qkv_weight.untyped_storage().data_ptr()
    assert self_attn.q.weight.untyped_storage().data_ptr() == fused_ptr
    assert self_attn.k.weight.untyped_storage().data_ptr() == fused_ptr
    assert self_attn.v.weight.untyped_storage().data_ptr() == fused_ptr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires a GPU")
def test_sparse_cuda_graph_first_capture_and_replay_match_eager() -> None:
    class FakeMoT:
        def _forward_version1_sparse_body(
            self,
            *,
            embeds_all,
            attention_mask,
            freqs_all,
            context_all,
            t_mod_all,
            condition_kv_by_block,
            cross_attention_kv_by_block,
        ):
            del attention_mask, freqs_all, context_all, cross_attention_kv_by_block
            condition = condition_kv_by_block[0][0].sum()
            return {
                name: embeds_all[name] * 2 + t_mod_all[name] + condition
                for name in ("video", "action")
            }

    manager = FastWAMSparseGraphManager(FakeMoT())
    device = torch.device("cuda")
    condition_kv = ((torch.ones((1, 1, 1), device=device), torch.zeros((1, 1, 1), device=device)),)
    cross_attention_kv = (
        {
            name: (
                torch.ones((1, 1, 1), device=device),
                torch.zeros((1, 1, 1), device=device),
            )
            for name in ("video", "action")
        },
    )

    def run(value: float):
        embeds = {
            "video": torch.full((1, 2, 4), value, device=device),
            "action": torch.full((1, 1, 4), value + 1, device=device),
        }
        t_mod = {name: torch.full_like(tensor, 3) for name, tensor in embeds.items()}
        output = manager.run(
            embeds_all=embeds,
            attention_mask=torch.ones((3, 4), dtype=torch.bool, device=device),
            freqs_all={name: torch.zeros_like(tensor) for name, tensor in embeds.items()},
            context_all={"video": None, "action": None},
            t_mod_all=t_mod,
            condition_kv_by_block=condition_kv,
            cross_attention_kv_by_block=cross_attention_kv,
            update_invariants=True,
        )
        torch.cuda.synchronize()
        return output

    first = run(2.0)
    second = run(5.0)
    manager.mot._version1_sparse_kernel_generation = 1
    third = run(7.0)
    torch.testing.assert_close(first["video"], torch.full((1, 2, 4), 8.0, device=device))
    torch.testing.assert_close(first["action"], torch.full((1, 1, 4), 10.0, device=device))
    torch.testing.assert_close(second["video"], torch.full((1, 2, 4), 14.0, device=device))
    torch.testing.assert_close(second["action"], torch.full((1, 1, 4), 16.0, device=device))
    torch.testing.assert_close(third["video"], torch.full((1, 2, 4), 18.0, device=device))
    torch.testing.assert_close(third["action"], torch.full((1, 1, 4), 20.0, device=device))
    assert manager.capture_validation == {"relative_l2": 0.0, "max_absolute_error": 0.0}
    assert manager.capture_count == 2
    assert manager.replay_count == 3
