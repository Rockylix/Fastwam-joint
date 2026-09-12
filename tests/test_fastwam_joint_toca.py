import torch

from qi.models.wan22.fastwam_joint_toca import FastWAMJointToCaController


class _MoT:
    num_layers = 30
    toca_controller = None
    version1_sparse_controller = None


def test_toca_alternating_schedule_and_layer_budget() -> None:
    controller = FastWAMJointToCaController(
        _MoT(), num_steps=10, dense_steps=[0, 4, 9], fresh_ratio=0.25
    )
    controller.prepare_forward(step_index=0, video_meta={"tokens_per_frame": 98, "grid_size": (3, 7, 14)})
    controller._ensure_layout(torch.zeros(1, 294, 8))
    assert controller.is_dense_step()
    assert controller.fresh_count(0) > controller.fresh_count(29)
    controller.prepare_forward(step_index=1, video_meta={"tokens_per_frame": 98, "grid_size": (3, 7, 14)})
    assert not controller.is_dense_step()
    observed = []
    for step in range(10):
        controller.prepare_forward(
            step_index=step,
            video_meta={"tokens_per_frame": 98, "grid_size": (3, 7, 14)},
        )
        observed.append("D" if controller.is_dense_step() else "C")
    assert observed == ["D", "C", "C", "C", "D", "C", "C", "C", "C", "D"]


def test_toca_context_is_request_scoped() -> None:
    mot = _MoT()
    controller = FastWAMJointToCaController(mot, num_steps=10)
    with controller:
        assert mot.toca_controller is controller
    assert mot.toca_controller is None


def test_toca_precomputed_rows_match_online_age_selection() -> None:
    controller = FastWAMJointToCaController(
        _MoT(), num_steps=10, dense_steps=[0, 4, 9], fresh_ratio=0.25
    )
    controller.prepare_forward(
        step_index=0,
        video_meta={"tokens_per_frame": 98, "grid_size": (3, 7, 14)},
    )
    controller._ensure_layout(torch.zeros(1, 294, 8))
    base = torch.linspace(0.0, 1.0, 196)
    block_input = torch.zeros(1, 294, 8)
    attention_output = block_input + 2.0
    block_output = attention_output + 3.0
    for layer in range(30):
        controller.score_cache[layer] = torch.roll(base, shifts=layer)
        controller.record_dense_video_layer(
            layer,
            block_input,
            attention_output,
            block_output,
        )
    controller.finish_dense_forward(total_rows=326)

    future = controller.future_positions
    assert future is not None
    for layer in range(30):
        score = controller.score_cache[layer]
        age = torch.zeros_like(score)
        for step in (1, 2, 3):
            importance = torch.nn.functional.normalize(score, dim=0) + controller.age_weight * age / 2.0
            relative = importance.argsort(descending=True, stable=True)[: controller.fresh_count(layer)]
            expected = torch.cat((torch.arange(98), future.index_select(0, relative)))
            assert torch.equal(controller.selection_plan[step, layer], expected)
            assert torch.equal(
                controller.global_row_plan[step, layer],
                torch.cat((torch.arange(98), torch.arange(32) + 294)),
            )
            age = age + 1
            age.index_fill_(0, relative, 0)
    assert not any(step == 4 for step, _ in controller.selection_plan)


def test_toca_dense_cache_separates_attention_and_mlp_residuals() -> None:
    controller = FastWAMJointToCaController(_MoT(), num_steps=10)
    controller.prepare_forward(
        step_index=0,
        video_meta={"tokens_per_frame": 98, "grid_size": (3, 7, 14)},
    )
    block_input = torch.arange(294 * 4, dtype=torch.float32).view(1, 294, 4)
    attention_delta = torch.full_like(block_input, 2.0)
    mlp_delta = torch.full_like(block_input, 3.0)
    controller._ensure_layout(block_input)
    controller.record_dense_video_layer(
        7,
        block_input,
        block_input + attention_delta,
        block_input + attention_delta + mlp_delta,
    )

    assert torch.equal(
        controller.attention_residual_cache[7],
        attention_delta[:, 98:],
    )
    assert torch.equal(controller.mlp_residual_cache[7], mlp_delta[:, 98:])
