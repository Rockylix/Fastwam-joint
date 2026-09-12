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
