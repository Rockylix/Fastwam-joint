import torch

from qi.models.wan22.fastwam_joint_c3ache import FastWAMJointC3acheController


class _MoT:
    c3ache_controller = None


def test_c3ache_refresh_hit_and_dense_tail() -> None:
    controller = FastWAMJointC3acheController(_MoT(), num_steps=10, refresh_period=2, cached_prefix=5)
    x = {"video": torch.ones(1, 3, 2), "action": torch.ones(1, 2, 2)}
    y = {name: value + 2 for name, value in x.items()}
    controller.begin_chunk(episode=0, chunk=0)
    controller.prepare_forward(0)
    controller.record(x, y)
    controller.begin_chunk(episode=0, chunk=1)
    controller.prepare_forward(0)
    assert controller.should_reuse()
    reused = controller.reuse({name: value * 3 for name, value in x.items()})
    assert torch.all(reused["video"] == 5)
    controller.prepare_forward(5)
    assert not controller.should_reuse()


def test_c3ache_resets_at_episode_boundary() -> None:
    controller = FastWAMJointC3acheController(_MoT(), num_steps=10)
    controller.residuals[0] = {"video": torch.ones(1)}
    controller.begin_chunk(episode=1, chunk=1)
    assert controller.refresh_chunk
    assert controller.residuals == {}
