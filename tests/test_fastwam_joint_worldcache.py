import torch

from qi.models.wan22.fastwam_joint_worldcache import FastWAMJointWorldCacheController


class _Model:
    worldcache_controller = None


def _sample(value: float):
    video = torch.full((1, 2, 3, 2, 2), value)
    action = torch.full((1, 4, 3), value)
    return video, action


def test_worldcache_schedule_and_shapes() -> None:
    controller = FastWAMJointWorldCacheController(_Model(), num_steps=10)
    assert [controller.is_dense_step(i) for i in range(10)] == [
        True, True, True, False, False, False, False, False, False, True
    ]
    for step in range(3):
        controller.record_dense(step, *_sample(float(step)))
    video, action = controller.cached_prediction(3)
    assert video.shape == (1, 2, 3, 2, 2)
    assert action.shape == (1, 4, 3)
    assert torch.all(video[:, :, 0] == 2.0)
    assert torch.isfinite(video).all() and torch.isfinite(action).all()


def test_worldcache_context_is_request_scoped() -> None:
    model = _Model()
    controller = FastWAMJointWorldCacheController(model, num_steps=10)
    with controller:
        assert model.worldcache_controller is controller
    assert model.worldcache_controller is None
