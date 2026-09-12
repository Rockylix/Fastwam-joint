"""FastWAMJoint port of WorldCache heterogeneous prediction caching.

The cache operates on the joint denoiser prediction boundary.  It never
caches the conditioned L0 video latent; only future-video and action velocity
predictions participate in token classification and extrapolation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class WorldCacheStats:
    dense_steps: tuple[int, ...]
    cached_steps: tuple[int, ...]


class FastWAMJointWorldCacheController:
    """Request-scoped D/D/D/C.../D WorldCache controller for ten-step sampling."""

    def __init__(
        self,
        model,
        *,
        num_steps: int,
        dense_prefix: int = 3,
        dense_tail: int = 1,
        stable_quantile: float = 0.30,
        chaotic_quantile: float = 0.70,
        chaotic_smoothing: float = 0.5,
    ) -> None:
        if num_steps < dense_prefix + dense_tail:
            raise ValueError("WorldCache schedule has no room for the requested dense prefix/tail")
        if not 0.0 <= stable_quantile < chaotic_quantile <= 1.0:
            raise ValueError("WorldCache quantiles must satisfy 0 <= stable < chaotic <= 1")
        self.model = model
        self.num_steps = int(num_steps)
        self.dense_prefix = int(dense_prefix)
        self.dense_tail = int(dense_tail)
        self.stable_quantile = float(stable_quantile)
        self.chaotic_quantile = float(chaotic_quantile)
        self.chaotic_smoothing = float(chaotic_smoothing)
        self._video_history: list[torch.Tensor] = []
        self._action_history: list[torch.Tensor] = []
        self._dense_indices: list[int] = []
        self._cached_indices: list[int] = []

    def __enter__(self):
        if getattr(self.model, "worldcache_controller", None) is not None:
            raise RuntimeError("FastWAMJoint already has an active WorldCache controller")
        self.model.worldcache_controller = self
        return self

    def __exit__(self, exc_type, exc, tb):
        self.model.worldcache_controller = None

    def is_dense_step(self, step_index: int) -> bool:
        step = int(step_index)
        return step < self.dense_prefix or step >= self.num_steps - self.dense_tail

    def record_dense(
        self,
        step_index: int,
        pred_video: torch.Tensor,
        pred_action: torch.Tensor,
    ) -> None:
        if not self.is_dense_step(step_index):
            raise ValueError(f"WorldCache step {step_index} is configured as cached")
        self._video_history.append(pred_video.detach().clone())
        self._action_history.append(pred_action.detach().clone())
        self._dense_indices.append(int(step_index))
        if len(self._video_history) > 3:
            self._video_history.pop(0)
            self._action_history.pop(0)

    @staticmethod
    def _token_score(tensor: torch.Tensor, *, channel_dim: int) -> torch.Tensor:
        return torch.linalg.vector_norm(tensor.float(), dim=channel_dim, keepdim=True)

    def _extrapolation_state(
        self,
        history: list[torch.Tensor],
        *,
        channel_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(history) < 3:
            raise RuntimeError("WorldCache needs three dense predictions before a cached step")
        older, previous, latest = history[-3:]
        prev_slope = previous - older
        slope = latest - previous
        curvature = self._token_score(slope - prev_slope, channel_dim=channel_dim)
        scale = self._token_score(slope, channel_dim=channel_dim).clamp_min(1e-6)
        score = curvature / scale
        return latest, prev_slope, slope, score

    def _apply_classes(
        self,
        latest: torch.Tensor,
        prev_slope: torch.Tensor,
        slope: torch.Tensor,
        score: torch.Tensor,
        *,
        low: torch.Tensor,
        high: torch.Tensor,
        step_index: int,
    ) -> torch.Tensor:
        stable = score <= low
        chaotic = score >= high
        linear = ~(stable | chaotic)
        distance = float(int(step_index) - self._dense_indices[-1])
        linear_value = latest + distance * slope
        smooth_slope = self.chaotic_smoothing * slope + (1.0 - self.chaotic_smoothing) * prev_slope
        chaotic_value = latest + distance * smooth_slope
        return torch.where(stable, latest, torch.where(linear, linear_value, chaotic_value))

    def cached_prediction(self, step_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_dense_step(step_index):
            raise ValueError(f"WorldCache step {step_index} is configured as dense")
        video_latest = self._video_history[-1]
        if video_latest.ndim != 5 or video_latest.shape[2] < 2:
            raise ValueError(f"Expected video prediction [B,C,T,H,W], got {tuple(video_latest.shape)}")
        video_state = self._extrapolation_state(
            [value[:, :, 1:] for value in self._video_history],
            channel_dim=1,
        )
        action_state = self._extrapolation_state(self._action_history, channel_dim=-1)
        joint_score = torch.cat((video_state[3].reshape(-1), action_state[3].reshape(-1)))
        low = torch.quantile(joint_score, self.stable_quantile)
        high = torch.quantile(joint_score, self.chaotic_quantile)
        future = self._apply_classes(*video_state, low=low, high=high, step_index=step_index)
        video = torch.cat((video_latest[:, :, :1], future), dim=2)
        action = self._apply_classes(*action_state, low=low, high=high, step_index=step_index)
        if not torch.isfinite(video).all() or not torch.isfinite(action).all():
            raise FloatingPointError("WorldCache produced NaN/Inf")
        self._cached_indices.append(int(step_index))
        return video, action

    def stats(self) -> WorldCacheStats:
        return WorldCacheStats(tuple(self._dense_indices), tuple(self._cached_indices))
