"""Cross-inference-chunk whole-MoT residual cache for FastWAMJoint."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class C3acheStats:
    refresh_chunks: int
    hit_chunks: int
    dense_forwards: int
    cached_forwards: int


class FastWAMJointC3acheController:
    """Cache the complete MoT stack residual across adjacent action chunks."""

    def __init__(self, mot, *, num_steps: int, refresh_period: int = 2, cached_prefix: int = 5):
        if refresh_period < 1:
            raise ValueError("refresh_period must be positive")
        if not 0 <= cached_prefix <= num_steps:
            raise ValueError("cached_prefix must be within the denoise schedule")
        self.mot = mot
        self.num_steps = int(num_steps)
        self.refresh_period = int(refresh_period)
        self.cached_prefix = int(cached_prefix)
        self.residuals: dict[int, dict[str, torch.Tensor]] = {}
        self.episode: int | None = None
        self.chunk: int | None = None
        self.step: int | None = None
        self.refresh_chunk = True
        self.refresh_chunks = 0
        self.hit_chunks = 0
        self.dense_forwards = 0
        self.cached_forwards = 0

    def begin_chunk(self, *, episode: int, chunk: int) -> None:
        if self.episode != int(episode):
            self.residuals.clear()
            self.episode = int(episode)
        self.chunk = int(chunk)
        self.refresh_chunk = (int(chunk) % self.refresh_period) == 0 or not self.residuals
        if self.refresh_chunk:
            self.refresh_chunks += 1
        else:
            self.hit_chunks += 1

    def __enter__(self):
        if getattr(self.mot, "c3ache_controller", None) is not None:
            raise RuntimeError("MoT already has an active C3ache controller")
        self.mot.c3ache_controller = self
        return self

    def __exit__(self, exc_type, exc, tb):
        self.mot.c3ache_controller = None
        self.step = None

    def prepare_forward(self, step_index: int | None) -> None:
        if step_index is None:
            raise ValueError("C3ache requires an explicit denoise step index")
        self.step = int(step_index)

    def should_reuse(self) -> bool:
        return (
            not self.refresh_chunk
            and self.step is not None
            and self.step < self.cached_prefix
            and self.step in self.residuals
        )

    def reuse(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not self.should_reuse() or self.step is None:
            raise RuntimeError("C3ache reuse requested outside a cache-hit step")
        cached = self.residuals[self.step]
        output = {}
        for name, value in inputs.items():
            residual = cached[name]
            if residual.shape != value.shape:
                raise ValueError(f"C3ache layout changed for {name}: {residual.shape} != {value.shape}")
            output[name] = value + residual
        self.cached_forwards += 1
        return output

    def record(self, inputs: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]) -> None:
        if self.step is None:
            raise RuntimeError("C3ache dense forward has no step index")
        if self.refresh_chunk:
            self.residuals[self.step] = {
                name: (outputs[name] - value).detach().clone()
                for name, value in inputs.items()
            }
        self.dense_forwards += 1

    def stats(self) -> C3acheStats:
        return C3acheStats(
            self.refresh_chunks,
            self.hit_chunks,
            self.dense_forwards,
            self.cached_forwards,
        )
