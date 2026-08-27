from __future__ import annotations

import csv
import json
import math
import os
import re
from collections.abc import Mapping as MappingABC
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch


EPS = 1e-12


def _relative_l2(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    denominator = torch.linalg.vector_norm(reference.float()).clamp_min(EPS)
    return float(torch.linalg.vector_norm(candidate.float() - reference.float()) / denominator)


def _cosine(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    reference = reference.float().reshape(-1)
    candidate = candidate.float().reshape(-1)
    denominator = (
        torch.linalg.vector_norm(reference) * torch.linalg.vector_norm(candidate)
    ).clamp_min(EPS)
    return float(torch.dot(reference, candidate) / denominator)


@torch.no_grad()
def compute_action_future_statistics(
    *,
    q_cat: torch.Tensor,
    k_cat: torch.Tensor,
    v_cat: torch.Tensor,
    mixed_output: torch.Tensor,
    attention_mask: torch.Tensor,
    num_heads: int,
    expert_order: Sequence[str],
    seq_lens: Sequence[int],
    grid_size: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float | int | bool]]:
    """Recompute the complete attention softmax and select action->future-video.

    This follows the Cosmos3 Edge capture contract: softmax uses every allowed
    key. Future-video positions are selected only after normalization.
    Returned CPU float32 tensors are:

    * head_mean_score: [action_query, future_latent, spatial_y, spatial_x]
    * per_head_frame_mass: [head, action_query, future_latent]
    """

    if not (q_cat.ndim == k_cat.ndim == v_cat.ndim == mixed_output.ndim == 3):
        raise ValueError("Q/K/V/output must be [batch, sequence, hidden]")
    if q_cat.shape != k_cat.shape or q_cat.shape != v_cat.shape or q_cat.shape != mixed_output.shape:
        raise ValueError("Q/K/V/output shapes must match for FastWAM MoT self-attention")
    if q_cat.shape[0] != 1:
        raise ValueError(f"Attention capture requires batch size 1, got {q_cat.shape[0]}")
    if len(expert_order) != len(seq_lens):
        raise ValueError("expert_order and seq_lens must have the same length")
    if "video" not in expert_order or "action" not in expert_order:
        raise ValueError("FastWAM Joint capture requires video and action experts")
    if sum(int(length) for length in seq_lens) != q_cat.shape[1]:
        raise ValueError("Expert sequence lengths do not match concatenated attention sequence")
    if attention_mask.shape != (q_cat.shape[1], k_cat.shape[1]):
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} does not match "
            f"Q/K sequence {(q_cat.shape[1], k_cat.shape[1])}"
        )

    latent_t, spatial_y, spatial_x = (int(value) for value in grid_size)
    if latent_t <= 1 or spatial_y <= 0 or spatial_x <= 0:
        raise ValueError(f"Expected condition + future latent grid, got {tuple(grid_size)}")
    tokens_per_frame = spatial_y * spatial_x

    offsets: dict[str, tuple[int, int]] = {}
    start = 0
    for name, length in zip(expert_order, seq_lens, strict=True):
        end = start + int(length)
        offsets[str(name)] = (start, end)
        start = end
    video_start, video_end = offsets["video"]
    action_start, action_end = offsets["action"]
    if video_end - video_start != latent_t * tokens_per_frame:
        raise ValueError(
            "Video token geometry mismatch: "
            f"seq={video_end - video_start}, grid={latent_t}x{spatial_y}x{spatial_x}"
        )

    hidden = int(q_cat.shape[-1])
    if hidden % int(num_heads) != 0:
        raise ValueError(f"hidden={hidden} is not divisible by num_heads={num_heads}")
    head_dim = hidden // int(num_heads)

    def heads(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(1, tensor.shape[1], int(num_heads), head_dim).permute(0, 2, 1, 3)

    q_action = heads(q_cat)[:, :, action_start:action_end].detach().float()
    k_all = heads(k_cat).detach().float()
    v_all = heads(v_cat).detach().float()
    logits = torch.matmul(q_action, k_all.transpose(-1, -2)) * (1.0 / math.sqrt(head_dim))
    allowed = attention_mask[action_start:action_end].to(device=logits.device, dtype=torch.bool)
    if not bool(allowed.any(dim=-1).all()):
        raise RuntimeError("At least one action query has no allowed attention key")
    logits = logits.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))
    probabilities = torch.softmax(logits, dim=-1)

    future_start = video_start + tokens_per_frame
    future = probabilities[..., future_start:video_end]
    action_queries = action_end - action_start
    future = future.reshape(1, int(num_heads), action_queries, latent_t - 1, spatial_y, spatial_x)
    head_mean_score = future.mean(dim=1)[0]
    per_head_frame_mass = future.sum(dim=(-1, -2))[0]

    recomputed_action = torch.matmul(probabilities, v_all)
    actual_action = heads(mixed_output)[:, :, action_start:action_end].detach().float()
    score_frame_mass = head_mean_score.sum(dim=(-1, -2))
    mean_head_frame_mass = per_head_frame_mass.mean(dim=0)
    probability_sum_error = float((probabilities.sum(dim=-1) - 1.0).abs().max())
    score_mass_error = float((score_frame_mass - mean_head_frame_mass).abs().max())

    finite = all(
        bool(torch.isfinite(value).all())
        for value in (
            probabilities,
            head_mean_score,
            per_head_frame_mass,
            recomputed_action,
            actual_action,
        )
    )
    validation: dict[str, float | int | bool] = {
        "num_heads": int(num_heads),
        "head_dim": head_dim,
        "video_seq_len": video_end - video_start,
        "action_seq_len": action_queries,
        "total_key_tokens": int(k_cat.shape[1]),
        "probability_sum_error_max": probability_sum_error,
        "score_mass_consistency_error_max": score_mass_error,
        "future_mass_min": float(per_head_frame_mass.sum(dim=-1).min()),
        "future_mass_max": float(per_head_frame_mass.sum(dim=-1).max()),
        "actual_output_relative_l2": _relative_l2(actual_action, recomputed_action),
        "actual_output_cosine": _cosine(actual_action, recomputed_action),
        "actual_output_max_absolute_error": float((actual_action - recomputed_action).abs().max()),
        "finite": finite,
    }
    return (
        head_mean_score.detach().cpu(),
        per_head_frame_mass.detach().cpu(),
        validation,
    )


class FastWAMJointAttentionCollector:
    """Read-only two-stage collector matching the Cosmos3 Edge statistics."""

    def __init__(
        self,
        *,
        output_dir: Path,
        num_steps: int,
        num_blocks: int,
        episode: int,
        chunk: int,
        task_suite: str,
        task_id: int,
        task_description: str,
        prompt: str,
        seed: int | None,
        checkpoint: str,
        selected_steps: Sequence[int] | None = None,
        selected_blocks: Sequence[int] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.num_steps = int(num_steps)
        self.num_blocks = int(num_blocks)
        self.episode = int(episode)
        self.chunk = int(chunk)
        self.selected_steps = tuple(
            range(self.num_steps) if selected_steps is None else sorted({int(x) for x in selected_steps})
        )
        self.selected_blocks = tuple(
            range(self.num_blocks) if selected_blocks is None else sorted({int(x) for x in selected_blocks})
        )
        if any(step < 0 or step >= self.num_steps for step in self.selected_steps):
            raise ValueError(f"Invalid selected_steps={self.selected_steps} for num_steps={self.num_steps}")
        if any(block < 0 or block >= self.num_blocks for block in self.selected_blocks):
            raise ValueError(f"Invalid selected_blocks={self.selected_blocks} for num_blocks={self.num_blocks}")
        self.metadata = {
            "schema_version": 1,
            "capture_type": "fastwam_joint_action_query_to_future_video_latent_attention",
            "edge_contract": (
                "complete-key softmax; select future video after softmax; head mean; "
                "per-future-latent spatial normalization offline"
            ),
            "task_suite": str(task_suite),
            "task_id": int(task_id),
            "task_description": str(task_description),
            "prompt": str(prompt),
            "episode": self.episode,
            "chunk": self.chunk,
            "seed": None if seed is None else int(seed),
            "checkpoint": str(checkpoint),
            "num_steps": self.num_steps,
            "num_blocks": self.num_blocks,
            "selected_steps": list(self.selected_steps),
            "selected_blocks": list(self.selected_blocks),
        }
        self._mot: Any | None = None
        self._h5: h5py.File | None = None
        self._score: Any | None = None
        self._mass: Any | None = None
        self._timestep: Any | None = None
        self._validation_arrays: dict[str, Any] = {}
        self._validation_rows: list[dict[str, Any]] = []
        self._written: set[tuple[int, int]] = set()
        self._forward_index = -1
        self._current_grid: tuple[int, int, int] | None = None
        self._current_timesteps: tuple[float, float] | None = None
        self._layout: dict[str, int] | None = None
        self._paired_validation: dict[str, Any] | None = None
        self._inprogress_path = self.output_dir / "action_future_attention.inprogress.h5"
        self._final_path = self.output_dir / "action_future_attention.h5"

    def __enter__(self) -> "FastWAMJointAttentionCollector":
        self.output_dir.mkdir(parents=True, exist_ok=False)
        return self

    def attach(self, mot: Any) -> None:
        if self._mot is not None:
            raise RuntimeError("Collector is already attached")
        if getattr(mot, "action_future_attention_observer", None) is not None:
            raise RuntimeError("MoT already has an action-future attention observer")
        mot.action_future_attention_observer = self
        self._mot = mot

    def prepare_forward(
        self,
        *,
        video_meta: Mapping[str, Any],
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
    ) -> None:
        self._forward_index += 1
        grid = tuple(int(value) for value in video_meta["grid_size"])
        if len(grid) != 3:
            raise ValueError(f"Invalid video grid metadata: {grid}")
        self._current_grid = grid
        self._current_timesteps = (
            float(timestep_video.detach().float().reshape(-1)[0].cpu()),
            float(timestep_action.detach().float().reshape(-1)[0].cpu()),
        )

    def _initialize_hdf5(
        self,
        *,
        action_queries: int,
        num_heads: int,
        grid_size: tuple[int, int, int],
    ) -> None:
        if self._h5 is not None:
            return
        latent_t, spatial_y, spatial_x = grid_size
        future_latents = latent_t - 1
        self._layout = {
            "action_queries": int(action_queries),
            "num_heads": int(num_heads),
            "latent_t": int(latent_t),
            "future_latents": int(future_latents),
            "spatial_y": int(spatial_y),
            "spatial_x": int(spatial_x),
        }
        self._h5 = h5py.File(self._inprogress_path, "x")
        for key, value in self.metadata.items():
            self._h5.attrs[key] = json.dumps(value) if isinstance(value, (list, dict)) or value is None else value
        for key, value in self._layout.items():
            self._h5.attrs[key] = value

        score_shape = (
            len(self.selected_steps),
            len(self.selected_blocks),
            action_queries,
            future_latents,
            spatial_y,
            spatial_x,
        )
        mass_shape = (
            len(self.selected_steps),
            len(self.selected_blocks),
            num_heads,
            action_queries,
            future_latents,
        )
        self._score = self._h5.create_dataset(
            "scores/head_mean_token_probability",
            shape=score_shape,
            dtype="f4",
            chunks=(1, 1, action_queries, future_latents, spatial_y, spatial_x),
            compression="gzip",
            compression_opts=4,
        )
        self._mass = self._h5.create_dataset(
            "scores/per_head_frame_mass",
            shape=mass_shape,
            dtype="f4",
            chunks=(1, 1, num_heads, action_queries, future_latents),
            compression="gzip",
            compression_opts=4,
        )
        self._timestep = self._h5.create_dataset(
            "metadata/timestep_video_action", shape=(len(self.selected_steps), 2), dtype="f4"
        )
        axes = self._h5.require_group("axes")
        axes.create_dataset("step", data=np.asarray(self.selected_steps, dtype=np.int32))
        axes.create_dataset("block", data=np.asarray(self.selected_blocks, dtype=np.int32))
        axes.create_dataset("action_query", data=np.arange(action_queries, dtype=np.int32))
        axes.create_dataset("future_latent", data=np.arange(1, latent_t, dtype=np.int32))
        axes.create_dataset("spatial_y", data=np.arange(spatial_y, dtype=np.int32))
        axes.create_dataset("spatial_x", data=np.arange(spatial_x, dtype=np.int32))
        axes.create_dataset("head", data=np.arange(num_heads, dtype=np.int32))
        validation = self._h5.require_group("validation")
        for key in (
            "probability_sum_error_max",
            "score_mass_consistency_error_max",
            "actual_output_relative_l2",
            "actual_output_cosine",
            "actual_output_max_absolute_error",
            "future_mass_min",
            "future_mass_max",
        ):
            self._validation_arrays[key] = validation.create_dataset(
                key, shape=(len(self.selected_steps), len(self.selected_blocks)), dtype="f4"
            )

    @torch.no_grad()
    def observe(
        self,
        *,
        layer_index: int,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        mixed_output: torch.Tensor,
        attention_mask: torch.Tensor,
        num_heads: int,
        expert_order: Sequence[str],
        seq_lens: Sequence[int],
    ) -> None:
        step = self._forward_index
        block = int(layer_index)
        if step not in self.selected_steps or block not in self.selected_blocks:
            return
        if self._current_grid is None or self._current_timesteps is None:
            raise RuntimeError("prepare_forward must be called before observing MoT blocks")
        step_slot = self.selected_steps.index(step)
        block_slot = self.selected_blocks.index(block)
        if (step, block) in self._written:
            raise RuntimeError(f"Duplicate attention capture for step={step}, block={block}")

        score, mass, validation = compute_action_future_statistics(
            q_cat=q_cat,
            k_cat=k_cat,
            v_cat=v_cat,
            mixed_output=mixed_output,
            attention_mask=attention_mask,
            num_heads=int(num_heads),
            expert_order=expert_order,
            seq_lens=seq_lens,
            grid_size=self._current_grid,
        )
        self._initialize_hdf5(
            action_queries=int(score.shape[0]),
            num_heads=int(mass.shape[0]),
            grid_size=self._current_grid,
        )
        assert self._score is not None and self._mass is not None and self._timestep is not None
        self._score[step_slot, block_slot] = score.numpy()
        self._mass[step_slot, block_slot] = mass.numpy()
        self._timestep[step_slot] = np.asarray(self._current_timesteps, dtype=np.float32)
        for key, dataset in self._validation_arrays.items():
            dataset[step_slot, block_slot] = float(validation[key])
        self._validation_rows.append({"step": step, "block": block, **validation})
        self._written.add((step, block))

    def save_conditioning_image(self, rgb: Any) -> None:
        from PIL import Image

        def as_uint8_image(value: Any) -> np.ndarray:
            array = np.asarray(value)
            if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
                array = np.transpose(array, (1, 2, 0))
            if array.ndim != 3 or array.shape[-1] not in (1, 3, 4):
                raise ValueError(f"Conditioning image must be HWC or CHW, got {array.shape}")
            if array.shape[-1] == 1:
                array = np.repeat(array, 3, axis=-1)
            if array.shape[-1] == 4:
                array = array[..., :3]
            if array.dtype != np.uint8:
                array = array.astype(np.float32)
                if float(array.min()) >= -1.01 and float(array.max()) <= 1.01:
                    array = (array + 1.0) * 127.5 if float(array.min()) < 0 else array * 255.0
                array = np.clip(array, 0, 255).astype(np.uint8)
            return array

        if isinstance(rgb, MappingABC):
            arrays = []
            for key, value in rgb.items():
                array = as_uint8_image(value)
                arrays.append(array)
                safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key)).strip("_") or "camera"
                Image.fromarray(array).save(self.output_dir / f"conditioning_{safe_key}.png")
            if not arrays:
                raise ValueError("Conditioning image mapping is empty")
            target_height = min(array.shape[0] for array in arrays)
            resized = [
                np.asarray(
                    Image.fromarray(array).resize(
                        (round(array.shape[1] * target_height / array.shape[0]), target_height)
                    )
                )
                for array in arrays
            ]
            array = np.concatenate(resized, axis=1)
        else:
            array = as_uint8_image(rgb)
        Image.fromarray(array).save(self.output_dir / "conditioning_observation.png")

    def save_predicted_video(self, frames: Sequence[Any]) -> None:
        from PIL import Image

        frame_dir = self.output_dir / "baseline_future_frames"
        frame_dir.mkdir(exist_ok=False)
        for index, frame in enumerate(frames):
            image = frame if isinstance(frame, Image.Image) else Image.fromarray(np.asarray(frame).astype(np.uint8))
            image.convert("RGB").save(frame_dir / f"frame_{index:03d}.png")
        (frame_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "frame_count": len(frames),
                    "frame_0_role": "conditioning",
                    "future_frames": list(range(1, len(frames))),
                    "source": "paired baseline FastWAMJoint.infer_joint",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def record_paired_outputs(self, baseline: Mapping[str, Any], captured: Mapping[str, Any]) -> None:
        baseline_action = baseline["action"].detach().float().cpu()
        captured_action = captured["action"].detach().float().cpu()
        action_diff = captured_action - baseline_action
        paired: dict[str, Any] = {
            "capture_is_read_only": {
                "action": {
                    "relative_l2": _relative_l2(baseline_action, captured_action),
                    "cosine": _cosine(baseline_action, captured_action),
                    "max_absolute_error": float(action_diff.abs().max()),
                    "finite": bool(torch.isfinite(captured_action).all()),
                }
            }
        }
        if "video" in baseline and "video" in captured:
            baseline_video = np.stack([np.asarray(frame, dtype=np.float32) for frame in baseline["video"]])
            captured_video = np.stack([np.asarray(frame, dtype=np.float32) for frame in captured["video"]])
            baseline_tensor = torch.from_numpy(baseline_video)
            captured_tensor = torch.from_numpy(captured_video)
            paired["capture_is_read_only"]["video"] = {
                "relative_l2": _relative_l2(baseline_tensor, captured_tensor),
                "cosine": _cosine(baseline_tensor, captured_tensor),
                "max_absolute_error": float(np.max(np.abs(captured_video - baseline_video))),
                "finite": bool(np.isfinite(captured_video).all()),
            }
        self._paired_validation = paired

    def _finalize(self) -> None:
        expected = {(step, block) for step in self.selected_steps for block in self.selected_blocks}
        missing = sorted(expected - self._written)
        if missing:
            raise RuntimeError(f"Incomplete attention capture, missing {len(missing)} step/block pairs: {missing[:8]}")
        if self._layout is None or self._h5 is None:
            raise RuntimeError("Attention capture produced no data")
        if self._forward_index + 1 != self.num_steps:
            raise RuntimeError(
                f"Observed {self._forward_index + 1} MoT forwards, expected {self.num_steps} denoise steps"
            )

        probability_error = max(float(row["probability_sum_error_max"]) for row in self._validation_rows)
        mass_error = max(float(row["score_mass_consistency_error_max"]) for row in self._validation_rows)
        finite = all(bool(row["finite"]) for row in self._validation_rows)
        if probability_error > 2e-5 or mass_error > 2e-6 or not finite:
            raise RuntimeError(
                "Attention validation failed: "
                f"probability_error={probability_error}, mass_error={mass_error}, finite={finite}"
            )

        validation_summary = {
            **self.metadata,
            "layout": self._layout,
            "dataset_shapes": {
                "head_mean_token_probability": list(self._score.shape),
                "per_head_frame_mass": list(self._mass.shape),
            },
            "validation": {
                "complete": True,
                "step_block_count": len(self._written),
                "finite": finite,
                "probability_sum_error_max": probability_error,
                "score_mass_consistency_error_max": mass_error,
                "actual_output_relative_l2_max": max(
                    float(row["actual_output_relative_l2"]) for row in self._validation_rows
                ),
                "actual_output_cosine_min": min(
                    float(row["actual_output_cosine"]) for row in self._validation_rows
                ),
                "actual_output_max_absolute_error": max(
                    float(row["actual_output_max_absolute_error"]) for row in self._validation_rows
                ),
            },
        }
        (self.output_dir / "validation.json").write_text(
            json.dumps(validation_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        with (self.output_dir / "output_validation.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self._validation_rows[0].keys()))
            writer.writeheader()
            writer.writerows(self._validation_rows)
        if self._paired_validation is None:
            raise RuntimeError("Paired baseline/capture output validation was not recorded")
        (self.output_dir / "paired_validation.json").write_text(
            json.dumps(self._paired_validation, indent=2), encoding="utf-8"
        )
        self._h5.flush()
        self._h5.close()
        self._h5 = None
        os.replace(self._inprogress_path, self._final_path)

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        del traceback
        if self._mot is not None:
            self._mot.action_future_attention_observer = None
            self._mot = None
        if exc_type is None:
            try:
                self._finalize()
            except Exception:
                if self._h5 is not None:
                    self._h5.close()
                    self._h5 = None
                raise
        elif self._h5 is not None:
            self._h5.close()
            self._h5 = None
