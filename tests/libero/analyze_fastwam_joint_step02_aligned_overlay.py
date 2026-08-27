#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPS = 1e-12
STEP = 2


@dataclass(frozen=True)
class LatentGroup:
    latent: int
    query_start: int
    query_end: int
    decoded_start: int
    decoded_end: int

    @property
    def label(self) -> str:
        return f"L{self.latent}_q{self.query_start:02d}-q{self.query_end - 1:02d}"


GROUPS = (
    LatentGroup(latent=1, query_start=0, query_end=16, decoded_start=1, decoded_end=4),
    LatentGroup(latent=2, query_start=16, query_end=32, decoded_start=5, decoded_end=8),
)


@dataclass
class AlignedCapture:
    chunk: int
    root: Path
    blocks: np.ndarray
    timestep_video: float
    timestep_action: float
    aligned_probability: dict[int, np.ndarray]
    aligned_raw: dict[int, np.ndarray]
    aligned_frame_mass: dict[int, np.ndarray]
    cross_frame_mass: dict[int, np.ndarray]


def load_aligned_capture(chunk_dir: Path) -> AlignedCapture:
    validation = json.loads((chunk_dir / "validation.json").read_text(encoding="utf-8"))
    chunk = int(validation["chunk"])
    with h5py.File(chunk_dir / "action_future_attention.h5", "r") as h:
        score = np.asarray(h["scores/head_mean_token_probability"][:], dtype=np.float32)
        steps = np.asarray(h["axes/step"][:], dtype=np.int32)
        blocks = np.asarray(h["axes/block"][:], dtype=np.int32)
        queries = np.asarray(h["axes/action_query"][:], dtype=np.int32)
        latents = np.asarray(h["axes/future_latent"][:], dtype=np.int32)
        timesteps = np.asarray(h["metadata/timestep_video_action"][:], dtype=np.float32)
    if not np.array_equal(queries, np.arange(32)):
        raise RuntimeError(f"chunk={chunk}: expected action queries 0..31, got {queries}")
    if not np.array_equal(latents, np.asarray([1, 2])):
        raise RuntimeError(f"chunk={chunk}: expected future latents L1,L2, got {latents}")
    step_slots = np.flatnonzero(steps == STEP)
    if len(step_slots) != 1:
        raise RuntimeError(f"chunk={chunk}: step {STEP} not found exactly once in {steps}")
    step_slot = int(step_slots[0])
    step_score = score[step_slot]
    if step_score.shape != (len(blocks), 32, 2, 7, 14):
        raise RuntimeError(f"chunk={chunk}: unexpected step score shape {step_score.shape}")

    aligned_probability: dict[int, np.ndarray] = {}
    aligned_raw: dict[int, np.ndarray] = {}
    aligned_frame_mass: dict[int, np.ndarray] = {}
    cross_frame_mass: dict[int, np.ndarray] = {}
    for group in GROUPS:
        latent_slot = int(np.flatnonzero(latents == group.latent)[0])
        other_slot = 1 - latent_slot
        raw = step_score[:, group.query_start : group.query_end, latent_slot].sum(axis=1)
        mass = raw.sum(axis=(-1, -2))
        probability = raw / np.maximum(mass[:, None, None], EPS)
        spatial_error = float(np.max(np.abs(probability.sum(axis=(-1, -2)) - 1.0)))
        if spatial_error > 2e-5:
            raise RuntimeError(
                f"chunk={chunk} {group.label}: spatial normalization error {spatial_error}"
            )
        cross_mass = step_score[:, group.query_start : group.query_end, other_slot].sum(
            axis=(1, 2, 3)
        )
        aligned_probability[group.latent] = probability
        aligned_raw[group.latent] = raw
        aligned_frame_mass[group.latent] = mass
        cross_frame_mass[group.latent] = cross_mass

    return AlignedCapture(
        chunk=chunk,
        root=chunk_dir,
        blocks=blocks,
        timestep_video=float(timesteps[step_slot, 0]),
        timestep_action=float(timesteps[step_slot, 1]),
        aligned_probability=aligned_probability,
        aligned_raw=aligned_raw,
        aligned_frame_mass=aligned_frame_mass,
        cross_frame_mass=cross_frame_mass,
    )


def plot_block_grid(
    *,
    capture: AlignedCapture,
    group: LatentGroup,
    output: Path,
    vmax: float,
) -> None:
    values = capture.aligned_probability[group.latent]
    rows, cols = 5, 6
    fig, axes = plt.subplots(rows, cols, figsize=(18, 12), constrained_layout=True)
    image = None
    for slot, block in enumerate(capture.blocks):
        ax = axes.flat[slot]
        image = ax.imshow(values[slot], cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
        ax.axvline(6.5, color="cyan", linewidth=0.7)
        ax.set_title(f"B{int(block)}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    assert image is not None
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.72, pad=0.01)
    fig.suptitle(
        f"chunk={capture.chunk} step={STEP:02d} {group.label} | within-L{group.latent} spatial mass",
        fontsize=14,
    )
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_overlay_grid(
    *,
    capture: AlignedCapture,
    group: LatentGroup,
    output: Path,
    vmax: float,
) -> None:
    values = capture.aligned_probability[group.latent]
    frame_path = capture.root / "baseline_future_frames" / f"frame_{group.decoded_end:03d}.png"
    rgb = np.asarray(Image.open(frame_path).convert("RGB"))
    rows, cols = 5, 6
    fig, axes = plt.subplots(rows, cols, figsize=(18, 12), constrained_layout=True)
    image = None
    for slot, block in enumerate(capture.blocks):
        ax = axes.flat[slot]
        ax.imshow(rgb)
        image = ax.imshow(
            values[slot],
            cmap="magma",
            vmin=0,
            vmax=vmax,
            alpha=0.56,
            interpolation="bilinear",
            extent=(0, rgb.shape[1], rgb.shape[0], 0),
        )
        ax.axvline(rgb.shape[1] / 2, color="cyan", linewidth=0.7)
        ax.set_title(f"B{int(block)}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    assert image is not None
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.72, pad=0.01)
    fig.suptitle(
        f"chunk={capture.chunk} step={STEP:02d} {group.label} overlay | "
        f"generated RGB frame {group.decoded_end:03d}",
        fontsize=14,
    )
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_temporal_group_contact_sheet(
    *,
    capture: AlignedCapture,
    group: LatentGroup,
    output: Path,
    vmax: float,
) -> None:
    # A block-mean map is used only for this temporal mapping overview. The
    # block-resolved overlay is preserved separately in plot_overlay_grid.
    heat = capture.aligned_probability[group.latent].mean(axis=0)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), constrained_layout=True)
    image = None
    for ax, frame_index in zip(
        axes,
        range(group.decoded_start, group.decoded_end + 1),
        strict=True,
    ):
        rgb = np.asarray(
            Image.open(capture.root / "baseline_future_frames" / f"frame_{frame_index:03d}.png").convert("RGB")
        )
        ax.imshow(rgb)
        image = ax.imshow(
            heat,
            cmap="magma",
            vmin=0,
            vmax=vmax,
            alpha=0.56,
            interpolation="bilinear",
            extent=(0, rgb.shape[1], rgb.shape[0], 0),
        )
        ax.axvline(rgb.shape[1] / 2, color="cyan", linewidth=0.8)
        ax.set_title(f"generated frame {frame_index:03d}")
        ax.set_xticks([])
        ax.set_yticks([])
    assert image is not None
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.78, pad=0.01)
    fig.suptitle(
        f"chunk={capture.chunk} step={STEP:02d} {group.label} | "
        "one temporal latent covers four decoded future frames; heat is block mean",
        fontsize=13,
    )
    fig.savefig(output, dpi=150)
    plt.close(fig)


def write_outputs(captures: list[AlignedCapture], output_dir: Path, vmax: float) -> None:
    metric_rows: list[dict[str, float | int]] = []
    arrays: dict[str, np.ndarray] = {}
    for capture in captures:
        for group in GROUPS:
            probability = capture.aligned_probability[group.latent]
            raw = capture.aligned_raw[group.latent]
            mass = capture.aligned_frame_mass[group.latent]
            cross_mass = capture.cross_frame_mass[group.latent]
            arrays[f"chunk_{capture.chunk:03d}_L{group.latent}_spatial_probability"] = probability
            arrays[f"chunk_{capture.chunk:03d}_L{group.latent}_raw"] = raw
            for slot, block in enumerate(capture.blocks):
                flat = probability[slot].reshape(-1)
                top_count = max(1, math.ceil(flat.size * 0.10))
                top10 = float(np.partition(flat, flat.size - top_count)[-top_count:].sum())
                entropy = float(-np.sum(flat * np.log(flat + EPS)) / math.log(flat.size))
                peak = int(np.argmax(flat))
                peak_y, peak_x = divmod(peak, probability.shape[-1])
                metric_rows.append(
                    {
                        "chunk": capture.chunk,
                        "step": STEP,
                        "block": int(block),
                        "future_latent": group.latent,
                        "action_query_start": group.query_start,
                        "action_query_end_exclusive": group.query_end,
                        "decoded_frame_start": group.decoded_start,
                        "decoded_frame_end": group.decoded_end,
                        "aligned_raw_mass": float(mass[slot]),
                        "cross_raw_mass": float(cross_mass[slot]),
                        "aligned_fraction_of_two_future_latents": float(
                            mass[slot] / max(float(mass[slot] + cross_mass[slot]), EPS)
                        ),
                        "spatial_entropy": entropy,
                        "top10_percent_mass": top10,
                        "peak_y": peak_y,
                        "peak_x": peak_x,
                        "left_camera_mass": float(probability[slot, :, :7].sum()),
                        "right_camera_mass": float(probability[slot, :, 7:].sum()),
                        "spatial_sum": float(probability[slot].sum()),
                    }
                )
    np.savez_compressed(output_dir / "step02_aligned_spatial_maps.npz", **arrays)
    with (output_dir / "block_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)

    spatial_error = max(abs(float(row["spatial_sum"]) - 1.0) for row in metric_rows)
    manifest = {
        "analysis_type": "fastwam_joint_step02_action_group_aligned_future_latent_overlay",
        "step": STEP,
        "mapping": [
            {
                "future_latent": group.latent,
                "action_queries": [group.query_start, group.query_end - 1],
                "decoded_future_frames": [group.decoded_start, group.decoded_end],
                "representative_overlay_frame": group.decoded_end,
            }
            for group in GROUPS
        ],
        "normalization": "sum the 16 aligned action-query raw probabilities, then normalize over y,x within that future latent",
        "spatial_grid": [7, 14],
        "camera_layout": "two cameras concatenated horizontally; x=0..6 left, x=7..13 right",
        "shared_normalized_vmax_p995": vmax,
        "spatial_sum_error_max": spatial_error,
        "chunks": [capture.chunk for capture in captures],
    }
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = [
        "# FastWAM Joint Step 02：16-Action 对齐 Future Latent 空间 Attention",
        "",
        "## 固定设置",
        "",
        "- 只使用去噪 `step 02`，保留全部 30 个 MoT block。",
        "- L1：action query q0–q15，空间归一化后叠加到生成帧 001–004；30-block 主 overlay 使用最后一帧 004。",
        "- L2：action query q16–q31，空间归一化后叠加到生成帧 005–008；30-block 主 overlay 使用最后一帧 008。",
        "- 一个 temporal latent 对应四个解码 RGB 帧，所以另给四帧 contact sheet；它们共享同一 latent 空间图。",
        "",
        "## 数值定义",
        "",
        "对齐组先在 16 个 action query 上累加 raw attention probability，再在目标 future latent 的 `(y,x)` 内归一化到和为 1。",
        f"两个 chunk、两个 latent、30 个 block 的空间和最大误差为 `{spatial_error:.3e}`。",
        "",
        "## 输出",
        "",
        "- `spatial_block_grid/`：step 02 的 30-block latent 空间图。",
        "- `overlay_block_grid/`：每个 block 叠加到该 latent 组最后一张生成 RGB 帧。",
        "- `overlay_temporal_group/`：block-mean 空间图叠加到该 latent 对应的全部四张生成帧。",
        "- `block_metrics.csv`：aligned/cross latent mass、熵、top-10%、相机左右质量与峰值坐标。",
        "- `step02_aligned_spatial_maps.npz`：派生的 block-resolved 归一化空间数组。",
        "",
        "青色竖线是两路水平拼接相机的分界。Overlay 表示 latent patch 读取分布，不是像素级因果归因。",
    ]
    (output_dir / "report_cn.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    chunk_dirs = sorted(args.capture_root.glob("episode_*/chunk_*"))
    if len(chunk_dirs) != 2:
        raise RuntimeError(f"Expected exactly two chunk captures, found {len(chunk_dirs)}")
    captures = [load_aligned_capture(path) for path in chunk_dirs]
    all_probability = np.concatenate(
        [capture.aligned_probability[group.latent].reshape(-1) for capture in captures for group in GROUPS]
    )
    vmax = max(float(np.quantile(all_probability, 0.995)), EPS)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    for directory in ("spatial_block_grid", "overlay_block_grid", "overlay_temporal_group"):
        (output_dir / directory).mkdir()
    for capture in captures:
        for group in GROUPS:
            stem = f"chunk_{capture.chunk:03d}_step_{STEP:02d}_{group.label}"
            plot_block_grid(
                capture=capture,
                group=group,
                output=output_dir / "spatial_block_grid" / f"{stem}.png",
                vmax=vmax,
            )
            plot_overlay_grid(
                capture=capture,
                group=group,
                output=output_dir / "overlay_block_grid" / f"{stem}.png",
                vmax=vmax,
            )
            plot_temporal_group_contact_sheet(
                capture=capture,
                group=group,
                output=output_dir / "overlay_temporal_group" / f"{stem}.png",
                vmax=vmax,
            )
    write_outputs(captures, output_dir, vmax)
    print(json.dumps({"output_dir": str(output_dir), "shared_vmax": vmax}, indent=2))


if __name__ == "__main__":
    main()
