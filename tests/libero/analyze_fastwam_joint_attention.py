#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPS = 1e-12


@dataclass
class Capture:
    chunk: int
    root: Path
    score: np.ndarray
    per_head_mass: np.ndarray
    steps: np.ndarray
    blocks: np.ndarray
    queries: np.ndarray
    future_latents: np.ndarray
    ys: np.ndarray
    xs: np.ndarray
    timesteps: np.ndarray
    spatial_probability: np.ndarray
    frame_mass: np.ndarray
    collective_spatial_probability: np.ndarray
    equal_query_spatial_probability: np.ndarray
    raw_action_mean: np.ndarray


def safe_quantile(values: np.ndarray, quantile: float = 0.995) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise RuntimeError("No finite values available for color scale")
    value = float(np.quantile(finite, quantile))
    return max(value, float(finite.max()) * 1e-6, EPS)


def load_capture(chunk_dir: Path) -> Capture:
    validation = json.loads((chunk_dir / "validation.json").read_text(encoding="utf-8"))
    chunk = int(validation["chunk"])
    with h5py.File(chunk_dir / "action_future_attention.h5", "r") as h:
        score = np.asarray(h["scores/head_mean_token_probability"][:], dtype=np.float32)
        per_head_mass = np.asarray(h["scores/per_head_frame_mass"][:], dtype=np.float32)
        steps = np.asarray(h["axes/step"][:], dtype=np.int32)
        blocks = np.asarray(h["axes/block"][:], dtype=np.int32)
        queries = np.asarray(h["axes/action_query"][:], dtype=np.int32)
        future_latents = np.asarray(h["axes/future_latent"][:], dtype=np.int32)
        ys = np.asarray(h["axes/spatial_y"][:], dtype=np.int32)
        xs = np.asarray(h["axes/spatial_x"][:], dtype=np.int32)
        timesteps = np.asarray(h["metadata/timestep_video_action"][:], dtype=np.float32)

    expected_score = (
        len(steps),
        len(blocks),
        len(queries),
        len(future_latents),
        len(ys),
        len(xs),
    )
    expected_mass = (
        len(steps),
        len(blocks),
        per_head_mass.shape[2],
        len(queries),
        len(future_latents),
    )
    if score.shape != expected_score or per_head_mass.shape != expected_mass:
        raise RuntimeError(
            f"chunk={chunk}: unexpected shapes score={score.shape}, mass={per_head_mass.shape}"
        )
    if not np.isfinite(score).all() or not np.isfinite(per_head_mass).all():
        raise RuntimeError(f"chunk={chunk}: NaN/Inf in capture")

    frame_mass = score.sum(axis=(-1, -2))
    mass_error = float(np.max(np.abs(frame_mass - per_head_mass.mean(axis=2))))
    if mass_error > 2e-6:
        raise RuntimeError(f"chunk={chunk}: head-mean/frame-mass mismatch {mass_error}")
    spatial_probability = score / np.maximum(frame_mass[..., None, None], EPS)
    spatial_sum_error = float(
        np.max(np.abs(spatial_probability.sum(axis=(-1, -2)) - 1.0))
    )
    if spatial_sum_error > 2e-5:
        raise RuntimeError(f"chunk={chunk}: latent spatial normalization error {spatial_sum_error}")

    # Collective action mass: sum raw mass over action queries, then normalize
    # inside each future latent. Equal-query view is retained as a supplement.
    action_sum = score.sum(axis=2)
    collective = action_sum / np.maximum(action_sum.sum(axis=(-1, -2), keepdims=True), EPS)
    equal_query = spatial_probability.mean(axis=2)
    raw_action_mean = score.mean(axis=2)
    for name, value in {
        "collective": collective,
        "equal_query": equal_query,
    }.items():
        error = float(np.max(np.abs(value.sum(axis=(-1, -2)) - 1.0)))
        if error > 2e-5:
            raise RuntimeError(f"chunk={chunk}: {name} spatial sum error {error}")

    return Capture(
        chunk=chunk,
        root=chunk_dir,
        score=score,
        per_head_mass=per_head_mass,
        steps=steps,
        blocks=blocks,
        queries=queries,
        future_latents=future_latents,
        ys=ys,
        xs=xs,
        timesteps=timesteps,
        spatial_probability=spatial_probability,
        frame_mass=frame_mass,
        collective_spatial_probability=collective,
        equal_query_spatial_probability=equal_query,
        raw_action_mean=raw_action_mean,
    )


def plot_spatial_atlas(
    *,
    values: np.ndarray,
    steps: np.ndarray,
    blocks: np.ndarray,
    future_latent: int,
    chunk: int | str,
    title_kind: str,
    output: Path,
    vmin: float,
    vmax: float,
    cmap: str,
    camera_seam: float | None,
) -> None:
    rows, cols = values.shape[:2]
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(max(18, cols * 1.35), max(7, rows * 1.25)),
        squeeze=False,
        constrained_layout=True,
    )
    image = None
    for row in range(rows):
        for col in range(cols):
            ax = axes[row, col]
            image = ax.imshow(values[row, col], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            if camera_seam is not None:
                ax.axvline(camera_seam - 0.5, color="cyan", linewidth=0.35, alpha=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"B{int(blocks[col])}", fontsize=7, pad=1)
            if col == 0:
                ax.set_ylabel(f"s{int(steps[row])}", fontsize=7, rotation=0, labelpad=10, va="center")
    assert image is not None
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.55, pad=0.004)
    fig.suptitle(
        f"chunk={chunk} L{future_latent} | {title_kind} | rows=denoise step, cols=MoT block",
        fontsize=12,
    )
    fig.savefig(output, dpi=120)
    plt.close(fig)


def plot_frame_mass(capture: Capture, output: Path) -> None:
    mean_query_mass = capture.frame_mass.mean(axis=2)
    fig, axes = plt.subplots(1, len(capture.future_latents), figsize=(6 * len(capture.future_latents), 5), squeeze=False)
    for index, latent in enumerate(capture.future_latents):
        ax = axes[0, index]
        image = ax.imshow(mean_query_mass[:, :, index], cmap="viridis", aspect="auto")
        ax.set_title(f"chunk={capture.chunk} L{int(latent)} raw frame mass")
        ax.set_xlabel("block")
        ax.set_ylabel("denoise step")
        ax.set_xticks(np.arange(len(capture.blocks))[:: max(1, len(capture.blocks) // 10)])
        ax.set_xticklabels(capture.blocks[:: max(1, len(capture.blocks) // 10)])
        ax.set_yticks(np.arange(len(capture.steps)))
        ax.set_yticklabels(capture.steps)
        fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def write_report(
    captures: list[Capture],
    output_dir: Path,
    color_scales: dict[str, float],
) -> None:
    rows = []
    for capture in captures:
        spatial_error = float(
            np.max(np.abs(capture.spatial_probability.sum(axis=(-1, -2)) - 1.0))
        )
        paired = json.loads((capture.root / "paired_validation.json").read_text(encoding="utf-8"))
        action_validation = paired["capture_is_read_only"]["action"]
        rows.append(
            {
                "chunk": capture.chunk,
                "score_shape": list(capture.score.shape),
                "per_head_mass_shape": list(capture.per_head_mass.shape),
                "latent_spatial_sum_error_max": spatial_error,
                "paired_action_max_absolute_error": action_validation["max_absolute_error"],
                "paired_action_relative_l2": action_validation["relative_l2"],
            }
        )
    manifest = {
        "analysis_type": "fastwam_joint_action_to_future_latent_spatial_attention",
        "normalization": {
            "raw": "S = mean_head(P_all[action_query, future_latent_token])",
            "frame_mass": "F = sum_yx(S)",
            "per_query_spatial": "P_spatial = S / F; sum_yx(P_spatial)=1",
            "collective_action_map": "sum_q(S) / sum_qyx(S)",
            "softmax_denominator": "all keys allowed by the live FastWAM Joint attention mask",
        },
        "captures": rows,
        "color_scales": color_scales,
    }
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = [
        "# FastWAM Joint：Action → Future Latent 空间 Attention Mass",
        "",
        "## 定义",
        "",
        "完整允许 key 上先做 attention softmax；softmax 后截取 action query → future-video latent。",
        "原始 `S` 对 attention head 求均值；随后对每个 chunk/step/block/action-query/future-latent 在 `(y,x)` 内归一化：",
        "`P_spatial = S / sum_yx(S)`，因此每张 latent 空间图之和为 1。",
        "主图 collective action map 为 `sum_q(S) / sum_qyx(S)`；raw mass 图与 frame mass 图用于保留绝对读取强度。",
        "",
        "## 校验",
        "",
    ]
    for row in rows:
        report.append(
            f"- chunk {row['chunk']}: score shape={row['score_shape']}，"
            f"空间归一化最大误差={row['latent_spatial_sum_error_max']:.3e}，"
            f"paired action max abs diff={row['paired_action_max_absolute_error']:.3e}。"
        )
    report += [
        "",
        "## 图",
        "",
        "- `normalized_collective/`：主结果；每个 chunk/future latent 一张，行是去噪步，列是 block。",
        "- `normalized_equal_query/`：每个 action query 先独立空间归一化，再等权平均。",
        "- `raw_action_mean/`：未做 future-latent 空间归一化的原始 attention mass。",
        "- `chunk_difference/`：两个 chunk 的 collective spatial probability 差值。",
        "- `frame_mass/`：action 对各 future latent 的原始总读取质量。",
        "",
        "青色竖线表示两路水平拼接相机的 latent 空间分界。Attention 是读取分布，不等价于因果重要性。",
    ]
    (output_dir / "report_cn.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    chunk_dirs = sorted(args.capture_root.glob("episode_*/chunk_*"))
    if len(chunk_dirs) != 2:
        raise RuntimeError(f"Expected exactly two chunk captures, found {len(chunk_dirs)} under {args.capture_root}")
    captures = [load_capture(path) for path in chunk_dirs]
    reference_shape = captures[0].score.shape
    if any(capture.score.shape != reference_shape for capture in captures[1:]):
        raise RuntimeError("Two chunks have different capture geometry")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    for name in (
        "normalized_collective",
        "normalized_equal_query",
        "raw_action_mean",
        "chunk_difference",
        "frame_mass",
    ):
        (output_dir / name).mkdir()

    normalized_all = np.concatenate(
        [capture.collective_spatial_probability.reshape(-1) for capture in captures]
    )
    equal_all = np.concatenate(
        [capture.equal_query_spatial_probability.reshape(-1) for capture in captures]
    )
    raw_all = np.concatenate([capture.raw_action_mean.reshape(-1) for capture in captures])
    normalized_vmax = safe_quantile(normalized_all)
    equal_query_vmax = safe_quantile(equal_all)
    raw_vmax = safe_quantile(raw_all)
    differences = captures[1].collective_spatial_probability - captures[0].collective_spatial_probability
    difference_vmax = safe_quantile(np.abs(differences))
    camera_seam = len(captures[0].xs) / 2.0

    for capture in captures:
        for latent_slot, latent in enumerate(capture.future_latents):
            plot_spatial_atlas(
                values=capture.collective_spatial_probability[:, :, latent_slot],
                steps=capture.steps,
                blocks=capture.blocks,
                future_latent=int(latent),
                chunk=capture.chunk,
                title_kind="within-latent normalized collective action mass",
                output=output_dir / "normalized_collective" / f"chunk_{capture.chunk:03d}_L{int(latent)}.png",
                vmin=0,
                vmax=normalized_vmax,
                cmap="magma",
                camera_seam=camera_seam,
            )
            plot_spatial_atlas(
                values=capture.equal_query_spatial_probability[:, :, latent_slot],
                steps=capture.steps,
                blocks=capture.blocks,
                future_latent=int(latent),
                chunk=capture.chunk,
                title_kind="within-latent normalized equal-query mean",
                output=output_dir / "normalized_equal_query" / f"chunk_{capture.chunk:03d}_L{int(latent)}.png",
                vmin=0,
                vmax=equal_query_vmax,
                cmap="magma",
                camera_seam=camera_seam,
            )
            plot_spatial_atlas(
                values=capture.raw_action_mean[:, :, latent_slot],
                steps=capture.steps,
                blocks=capture.blocks,
                future_latent=int(latent),
                chunk=capture.chunk,
                title_kind="raw head/action-mean attention probability",
                output=output_dir / "raw_action_mean" / f"chunk_{capture.chunk:03d}_L{int(latent)}.png",
                vmin=0,
                vmax=raw_vmax,
                cmap="magma",
                camera_seam=camera_seam,
            )
        plot_frame_mass(capture, output_dir / "frame_mass" / f"chunk_{capture.chunk:03d}.png")

    for latent_slot, latent in enumerate(captures[0].future_latents):
        plot_spatial_atlas(
            values=differences[:, :, latent_slot],
            steps=captures[0].steps,
            blocks=captures[0].blocks,
            future_latent=int(latent),
            chunk=f"{captures[1].chunk}-{captures[0].chunk}",
            title_kind="collective spatial probability difference",
            output=output_dir / "chunk_difference" / f"chunk_{captures[1].chunk:03d}_minus_{captures[0].chunk:03d}_L{int(latent)}.png",
            vmin=-difference_vmax,
            vmax=difference_vmax,
            cmap="coolwarm",
            camera_seam=camera_seam,
        )

    color_scales = {
        "normalized_collective_p995_vmax": normalized_vmax,
        "normalized_equal_query_p995_vmax": equal_query_vmax,
        "raw_p995_vmax": raw_vmax,
        "chunk_difference_abs_p995_vmax": difference_vmax,
    }
    write_report(captures, output_dir, color_scales)
    print(json.dumps({"output_dir": str(output_dir), "color_scales": color_scales}, indent=2))


if __name__ == "__main__":
    main()
