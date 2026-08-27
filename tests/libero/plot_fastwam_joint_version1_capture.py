#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPS = 1e-12
LATENTS = (
    {"name": "L1", "query": (0, 16), "frames": range(1, 5)},
    {"name": "L2", "query": (16, 32), "frames": range(5, 9)},
)


def _normalize(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(values.sum(axis=(-1, -2), keepdims=True), EPS)


def _load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _overlay_heat(rgb: np.ndarray, heat: np.ndarray, *, alpha: float = 0.55) -> np.ndarray:
    cmap = plt.get_cmap("magma")
    normalized = heat / max(float(heat.max()), EPS)
    color = (cmap(normalized)[..., :3] * 255).astype(np.uint8)
    color = np.asarray(Image.fromarray(color).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.BILINEAR))
    return np.clip((1.0 - alpha) * rgb + alpha * color, 0, 255).astype(np.uint8)


def _overlay_mask(rgb: np.ndarray, core: np.ndarray, stable: np.ndarray, *, alpha: float = 0.55) -> np.ndarray:
    labels = np.zeros(core.shape, dtype=np.uint8)
    labels[stable] = 1
    labels[core] = 2
    labels = np.asarray(
        Image.fromarray(labels).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)
    )
    result = rgb.astype(np.float32).copy()
    colors = {1: np.asarray([0, 220, 255], dtype=np.float32), 2: np.asarray([255, 40, 180], dtype=np.float32)}
    for label, color in colors.items():
        selected = labels == label
        result[selected] = (1.0 - alpha) * result[selected] + alpha * color
    return np.clip(result, 0, 255).astype(np.uint8)


def _plot_selected_grid(
    *,
    maps: np.ndarray,
    selected_blocks: list[int],
    qualities: np.ndarray,
    output: Path,
    title: str,
) -> None:
    vmax = float(np.quantile(maps, 0.995))
    fig, axes = plt.subplots(2, 6, figsize=(19, 6.8), constrained_layout=True)
    image = None
    for latent in range(2):
        for rank, block in enumerate(selected_blocks):
            ax = axes[latent, rank]
            image = ax.imshow(maps[rank, latent], cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
            ax.axvline(6.5, color="cyan", linewidth=0.7)
            ax.set_title(f"#{rank + 1} B{block} q={qualities[block]:.3e}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if rank == 0:
                ax.set_ylabel(f"L{latent + 1}")
    assert image is not None
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.78, pad=0.01)
    fig.suptitle(title)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def _plot_selected_overlay_grid(
    *,
    maps: np.ndarray,
    selected_blocks: list[int],
    frame_root: Path,
    output: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(2, 6, figsize=(19, 7.2), constrained_layout=True)
    for latent, latent_cfg in enumerate(LATENTS):
        frame_index = list(latent_cfg["frames"])[-1]
        rgb = _load_rgb(frame_root / f"frame_{frame_index:03d}.png")
        for rank, block in enumerate(selected_blocks):
            ax = axes[latent, rank]
            ax.imshow(_overlay_heat(rgb, maps[rank, latent]))
            ax.axvline(rgb.shape[1] / 2, color="cyan", linewidth=0.7)
            ax.set_title(f"#{rank + 1} B{block} → frame {frame_index:03d}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if rank == 0:
                ax.set_ylabel(str(latent_cfg["name"]))
    fig.suptitle(title)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def _save_mask_outputs(
    *,
    core_masks: np.ndarray,
    stable_mask: np.ndarray,
    sparse_frame_root: Path,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), constrained_layout=True)
    for latent in range(2):
        values = (core_masks[latent].reshape(7, 14), stable_mask.reshape(7, 14))
        union = values[0] | values[1]
        for column, (name, mask) in enumerate(zip(("Core19", "Stable25", "Union K44"), (*values, union))):
            axes[latent, column].imshow(mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[latent, column].axvline(6.5, color="cyan", linewidth=0.7)
            axes[latent, column].set_title(f"L{latent + 1} {name} | count={int(mask.sum())}")
            axes[latent, column].set_xticks([])
            axes[latent, column].set_yticks([])
    fig.suptitle("FastWAM Joint Version1 selected spatial tokens")
    fig.savefig(output_dir / "core_stable_union_masks.png", dpi=170)
    plt.close(fig)

    for latent, latent_cfg in enumerate(LATENTS):
        core = core_masks[latent].reshape(7, 14)
        stable = stable_mask.reshape(7, 14)
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), constrained_layout=True)
        for ax, frame_index in zip(axes, latent_cfg["frames"], strict=True):
            rgb = _load_rgb(sparse_frame_root / f"frame_{frame_index:03d}.png")
            ax.imshow(_overlay_mask(rgb, core, stable))
            ax.axvline(rgb.shape[1] / 2, color="white", linewidth=0.7)
            ax.set_title(f"{latent_cfg['name']} → sparse frame {frame_index:03d}")
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle("magenta=Core, cyan=Stable, uncolored=unselected")
        fig.savefig(output_dir / f"{latent_cfg['name']}_sparse_frames_token_overlay.png", dpi=170)
        plt.close(fig)


def plot_chunk(chunk_root: Path) -> Path:
    version1_root = chunk_root / "version1"
    summary = json.loads((version1_root / "version1_summary.json").read_text(encoding="utf-8"))
    with np.load(version1_root / "version1_masks_and_profiles.npz") as data:
        spatial_profiles = np.asarray(data["spatial_profiles"], dtype=np.float32).reshape(30, 2, 7, 14)
        quality = np.asarray(data["block_quality"], dtype=np.float32)
        selected = [int(value) for value in data["selected_blocks_ranked"].tolist()]
        core_masks = np.asarray(data["core_masks"], dtype=bool)
        stable_mask = np.asarray(data["stable_mask"], dtype=bool)

    output = chunk_root / "plots"
    output.mkdir(exist_ok=True)
    selected_step0 = spatial_profiles[selected]
    _plot_selected_grid(
        maps=selected_step0,
        selected_blocks=selected,
        qualities=quality,
        output=output / "step00_selected_top6_attention_heatmaps.png",
        title="Step 00 global B0-B29 profile | selected Top-6 Action→Future spatial probability",
    )
    _plot_selected_overlay_grid(
        maps=selected_step0,
        selected_blocks=selected,
        frame_root=chunk_root / "sparse_future_frames",
        output=output / "step00_selected_top6_attention_overlay_sparse_frames.png",
        title="Step 00 selected-block attention over Version1 sparse generated frames",
    )

    dense_root = chunk_root / "dense_step02_selected_blocks"
    with h5py.File(dense_root / "action_future_attention.h5", "r") as handle:
        score = np.asarray(handle["scores/head_mean_token_probability"][:], dtype=np.float32)
        block_axis = [int(value) for value in handle["axes/block"][:].tolist()]
        step_axis = [int(value) for value in handle["axes/step"][:].tolist()]
    if step_axis != [2]:
        raise RuntimeError(f"Expected dense reference step [2], got {step_axis}")
    block_to_slot = {block: slot for slot, block in enumerate(block_axis)}
    step02_maps = []
    for block in selected:
        block_score = score[0, block_to_slot[block]]
        step02_maps.append(
            np.stack(
                [
                    _normalize(block_score[0:16, 0].sum(axis=0)),
                    _normalize(block_score[16:32, 1].sum(axis=0)),
                ]
            )
        )
    step02_maps_array = np.stack(step02_maps)
    _plot_selected_grid(
        maps=step02_maps_array,
        selected_blocks=selected,
        qualities=quality,
        output=output / "step02_selected_top6_attention_heatmaps.png",
        title="Dense reference Step 02 | final selected Top-6 Action→Future spatial probability",
    )
    _plot_selected_overlay_grid(
        maps=step02_maps_array,
        selected_blocks=selected,
        frame_root=dense_root / "baseline_future_frames",
        output=output / "step02_selected_top6_attention_overlay_dense_frames.png",
        title="Dense reference Step 02 selected-block attention overlay",
    )
    _save_mask_outputs(
        core_masks=core_masks,
        stable_mask=stable_mask,
        sparse_frame_root=chunk_root / "sparse_future_frames",
        output_dir=output / "selected_token_overlay",
    )

    report = [
        "# FastWAM Joint Version1 mask and overlay\n",
        f"- task: `{summary['task_suite']}` task `{summary['task_id']}`",
        f"- episode/chunk: `{summary['episode']}/{summary['chunk']}`",
        f"- selected Top-6 blocks (quality rank): `{selected}`",
        "- Step 00 uses the actual global B0-B29 profile that generated Core19+Stable25.",
        "- Step 02 is a same-seed dense reference and is not used as the environment action.",
        "- Heatmaps are normalized within each future latent; execution selection uses raw complete-softmax mass.",
        "- Token overlays: magenta=Core, cyan=Stable; the same latent mask covers four decoded RGB frames.",
    ]
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("capture_root", type=Path)
    args = parser.parse_args()
    chunk_roots = sorted(args.capture_root.glob("episode_*/chunk_*"))
    if not chunk_roots:
        raise FileNotFoundError(f"No episode_*/chunk_* captures under {args.capture_root}")
    for chunk_root in chunk_roots:
        print(plot_chunk(chunk_root))


if __name__ == "__main__":
    main()
