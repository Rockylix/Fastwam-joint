#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex
import matplotlib.pyplot as plt


EPS = 1e-12
PALETTE = ("#FFF7D6", "#FFD166", "#F97316", "#B30000")
COLORMAP = LinearSegmentedColormap.from_list("fastwam_paper_attention", PALETTE, N=256)


@dataclass(frozen=True)
class ActionMapping:
    action: int
    latent: int
    decoded_frame: int


@dataclass
class Capture:
    suite: str
    root: Path
    task_id: int
    task_description: str
    episode: int
    chunk: int
    blocks: np.ndarray
    actions: np.ndarray
    latents: np.ndarray
    timestep_video: float
    timestep_action: float
    probability: np.ndarray
    raw_aligned: np.ndarray
    aligned_mass: np.ndarray
    other_mass: np.ndarray
    validation: dict
    paired_validation: dict


def action_mapping(action: int) -> ActionMapping:
    if action < 0 or action >= 32:
        raise ValueError(f"Expected action query 0..31, got {action}")
    if action < 16:
        return ActionMapping(action=action, latent=1, decoded_frame=4)
    return ActionMapping(action=action, latent=2, decoded_frame=8)


def parse_capture_spec(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Capture must be SUITE=/path/to/chunk_dir")
    suite, raw_path = value.split("=", 1)
    suite = suite.strip()
    path = Path(raw_path).expanduser().resolve()
    if not suite or not path.is_dir():
        raise argparse.ArgumentTypeError(f"Invalid capture spec {value!r}")
    return suite, path


def load_capture(suite: str, root: Path, step: int) -> Capture:
    validation = json.loads((root / "validation.json").read_text(encoding="utf-8"))
    paired_path = root / "paired_validation.json"
    paired = json.loads(paired_path.read_text(encoding="utf-8"))
    readonly = paired.get("capture_is_read_only", {})
    for output_name in ("action", "video"):
        output = readonly.get(output_name)
        if output is None or not bool(output.get("finite", False)):
            raise RuntimeError(f"{suite}: missing finite read-only validation for {output_name}")
        if float(output.get("max_absolute_error", math.inf)) != 0.0:
            raise RuntimeError(f"{suite}: capture changed {output_name}: {output}")

    with h5py.File(root / "action_future_attention.h5", "r") as handle:
        score = np.asarray(handle["scores/head_mean_token_probability"][:], dtype=np.float32)
        steps = np.asarray(handle["axes/step"][:], dtype=np.int32)
        blocks = np.asarray(handle["axes/block"][:], dtype=np.int32)
        actions = np.asarray(handle["axes/action_query"][:], dtype=np.int32)
        latents = np.asarray(handle["axes/future_latent"][:], dtype=np.int32)
        timesteps = np.asarray(handle["metadata/timestep_video_action"][:], dtype=np.float32)

    if not np.array_equal(blocks, np.arange(30)):
        raise RuntimeError(f"{suite}: expected B0-B29, got {blocks.tolist()}")
    if not np.array_equal(actions, np.arange(32)):
        raise RuntimeError(f"{suite}: expected q0-q31, got {actions.tolist()}")
    if not np.array_equal(latents, np.asarray([1, 2], dtype=np.int32)):
        raise RuntimeError(f"{suite}: expected future latent L1,L2, got {latents.tolist()}")
    step_slots = np.flatnonzero(steps == int(step))
    if len(step_slots) != 1:
        raise RuntimeError(f"{suite}: denoise step {step} not found exactly once in {steps.tolist()}")
    step_slot = int(step_slots[0])
    step_score = score[step_slot]
    if step_score.shape != (30, 32, 2, 7, 14):
        raise RuntimeError(f"{suite}: unexpected attention shape {step_score.shape}")

    raw_aligned = np.empty((30, 32, 7, 14), dtype=np.float32)
    aligned_mass = np.empty((30, 32), dtype=np.float32)
    other_mass = np.empty((30, 32), dtype=np.float32)
    for action in actions:
        mapping = action_mapping(int(action))
        latent_slot = int(np.flatnonzero(latents == mapping.latent)[0])
        other_slot = 1 - latent_slot
        raw = step_score[:, int(action), latent_slot]
        raw_aligned[:, int(action)] = raw
        aligned_mass[:, int(action)] = raw.sum(axis=(-1, -2))
        other_mass[:, int(action)] = step_score[:, int(action), other_slot].sum(axis=(-1, -2))
    probability = raw_aligned / np.maximum(aligned_mass[..., None, None], EPS)
    sum_error = float(np.max(np.abs(probability.sum(axis=(-1, -2)) - 1.0)))
    if not bool(np.isfinite(probability).all()) or sum_error > 2e-5:
        raise RuntimeError(f"{suite}: within-latent spatial normalization error {sum_error}")

    return Capture(
        suite=suite,
        root=root,
        task_id=int(validation["task_id"]),
        task_description=str(validation["task_description"]),
        episode=int(validation["episode"]),
        chunk=int(validation["chunk"]),
        blocks=blocks,
        actions=actions,
        latents=latents,
        timestep_video=float(timesteps[step_slot, 0]),
        timestep_action=float(timesteps[step_slot, 1]),
        probability=probability,
        raw_aligned=raw_aligned,
        aligned_mass=aligned_mass,
        other_mass=other_mass,
        validation=validation,
        paired_validation=paired,
    )


def rgba_heatmap(values: np.ndarray, vmax: float, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    scaled = np.clip(values / max(vmax, EPS), 0.0, 1.0)
    rgba = (COLORMAP(scaled) * 255.0).round().astype(np.uint8)
    color = np.asarray(Image.fromarray(rgba[..., :3], mode="RGB").resize(size, Image.Resampling.BILINEAR))
    intensity = np.asarray(
        Image.fromarray((scaled * 255.0).round().astype(np.uint8), mode="L").resize(
            size, Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0
    return color, intensity


def make_overlay(
    rgb: np.ndarray,
    values: np.ndarray,
    *,
    vmax: float,
    alpha_max: float,
    alpha_gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    heat, intensity = rgba_heatmap(values, vmax, (rgb.shape[1], rgb.shape[0]))
    alpha = alpha_max * np.power(intensity, alpha_gamma)
    overlay = rgb.astype(np.float32) * (1.0 - alpha[..., None]) + heat.astype(np.float32) * alpha[..., None]
    return np.clip(overlay, 0, 255).round().astype(np.uint8), heat


def labeled_contact_sheet(
    images: list[tuple[str, Path]],
    *,
    columns: int,
    output: Path,
    title: str,
) -> None:
    if not images:
        raise ValueError("Contact sheet requires at least one image")
    thumb_w, thumb_h = 224, 112
    label_h, title_h = 22, 30
    rows = math.ceil(len(images) / columns)
    canvas = Image.new("RGB", (columns * thumb_w, title_h + rows * (thumb_h + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), title, fill="black")
    for index, (label, path) in enumerate(images):
        row, col = divmod(index, columns)
        x = col * thumb_w
        y = title_h + row * (thumb_h + label_h)
        image = Image.open(path).convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        canvas.paste(image, (x, y))
        draw.text((x + 5, y + thumb_h + 4), label, fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, compress_level=4)


def save_shared_colorbar(output_root: Path, vmax: float) -> None:
    figure, axis = plt.subplots(figsize=(6.0, 0.9), constrained_layout=True)
    mappable = ScalarMappable(norm=Normalize(vmin=0.0, vmax=vmax), cmap=COLORMAP)
    colorbar = figure.colorbar(mappable, cax=axis, orientation="horizontal")
    colorbar.set_label("Within-future-latent normalized attention mass")
    figure.savefig(output_root / "shared_colorbar.png", dpi=300, transparent=True)
    figure.savefig(output_root / "shared_colorbar.pdf", transparent=True)
    plt.close(figure)


def spatial_metrics(values: np.ndarray) -> dict[str, float | int]:
    flat = values.reshape(-1)
    top_count = max(1, math.ceil(flat.size * 0.10))
    peak = int(np.argmax(flat))
    peak_y, peak_x = divmod(peak, values.shape[-1])
    return {
        "spatial_sum": float(flat.sum()),
        "spatial_entropy_normalized": float(-np.sum(flat * np.log(flat + EPS)) / math.log(flat.size)),
        "top10_percent_mass": float(np.partition(flat, flat.size - top_count)[-top_count:].sum()),
        "peak_y": peak_y,
        "peak_x": peak_x,
        "camera_left_mass": float(values[:, :7].sum()),
        "camera_right_mass": float(values[:, 7:].sum()),
    }


def render_capture(
    capture: Capture,
    *,
    output_root: Path,
    step: int,
    vmax: float,
    alpha_max: float,
    alpha_gamma: float,
) -> list[dict[str, str | float | int]]:
    suite_root = output_root / capture.suite
    source_frames = capture.root / "baseline_future_frames"
    decoded_root = suite_root / "decoded_future_frames"
    decoded_root.mkdir(parents=True)
    for frame_index in range(9):
        shutil.copy2(source_frames / f"frame_{frame_index:03d}.png", decoded_root / f"frame_{frame_index:03d}.png")

    np.savez_compressed(
        suite_root / "step02_action_aligned_spatial_maps.npz",
        probability=capture.probability,
        raw_aligned_attention=capture.raw_aligned,
        aligned_future_latent_mass=capture.aligned_mass,
        other_future_latent_mass=capture.other_mass,
        blocks=capture.blocks,
        actions=capture.actions,
        future_latents=capture.latents,
    )

    metrics: list[dict[str, str | float | int]] = []
    overlay_paths: dict[tuple[int, int], Path] = {}
    for action in capture.actions:
        mapping = action_mapping(int(action))
        rgb = np.asarray(Image.open(source_frames / f"frame_{mapping.decoded_frame:03d}.png").convert("RGB"))
        action_overlay_images: list[tuple[str, Path]] = []
        for block_slot, block in enumerate(capture.blocks):
            values = capture.probability[block_slot, int(action)]
            stem = f"B{int(block):02d}_q{int(action):02d}_L{mapping.latent}_frame{mapping.decoded_frame:03d}"
            relative = Path(f"L{mapping.latent}") / f"q{int(action):02d}" / f"{stem}.png"
            heat_path = suite_root / "heatmaps" / relative
            overlay_path = suite_root / "overlays" / relative
            heat_path.parent.mkdir(parents=True, exist_ok=True)
            overlay_path.parent.mkdir(parents=True, exist_ok=True)
            overlay, heat = make_overlay(
                rgb,
                values,
                vmax=vmax,
                alpha_max=alpha_max,
                alpha_gamma=alpha_gamma,
            )
            Image.fromarray(heat, mode="RGB").save(heat_path, compress_level=4)
            Image.fromarray(overlay, mode="RGB").save(overlay_path, compress_level=4)
            overlay_paths[(int(block), int(action))] = overlay_path
            action_overlay_images.append((f"B{int(block):02d}", overlay_path))
            raw_mass = float(capture.aligned_mass[block_slot, int(action)])
            other_mass = float(capture.other_mass[block_slot, int(action)])
            metrics.append(
                {
                    "suite": capture.suite,
                    "task_id": capture.task_id,
                    "episode": capture.episode,
                    "chunk": capture.chunk,
                    "step": step,
                    "block": int(block),
                    "action_query": int(action),
                    "future_latent": mapping.latent,
                    "decoded_frame": mapping.decoded_frame,
                    "aligned_raw_mass": raw_mass,
                    "other_raw_mass": other_mass,
                    "aligned_fraction_of_future_mass": raw_mass / max(raw_mass + other_mass, EPS),
                    **spatial_metrics(values),
                    "heatmap": str(heat_path.relative_to(output_root)),
                    "overlay": str(overlay_path.relative_to(output_root)),
                }
            )
        labeled_contact_sheet(
            action_overlay_images,
            columns=6,
            output=suite_root
            / "contact_sheets_by_action"
            / f"q{int(action):02d}_L{mapping.latent}_all_blocks.png",
            title=f"{capture.suite} task{capture.task_id} step{step:02d} q{int(action):02d} -> L{mapping.latent}",
        )

    for block in capture.blocks:
        for latent, action_range in ((1, range(0, 16)), (2, range(16, 32))):
            images = [(f"q{action:02d}", overlay_paths[(int(block), action)]) for action in action_range]
            labeled_contact_sheet(
                images,
                columns=4,
                output=suite_root
                / "contact_sheets_by_block"
                / f"B{int(block):02d}_L{latent}_all_actions.png",
                title=f"{capture.suite} task{capture.task_id} step{step:02d} B{int(block):02d} L{latent}",
            )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="append", type=parse_capture_spec, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, default=2)
    parser.add_argument("--vmax-quantile", type=float, default=0.995)
    parser.add_argument("--alpha-max", type=float, default=0.72)
    parser.add_argument("--alpha-gamma", type=float, default=0.65)
    args = parser.parse_args()
    if not 0.0 < args.vmax_quantile <= 1.0:
        raise ValueError("--vmax-quantile must be in (0,1]")
    if not 0.0 <= args.alpha_max <= 1.0 or args.alpha_gamma <= 0.0:
        raise ValueError("Invalid overlay alpha parameters")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    captures = [load_capture(suite, path, args.step) for suite, path in args.capture]
    suites = [capture.suite for capture in captures]
    if len(set(suites)) != len(suites):
        raise ValueError(f"Duplicate suite captures: {suites}")
    all_values = np.concatenate([capture.probability.reshape(-1) for capture in captures])
    vmax = max(float(np.quantile(all_values, args.vmax_quantile)), EPS)

    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True)
    save_shared_colorbar(output_root, vmax)
    all_metrics: list[dict[str, str | float | int]] = []
    for capture in captures:
        (output_root / capture.suite).mkdir()
        all_metrics.extend(
            render_capture(
                capture,
                output_root=output_root,
                step=args.step,
                vmax=vmax,
                alpha_max=args.alpha_max,
                alpha_gamma=args.alpha_gamma,
            )
        )

    metrics_path = output_root / "attention_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_metrics[0].keys()))
        writer.writeheader()
        writer.writerows(all_metrics)

    spatial_error = max(abs(float(row["spatial_sum"]) - 1.0) for row in all_metrics)
    cmap_endpoints = (to_hex(COLORMAP(0.0), keep_alpha=False).upper(), to_hex(COLORMAP(1.0), keep_alpha=False).upper())
    if cmap_endpoints != (PALETTE[0], PALETTE[-1]):
        raise RuntimeError(f"Colormap endpoints changed: {cmap_endpoints}")
    manifest = {
        "schema_version": 1,
        "analysis": "FastWAM Joint dense baseline action-query to aligned future-latent spatial attention",
        "step": int(args.step),
        "blocks": list(range(30)),
        "action_mapping": {
            "q00-q15": {"future_latent": 1, "representative_decoded_frame": 4},
            "q16-q31": {"future_latent": 2, "representative_decoded_frame": 8},
        },
        "attention_definition": "mean over heads after complete allowed-key softmax; then select aligned future latent",
        "spatial_normalization": "independent for every suite/block/action within its aligned 7x14 future latent; sum_yx=1",
        "camera_layout": "two 224x224 cameras concatenated horizontally; latent x0-x6 left, x7-x13 right",
        "colormap_anchors": list(PALETTE),
        "shared_scale": {"vmin": 0.0, "vmax": vmax, "quantile": args.vmax_quantile},
        "overlay_alpha": {"max": args.alpha_max, "gamma": args.alpha_gamma, "formula": "max*(clipped_heat/vmax)^gamma"},
        "spatial_sum_error_max": spatial_error,
        "captures": [
            {
                "suite": capture.suite,
                "task_id": capture.task_id,
                "task_description": capture.task_description,
                "episode": capture.episode,
                "chunk": capture.chunk,
                "source": str(capture.root),
                "timestep_video": capture.timestep_video,
                "timestep_action": capture.timestep_action,
                "capture_read_only": capture.paired_validation["capture_is_read_only"],
            }
            for capture in captures
        ],
        "output_counts": {
            "metrics_rows": len(all_metrics),
            "individual_heatmaps": len(all_metrics),
            "individual_overlays": len(all_metrics),
            "by_action_contact_sheets": 32 * len(captures),
            "by_block_contact_sheets": 60 * len(captures),
            "shared_colorbars": 2,
        },
        "interpretation_boundary": "Attention overlay is a latent token read distribution, not pixel-level causal attribution.",
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output_root), **manifest["output_counts"], "vmax": vmax}, indent=2))


if __name__ == "__main__":
    main()
