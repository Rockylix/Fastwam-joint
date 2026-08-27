#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from analyze_fastwam_joint_paper_attention import (
    EPS,
    PALETTE,
    labeled_contact_sheet,
    make_overlay,
    rgba_heatmap,
    save_shared_colorbar,
    spatial_metrics,
)


GROUPS = (
    {"latent": 1, "query_start": 0, "query_end": 16, "decoded_frame": 4},
    {"latent": 2, "query_start": 16, "query_end": 32, "decoded_frame": 8},
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vmax-quantile", type=float, default=0.995)
    parser.add_argument("--alpha-max", type=float, default=0.72)
    parser.add_argument("--alpha-gamma", type=float, default=0.65)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    suites = ("libero_spatial", "libero_object", "libero_goal")
    derived: dict[str, dict[str, np.ndarray]] = {}
    all_probability = []
    for suite in suites:
        source = np.load(args.paper_root / suite / "step02_action_aligned_spatial_maps.npz")
        raw_action = np.asarray(source["raw_aligned_attention"], dtype=np.float32)
        aligned_action_mass = np.asarray(source["aligned_future_latent_mass"], dtype=np.float32)
        other_action_mass = np.asarray(source["other_future_latent_mass"], dtype=np.float32)
        if raw_action.shape != (30, 32, 7, 14):
            raise RuntimeError(f"{suite}: unexpected raw aligned attention shape {raw_action.shape}")
        probability = np.empty((30, 2, 7, 14), dtype=np.float32)
        raw = np.empty_like(probability)
        aligned_mass = np.empty((30, 2), dtype=np.float32)
        other_mass = np.empty((30, 2), dtype=np.float32)
        for latent_slot, group in enumerate(GROUPS):
            query_slice = slice(group["query_start"], group["query_end"])
            raw[:, latent_slot] = raw_action[:, query_slice].sum(axis=1)
            aligned_mass[:, latent_slot] = aligned_action_mass[:, query_slice].sum(axis=1)
            other_mass[:, latent_slot] = other_action_mass[:, query_slice].sum(axis=1)
            probability[:, latent_slot] = raw[:, latent_slot] / np.maximum(
                aligned_mass[:, latent_slot, None, None], EPS
            )
        error = float(np.max(np.abs(probability.sum(axis=(-1, -2)) - 1.0)))
        if error > 2e-5 or not bool(np.isfinite(probability).all()):
            raise RuntimeError(f"{suite}: latent-block spatial normalization error {error}")
        derived[suite] = {
            "probability": probability,
            "raw": raw,
            "aligned_mass": aligned_mass,
            "other_mass": other_mass,
        }
        all_probability.append(probability.reshape(-1))

    shared_vmax = max(float(np.quantile(np.concatenate(all_probability), args.vmax_quantile)), EPS)
    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True)
    save_shared_colorbar(output_root, shared_vmax)
    metric_rows: list[dict[str, str | float | int]] = []

    for suite in suites:
        suite_root = output_root / suite
        suite_root.mkdir()
        data = derived[suite]
        np.savez_compressed(
            suite_root / "step02_latent_block_spatial_maps.npz",
            probability=data["probability"],
            raw_action_group_attention=data["raw"],
            aligned_future_latent_mass=data["aligned_mass"],
            other_future_latent_mass=data["other_mass"],
            blocks=np.arange(30, dtype=np.int32),
            future_latents=np.asarray([1, 2], dtype=np.int32),
        )
        decoded_root = args.paper_root / suite / "decoded_future_frames"
        for latent_slot, group in enumerate(GROUPS):
            latent = int(group["latent"])
            query_start = int(group["query_start"])
            query_end = int(group["query_end"])
            decoded_frame = int(group["decoded_frame"])
            rgb = np.asarray(Image.open(decoded_root / f"frame_{decoded_frame:03d}.png").convert("RGB"))
            contact_images: list[tuple[str, Path]] = []
            for block in range(30):
                values = data["probability"][block, latent_slot]
                stem = (
                    f"B{block:02d}_L{latent}_q{query_start:02d}-{query_end - 1:02d}_"
                    f"frame{decoded_frame:03d}"
                )
                heat_path = suite_root / "heatmaps" / f"L{latent}" / f"{stem}.png"
                overlay_path = suite_root / "overlays" / f"L{latent}" / f"{stem}.png"
                heat_path.parent.mkdir(parents=True, exist_ok=True)
                overlay_path.parent.mkdir(parents=True, exist_ok=True)
                overlay, heat = make_overlay(
                    rgb,
                    values,
                    vmax=shared_vmax,
                    alpha_max=args.alpha_max,
                    alpha_gamma=args.alpha_gamma,
                )
                Image.fromarray(heat, mode="RGB").save(heat_path, compress_level=4)
                Image.fromarray(overlay, mode="RGB").save(overlay_path, compress_level=4)
                contact_images.append((f"B{block:02d}", overlay_path))
                aligned_mass = float(data["aligned_mass"][block, latent_slot])
                other_mass = float(data["other_mass"][block, latent_slot])
                metric_rows.append(
                    {
                        "suite": suite,
                        "step": 2,
                        "block": block,
                        "future_latent": latent,
                        "action_query_start": query_start,
                        "action_query_end_exclusive": query_end,
                        "decoded_frame": decoded_frame,
                        "aligned_raw_mass": aligned_mass,
                        "other_raw_mass": other_mass,
                        "aligned_fraction_of_future_mass": aligned_mass
                        / max(aligned_mass + other_mass, EPS),
                        **spatial_metrics(values),
                        "heatmap": str(heat_path.relative_to(output_root)),
                        "overlay": str(overlay_path.relative_to(output_root)),
                    }
                )
            labeled_contact_sheet(
                contact_images,
                columns=6,
                output=suite_root / "contact_sheets" / f"L{latent}_all_blocks.png",
                title=(
                    f"{suite} task0 step02 L{latent} q{query_start:02d}-q{query_end - 1:02d} "
                    "within-latent normalized attention"
                ),
            )

    metrics_path = output_root / "latent_block_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)
    max_error = max(abs(float(row["spatial_sum"]) - 1.0) for row in metric_rows)
    manifest = {
        "schema_version": 1,
        "analysis": "FastWAM Joint dense baseline action-group to corresponding future-latent by block",
        "step": 2,
        "blocks": list(range(30)),
        "mapping": [
            {
                "future_latent": group["latent"],
                "action_queries": [group["query_start"], group["query_end"] - 1],
                "representative_decoded_frame": group["decoded_frame"],
            }
            for group in GROUPS
        ],
        "normalization": "sum raw probabilities over the 16 aligned action queries, then normalize y,x within that future latent",
        "spatial_grid": [7, 14],
        "colormap_anchors": list(PALETTE),
        "shared_scale": {"vmin": 0.0, "vmax": shared_vmax, "quantile": args.vmax_quantile},
        "overlay_alpha": {"max": args.alpha_max, "gamma": args.alpha_gamma},
        "spatial_sum_error_max": max_error,
        "output_counts": {
            "heatmaps": len(metric_rows),
            "overlays": len(metric_rows),
            "contact_sheets": len(suites) * len(GROUPS),
            "metrics_rows": len(metric_rows),
        },
        "interpretation_boundary": "Attention is a latent-token read distribution, not pixel-level causal attribution.",
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output_root), **manifest["output_counts"], "vmax": shared_vmax}, indent=2))


if __name__ == "__main__":
    main()
