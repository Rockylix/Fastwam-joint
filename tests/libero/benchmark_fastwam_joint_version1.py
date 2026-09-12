#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
src_root = project_root / "src"
if str(src_root) not in sys.path:
    sys.path.insert(0, str(src_root))

from eval_libero_single import (  # noqa: E402
    _get_num_video_frames,
    _get_task_init_states_compat,
    _load_model_checkpoint,
    _mixed_precision_to_model_dtype,
    _obs_to_model_input,
)
from libero_bootstrap import bootstrap_libero  # noqa: E402

bootstrap_libero()

from libero.libero import benchmark  # noqa: E402
from libero_utils import LIBERO_ENV_RESOLUTION, get_libero_dummy_action, get_libero_env  # noqa: E402
from qi.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor  # noqa: E402
from qi.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT  # noqa: E402
from qi.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json  # noqa: E402
from qi.models.wan22.fastwam_joint_toca import FastWAMJointToCaController  # noqa: E402
from qi.models.wan22.fastwam_joint_version1 import FastWAMJointVersion1Controller  # noqa: E402
from qi.utils.pytorch_utils import set_global_seed  # noqa: E402


def _percentile(values: list[float], quantile: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), quantile, method="linear"))


def _action_metrics(dense: torch.Tensor, sparse: torch.Tensor) -> dict[str, float]:
    dense = dense.float().reshape(-1)
    sparse = sparse.float().reshape(-1)
    difference = sparse - dense
    relative_l2 = torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(dense).clamp_min(1e-12)
    cosine = torch.dot(dense, sparse) / (
        torch.linalg.vector_norm(dense) * torch.linalg.vector_norm(sparse)
    ).clamp_min(1e-12)
    return {
        "relative_l2": float(relative_l2),
        "cosine": float(cosine),
        "max_absolute_error": float(difference.abs().max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path, required=True)
    parser.add_argument("--task-suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-block-count", type=int, default=6)
    parser.add_argument("--core-token-count", type=int, default=19)
    parser.add_argument("--stable-token-count", type=int, default=12)
    parser.add_argument("--stable-cv-penalty", type=float, default=1.0)
    parser.add_argument("--sparse-cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--validate-sparse-graph", action="store_true")
    parser.add_argument("--compare-mode", choices=("version1", "toca"), default="version1")
    parser.add_argument("--profile-mode", choices=("none", "dense", "version1", "toca"), default="none")
    parser.add_argument("--profile-warmups", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.profile_mode == "none" and args.repetitions < 3:
        raise ValueError("Use at least three alternating repetitions")
    if args.profile_warmups < 1:
        raise ValueError("Use at least one profiling warmup")

    with initialize_config_dir(version_base="1.3", config_dir=str(project_root / "configs")):
        cfg = compose(
            config_name="sim_libero.yaml",
            overrides=[
                "task=libero_joint_2cam224_1e-4",
                f"ckpt={args.checkpoint}",
                f"EVALUATION.dataset_stats_path={args.dataset_stats}",
                f"EVALUATION.task_suite_name={args.task_suite}",
                f"EVALUATION.task_id={args.task_id}",
                f"EVALUATION.num_inference_steps={args.num_inference_steps}",
                "EVALUATION.expert_cache=false",
                "EVALUATION.cuda_graph=false",
                "EVALUATION.torch_compile=false",
                "EVALUATION.visualize_future_video=false",
            ],
        )

    set_global_seed(args.seed, get_worker_init_fn=False)
    device = "cuda"
    model = instantiate(
        cfg.model,
        model_dtype=_mixed_precision_to_model_dtype(str(cfg.get("mixed_precision", "bf16"))),
        device=device,
    )
    _load_model_checkpoint(model, str(args.checkpoint))
    model = model.to(device).eval()

    stats = load_dataset_stats_from_json(str(args.dataset_stats))
    processor: FastWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(stats)

    task_suite = benchmark.get_benchmark_dict()[args.task_suite]()
    task = task_suite.get_task(args.task_id)
    initial_state = _get_task_init_states_compat(task_suite, args.task_id)[0]
    env, task_description = get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
    env.reset()
    observation = env.set_init_state(initial_state)
    for _ in range(5):
        observation, _, _, _ = env.step(get_libero_dummy_action())

    height, width = (int(value) for value in cfg.data.train.video_size)
    input_image, proprio, _ = _obs_to_model_input(
        observation,
        cfg=cfg,
        processor=processor,
        width=width,
        height=height,
        device=device,
        dtype=model.torch_dtype,
    )
    infer_kwargs: dict[str, Any] = {
        "prompt": DEFAULT_PROMPT.format(task=task_description),
        "input_image": input_image,
        "action_horizon": int(cfg.data.train.num_frames) - 1,
        "num_video_frames": _get_num_video_frames(cfg),
        "negative_prompt": "",
        "text_cfg_scale": 1.0,
        "num_inference_steps": args.num_inference_steps,
        "proprio": proprio,
        "sigma_shift": None,
        "seed": args.seed,
        "rand_device": "cpu",
        "tiled": False,
        "expert_cache": False,
    }

    def run(mode: str, *, sparse_cuda_graph: bool | None = None) -> tuple[float, torch.Tensor]:
        torch.cuda.synchronize()
        started = time.perf_counter()
        if mode == "dense":
            prediction = model.infer_action(**infer_kwargs)
        elif mode == "version1":
            graph_enabled = args.sparse_cuda_graph if sparse_cuda_graph is None else sparse_cuda_graph
            controller = FastWAMJointVersion1Controller(
                mot=model.mot,
                num_steps=args.num_inference_steps,
                top_block_count=args.top_block_count,
                core_token_count=args.core_token_count,
                stable_token_count=args.stable_token_count,
                stable_cv_penalty=args.stable_cv_penalty,
                velocity_cache=bool(cfg.EVALUATION.version1.velocity_cache),
                cuda_graph=graph_enabled,
            )
            with controller:
                prediction = model.infer_action(**infer_kwargs)
        elif mode == "toca":
            controller = FastWAMJointToCaController(
                model.mot,
                num_steps=args.num_inference_steps,
                dense_steps=[0, 4, 9],
                forced_activation_cycle=3,
                force_final_dense=True,
                fresh_ratio=0.25,
                layer_slope=0.5,
                age_weight=0.25,
            )
            with controller:
                prediction = model.infer_action(**infer_kwargs)
        else:
            raise ValueError(mode)
        torch.cuda.synchronize()
        return time.perf_counter() - started, prediction["action"].detach().cpu()

    if args.profile_mode != "none":
        warmup_s = []
        for _ in range(args.profile_warmups):
            elapsed, _ = run(args.profile_mode)
            warmup_s.append(float(elapsed))

        profile_label = {
            "dense": "dense",
            "version1": f"version1_k{args.core_token_count + args.stable_token_count}",
            "toca": "toca_3d7c_r025_joint",
        }[args.profile_mode]
        model.mot.nvtx_profile_label = profile_label
        torch.cuda.cudart().cudaProfilerStart()
        torch.cuda.nvtx.range_push(f"FASTWAM_PROFILE/{profile_label}")
        try:
            elapsed, action = run(args.profile_mode)
        finally:
            torch.cuda.nvtx.range_pop()
            torch.cuda.cudart().cudaProfilerStop()
            model.mot.nvtx_profile_label = None
            model.mot.nvtx_profile_step = None
        graph_manager = getattr(model.mot, "_version1_sparse_graph_manager", None)
        result = {
            "schema_version": 2,
            "profile_contract": "one warmed request inside FASTWAM_PROFILE NVTX capture range",
            "mode": args.profile_mode,
            "profile_label": profile_label,
            "warmup_s": warmup_s,
            "profiled_request_s": float(elapsed),
            "action_shape": list(action.shape),
            "num_inference_steps": args.num_inference_steps,
            "top_block_count": args.top_block_count,
            "core_token_count": args.core_token_count,
            "stable_token_count": args.stable_token_count,
            "sparse_cuda_graph": args.sparse_cuda_graph,
            "sparse_graph_capture_validation": getattr(graph_manager, "capture_validation", None),
            "sparse_graph_capture_count": int(getattr(graph_manager, "capture_count", 0)),
            "sparse_graph_replay_count": int(getattr(graph_manager, "replay_count", 0)),
            "condition_kv_cache_tokens": 98 if args.profile_mode == "version1" else 0,
            "cross_attention_kv_cached": args.profile_mode == "version1",
            "persistent_selected_patch_state": args.profile_mode == "version1",
            "full_video_restore": False if args.profile_mode == "version1" else None,
            "query_tokens": (
                2 * (args.core_token_count + args.stable_token_count) + 32
                if args.profile_mode == "version1"
                else 326
            ),
            "key_value_tokens": (
                98 + 2 * (args.core_token_count + args.stable_token_count) + 32
                if args.profile_mode == "version1"
                else 326
            ),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return

    graph_validation = None
    if args.validate_sparse_graph:
        _, eager_sparse_action = run("version1", sparse_cuda_graph=False)
        _, graph_sparse_action = run("version1", sparse_cuda_graph=True)
        graph_validation = _action_metrics(eager_sparse_action, graph_sparse_action)

    # The two cold calls initialize all common model, VAE, text, and attention kernels.
    comparison_mode = args.compare_mode
    cold_dense_s, _ = run("dense")
    cold_comparison_s, _ = run(comparison_mode)

    timings = {"dense": [], comparison_mode: []}
    action_validation = []
    for repetition in range(args.repetitions):
        order = (
            ("dense", comparison_mode)
            if repetition % 2 == 0
            else (comparison_mode, "dense")
        )
        outputs: dict[str, torch.Tensor] = {}
        for mode in order:
            elapsed, action = run(mode)
            timings[mode].append(float(elapsed))
            outputs[mode] = action
        action_validation.append(_action_metrics(outputs["dense"], outputs[comparison_mode]))

    dense_median = float(statistics.median(timings["dense"]))
    comparison_median = float(statistics.median(timings[comparison_mode]))
    graph_manager = getattr(model.mot, "_version1_sparse_graph_manager", None)
    if comparison_mode == "version1":
        strategy_metadata = {
            "top_block_count": args.top_block_count,
            "core_token_count": args.core_token_count,
            "stable_token_count": args.stable_token_count,
            "sparse_cuda_graph": args.sparse_cuda_graph,
            "sparse_graph_validation": graph_validation,
            "sparse_graph_capture_validation": getattr(graph_manager, "capture_validation", None),
            "sparse_graph_capture_count": int(getattr(graph_manager, "capture_count", 0)),
            "sparse_graph_replay_count": int(getattr(graph_manager, "replay_count", 0)),
            "fixed_tokens_per_future": args.core_token_count + args.stable_token_count,
            "condition_kv_cache_tokens": 98,
            "cross_attention_kv_cached": True,
            "persistent_selected_patch_state": True,
            "single_pack_per_request": True,
            "cache_unselected_video_velocity": False,
            "full_video_restore": False,
            "sparse_query_tokens": 2 * (args.core_token_count + args.stable_token_count) + 32,
            "sparse_key_value_tokens": 98 + 2 * (args.core_token_count + args.stable_token_count) + 32,
            "sparse_total_tokens": 98 + 2 * (args.core_token_count + args.stable_token_count) + 32,
        }
    else:
        toca_probe = FastWAMJointToCaController(
            model.mot,
            num_steps=args.num_inference_steps,
            dense_steps=[0, 4, 9],
            forced_activation_cycle=3,
            force_final_dense=True,
            fresh_ratio=0.25,
            layer_slope=0.5,
            age_weight=0.25,
        )
        toca_probe.future_positions = torch.arange(196)
        fresh_counts = [toca_probe.fresh_count(layer) for layer in range(model.mot.num_layers)]
        strategy_metadata = {
            "dense_steps": [0, 4, 9],
            "fresh_ratio": 0.25,
            "attention_side_cache": "self_attention_plus_text_cross_attention",
            "cached_attention_query_tokens": 98 + 32,
            "cached_attention_key_value_tokens": 294 + 32,
            "future_attention_query_tokens": 0,
            "future_mlp_refresh_rows": {
                "min": min(fresh_counts),
                "max": max(fresh_counts),
                "mean": statistics.mean(fresh_counts),
            },
        }
    result = {
        "schema_version": 2,
        "benchmark_contract": (
            "single loaded model; identical observation and seed; CUDA synchronize; "
            "alternating order; two common cold warmup calls excluded"
        ),
        "checkpoint": str(args.checkpoint),
        "task_suite": args.task_suite,
        "task_id": args.task_id,
        "task_description": task_description,
        "seed": args.seed,
        "num_inference_steps": args.num_inference_steps,
        "repetitions": args.repetitions,
        "comparison_mode": comparison_mode,
        "cold_s": {"dense": cold_dense_s, comparison_mode: cold_comparison_s},
        "warm_s": {
            "dense": {
                "values": timings["dense"],
                "median": dense_median,
                "p90": _percentile(timings["dense"], 0.9),
            },
            comparison_mode: {
                "values": timings[comparison_mode],
                "median": comparison_median,
                "p90": _percentile(timings[comparison_mode], 0.9),
            },
        },
        f"median_speedup_dense_over_{comparison_mode}": dense_median / comparison_median,
        "action_validation": action_validation,
    }
    result.update(strategy_metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
