#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


SUITES = ("libero_spatial", "libero_object", "libero_goal")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_candidate(root: Path, stable: int) -> dict[str, Any] | None:
    candidate = root / f"stable_{stable:02d}"
    benchmark_path = candidate / "alternating_benchmark.json"
    if not benchmark_path.exists():
        return None
    benchmark = _load(benchmark_path)
    suite_results = {}
    successes = 0
    episodes = 0
    complete = True
    for suite in SUITES:
        result_path = candidate / "closed_loop" / f"{suite}-task0" / suite / "gpu0_task0_results.json"
        if not result_path.exists():
            complete = False
            continue
        result = _load(result_path)
        suite_results[suite] = {
            "successes": int(result["successes"]),
            "episodes": int(result["total_episodes"]),
            "success_episodes": result["success_episodes"],
            "failure_episodes": result["failure_episodes"],
        }
        successes += int(result["successes"])
        episodes += int(result["total_episodes"])
    action = benchmark["action_validation"][0]
    return {
        "stable_token_count": stable,
        "core_token_count": int(benchmark["core_token_count"]),
        "fixed_tokens_per_future": int(benchmark["fixed_tokens_per_future"]),
        "sparse_total_tokens": int(benchmark["sparse_total_tokens"]),
        "dense_median_ms": 1000.0 * float(benchmark["warm_s"]["dense"]["median"]),
        "version1_median_ms": 1000.0 * float(benchmark["warm_s"]["version1"]["median"]),
        "version1_p90_ms": 1000.0 * float(benchmark["warm_s"]["version1"]["p90"]),
        "median_speedup": float(benchmark["median_speedup_dense_over_version1"]),
        "action_relative_l2": float(action["relative_l2"]),
        "action_cosine": float(action["cosine"]),
        "closed_loop_complete": complete,
        "closed_loop_successes": successes,
        "closed_loop_episodes": episodes,
        "suite_results": suite_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--stable-counts", type=int, nargs="+", default=[25, 20, 16, 12, 8])
    args = parser.parse_args()

    rows = [row for stable in args.stable_counts if (row := _collect_candidate(args.root, stable))]
    summary = {
        "schema_version": 1,
        "selection_rule": (
            "Prefer the lowest Stable count that completes 9/9 episodes without losing more than one "
            "success versus Stable25, then use latency and action cosine as tie breakers."
        ),
        "candidates": rows,
    }
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    fields = [
        "stable_token_count", "core_token_count", "fixed_tokens_per_future", "sparse_total_tokens",
        "dense_median_ms", "version1_median_ms", "version1_p90_ms", "median_speedup",
        "action_relative_l2", "action_cosine", "closed_loop_complete",
        "closed_loop_successes", "closed_loop_episodes",
    ]
    with (args.root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})

    report = [
        "# FastWAM-Joint Stable-token sweep\n",
        "Core remains 19; Stable is reduced progressively. Each completed candidate uses one fixed-input "
        "alternating benchmark and 3 LIBERO suites x 3 episodes.\n",
        "| Stable | K/future | Total tokens | Median ms | P90 ms | Speedup | Action cosine | Closed loop |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        closed = f"{row['closed_loop_successes']}/{row['closed_loop_episodes']}"
        if not row["closed_loop_complete"]:
            closed += " partial"
        report.append(
            f"| {row['stable_token_count']} | {row['fixed_tokens_per_future']} | "
            f"{row['sparse_total_tokens']} | {row['version1_median_ms']:.2f} | "
            f"{row['version1_p90_ms']:.2f} | {row['median_speedup']:.3f}x | "
            f"{row['action_cosine']:.5f} | {closed} |"
        )
    (args.root / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
