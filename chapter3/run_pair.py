from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, Mapping

from .engine import TRAIN_INPUT_TRACE_SPEC, save_pair_comparison_figure

from .utils import (
    CHAPTER3_ROOT,
    dump_json,
    ensure_only_allowed_differences,
    require_release_lock,
    require_source_lock,
)


def _flatten(mapping: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    flattened: Dict[str, Any] = {}
    for key, value in mapping.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flattened.update(_flatten(value, path))
        else:
            flattened[path] = value
    return flattened


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the paired Chapter 3 M0/M1 experiment")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-root", type=Path, default=CHAPTER3_ROOT / "artifacts" / "runs")
    parser.add_argument("--data-root", type=Path, default=CHAPTER3_ROOT.parent)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--generation-jobs",
        type=int,
        choices=[1],
        default=1,
        help="Fixed to one process so M0/M1 generate identical random windows.",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume incomplete variants from last.pth and skip completed variants.",
    )
    return parser.parse_args()


def _metric_delta(
    baseline: Mapping[str, Any],
    block_ms: Mapping[str, Any],
    split: str,
    metric: str,
) -> float:
    return float(block_ms["metrics"][split][metric]) - float(baseline["metrics"][split][metric])


def main() -> None:
    args = _parse_args()
    require_release_lock()
    require_source_lock()
    run_id = args.run_id or datetime.now().strftime("c3_pair_%Y%m%d_%H%M%S")
    output_root = args.output_root.expanduser().resolve()
    pair_root = output_root / run_id
    if pair_root.exists() and not args.resume:
        raise FileExistsError(f"paired run directory already exists: {pair_root}")
    if not pair_root.exists() and args.resume:
        raise FileNotFoundError(f"paired run directory does not exist for resume: {pair_root}")
    if args.resume and (pair_root / "pair_report.json").is_file():
        print(f"pair already complete: {pair_root / 'pair_report.json'}")
        return

    common = [
        sys.executable,
        "-m",
        "chapter3.train",
        "--run-id",
        run_id,
        "--output-root",
        str(output_root),
        "--data-root",
        str(args.data_root.expanduser().resolve()),
        "--device",
        str(args.device),
        "--seed",
        "3407",
        "--batch-size",
        "32",
        "--num-workers",
        str(args.num_workers),
        "--generation-jobs",
        str(args.generation_jobs),
        "--learning-rate",
        "0.00256",
        "--max-epochs",
        "100",
        "--milestones",
        "45",
        "75",
        "--gamma",
        "0.5",
        "--benchmark-repeats",
        "50",
    ]
    if args.smoke:
        common.extend(
            [
                "--max-epochs",
                "1",
                "--train-size1",
                "1",
                "--train-size2",
                "1",
                "--valid-size1",
                "1",
                "--valid-size2",
                "1",
                "--testing-mini-size1",
                "1",
                "--testing-mini-size2",
                "1",
                "--targetmini-size1",
                "1",
                "--targetmini-size2",
                "1",
                "--full-testing-max-windows",
                "1",
                "--benchmark-repeats",
                "1",
            ]
        )

    commands = {
        "baseline": [*common, "--variant", "baseline"],
        "block_ms": [
            *common,
            "--variant",
            "block_ms",
            "--multiscale-kernels",
            "9",
            "21",
            "51",
            "--fusion",
            "softmax",
        ],
    }
    for variant in ("baseline", "block_ms"):
        variant_root = pair_root / variant
        final_report_path = variant_root / "final_report.json"
        if final_report_path.is_file():
            print(f"[pair] skipping completed {variant}")
            continue
        command = list(commands[variant])
        if variant_root.exists():
            if not args.resume:
                raise FileExistsError(f"variant run directory already exists: {variant_root}")
            command.append("--resume")
        print(f"[pair] starting {variant}")
        subprocess.run(command, cwd=CHAPTER3_ROOT.parent, check=True)

    reports = {
        variant: _load_json(pair_root / variant / "final_report.json")
        for variant in ("baseline", "block_ms")
    }
    if reports["baseline"]["data_fingerprint"] != reports["block_ms"]["data_fingerprint"]:
        raise RuntimeError("paired runs used different data fingerprints")
    if reports["baseline"]["source_lock_sha256"] != reports["block_ms"]["source_lock_sha256"]:
        raise RuntimeError("paired runs used different source locks")
    if reports["baseline"].get("release_lock_sha256") != reports["block_ms"].get(
        "release_lock_sha256"
    ):
        raise RuntimeError("paired runs used different Chapter 3 releases")
    if reports["baseline"].get("chapter3_code_fingerprint") != reports["block_ms"].get(
        "chapter3_code_fingerprint"
    ):
        raise RuntimeError("paired runs used different Chapter 3 source code")
    if reports["baseline"]["training_data_fingerprints"] != reports["block_ms"][
        "training_data_fingerprints"
    ]:
        raise RuntimeError(
            "paired runs did not receive identical per-epoch windows/WVEmbs/masks"
        )

    baseline_config = _flatten(reports["baseline"]["experiment_config"])
    block_ms_config = _flatten(reports["block_ms"]["experiment_config"])
    differences = ensure_only_allowed_differences(
        baseline_config,
        block_ms_config,
        allowed_paths={
            "variant",
            "model.variant",
            "model.multiscale_kernels",
            "model.fusion",
        },
    )

    deltas = {
        split: {
            metric: _metric_delta(reports["baseline"], reports["block_ms"], split, metric)
            for metric in ("accuracy", "macro_f1", "loss")
        }
        for split in ("valid", "targetmini", "testing_loader")
    }
    baseline_latency = float(
        reports["baseline"]["reparameterization"]["latency_ms_after"]
    )
    block_ms_latency = float(
        reports["block_ms"]["reparameterization"]["latency_ms_after"]
    )
    latency_increase = (
        None
        if baseline_latency <= 0
        else (block_ms_latency - baseline_latency) / baseline_latency
    )
    acceptance_checks = {
        "targetmini_accuracy_improved": deltas["targetmini"]["accuracy"] > 0.0,
        "testing_accuracy_improved": deltas["testing_loader"]["accuracy"] > 0.0,
        "testing_accuracy_gain_at_least_1pp": deltas["testing_loader"]["accuracy"] >= 0.01,
        "targetmini_macro_f1_improved": deltas["targetmini"]["macro_f1"] > 0.0,
        "testing_macro_f1_improved": deltas["testing_loader"]["macro_f1"] > 0.0,
        "valid_accuracy_drop_within_0_5pp": deltas["valid"]["accuracy"] >= -0.005,
        "post_reparam_latency_increase_within_10pct": (
            latency_increase is not None and latency_increase <= 0.10
        ),
    }
    official_claim_eligible = not args.smoke
    accepted = bool(official_claim_eligible and all(acceptance_checks.values()))
    per_class_deltas = {
        split: [
            {
                "class_id": baseline_class["class_id"],
                "precision": block_class["precision"] - baseline_class["precision"],
                "recall": block_class["recall"] - baseline_class["recall"],
                "f1": block_class["f1"] - baseline_class["f1"],
                "support": baseline_class["support"],
            }
            for baseline_class, block_class in zip(
                reports["baseline"]["metrics"][split]["per_class"],
                reports["block_ms"]["metrics"][split]["per_class"],
            )
        ]
        for split in ("valid", "targetmini", "testing_loader")
    }
    pair_report = {
        "schema_version": 1,
        "chapter": 3,
        "run_id": run_id,
        "smoke": bool(args.smoke),
        "official_claim_eligible": official_claim_eligible,
        "data_fingerprint": reports["baseline"]["data_fingerprint"],
        "release_lock_sha256": reports["baseline"]["release_lock_sha256"],
        "data_identity": reports["baseline"]["experiment_config"]["data_identity"],
        "training_data_fingerprints_match": True,
        "training_input_trace": reports["baseline"]["experiment_config"].get(
            "training_input_trace", TRAIN_INPUT_TRACE_SPEC
        ),
        "training_data_fingerprints": reports["baseline"]["training_data_fingerprints"],
        "allowed_config_differences": differences,
        "metric_deltas_block_ms_minus_baseline": deltas,
        "per_class_deltas_block_ms_minus_baseline": per_class_deltas,
        "post_reparam_latency_increase_ratio": latency_increase,
        "acceptance_checks": acceptance_checks,
        "accepted": accepted,
        "decision": {
            "status": (
                "not_eligible_smoke"
                if args.smoke
                else ("accepted" if accepted else "rejected")
            ),
            "chapter3_claim_allowed": accepted,
            "guidance": (
                "Smoke runs validate the pipeline only; run the 100-epoch paired experiment."
                if args.smoke
                else (
                    "The predeclared Chapter 3 gate passed; results may support the block-MS claim."
                    if accepted
                    else "Do not claim standalone block-MS superiority; inspect failed gates and per-class deltas."
                )
            ),
        },
        "reports": {
            variant: str(pair_root / variant / "final_report.json")
            for variant in ("baseline", "block_ms")
        },
        "complexity": {
            variant: {
                "trainable_parameters": reports[variant]["trainable_parameters"],
                "checkpoint_size_bytes": reports[variant]["checkpoint_size_bytes"],
                "training_duration_seconds": reports[variant]["runtime"][
                    "training_duration_seconds"
                ],
                "peak_gpu_memory_bytes_during_training": reports[variant]["runtime"][
                    "peak_gpu_memory_bytes_during_training"
                ],
                "post_reparam_latency_ms": reports[variant]["reparameterization"][
                    "latency_ms_after"
                ],
            }
            for variant in ("baseline", "block_ms")
        },
    }
    dump_json(pair_root / "pair_report.json", pair_report)
    save_pair_comparison_figure(
        reports["baseline"],
        reports["block_ms"],
        pair_root / "pair_comparison.png",
    )
    print(f"pair_report={pair_root / 'pair_report.json'}")


if __name__ == "__main__":
    main()
