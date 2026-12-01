from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch

from .data import DataConfig, build_eval_loaders, load_raw_data
from .engine import (
    branch_weight_report,
    evaluate_model,
    reparameterization_report,
    save_confusion_figure,
)
from .model import Chapter3ModernTCN
from .train import resolve_device
from .utils import (
    OFFICIAL_SEED,
    RELEASE_LOCK_PATH,
    SOURCE_LOCK_PATH,
    chapter3_code_fingerprint,
    dump_json,
    require_release_data_fingerprint,
    require_release_lock,
    require_source_lock,
    seed_everything,
    sha256_lf_normalized,
)


def model_from_checkpoint(checkpoint: Dict[str, object]) -> Chapter3ModernTCN:
    if int(checkpoint.get("chapter", -1)) != 3:
        raise ValueError("checkpoint is not a Chapter 3 checkpoint")
    model_config = dict(checkpoint["model_config"])
    model = Chapter3ModernTCN(**model_config)
    if checkpoint.get("variant") != model.variant:
        raise ValueError("checkpoint variant and model_config.variant disagree")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Chapter 3 checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--generation-jobs", type=int, default=None)
    parser.add_argument("--benchmark-repeats", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    require_release_lock()
    require_source_lock()
    device = resolve_device(args.device)
    checkpoint_path = args.checkpoint.expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if checkpoint.get("source_lock_sha256") != sha256_lf_normalized(SOURCE_LOCK_PATH):
        raise RuntimeError("checkpoint source lock does not match the current lock")
    if checkpoint.get("release_lock_sha256") != sha256_lf_normalized(RELEASE_LOCK_PATH):
        raise RuntimeError("checkpoint release lock does not match the current release")
    if checkpoint.get("chapter3_code_fingerprint") != chapter3_code_fingerprint():
        raise RuntimeError("checkpoint was produced by different Chapter 3 source code")
    model = model_from_checkpoint(checkpoint).to(device).eval()

    seed_everything(OFFICIAL_SEED)
    checkpoint_data_config = dict(checkpoint["experiment_config"]["data"])
    checkpoint_data_config.update(
        {
            "data_root": str(args.data_root),
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "pin_memory": device.type == "cuda",
        }
    )
    if args.generation_jobs is not None:
        checkpoint_data_config["generation_jobs"] = args.generation_jobs
    data_config = DataConfig(**checkpoint_data_config).normalized()
    raw_data = load_raw_data(data_config)
    require_release_data_fingerprint(raw_data.fingerprint)
    if checkpoint.get("data_fingerprint") != raw_data.fingerprint:
        raise RuntimeError(
            "data fingerprint mismatch; evaluation data/config do not match the checkpoint"
        )
    loaders = build_eval_loaders(raw_data, data_config)
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else checkpoint_path.parent / "reevaluation"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = {}
    for split_name, loader in (
        ("valid", loaders.valid),
        ("targetmini", loaders.targetmini),
        ("testing_loader", loaders.testing_loader),
    ):
        split_metrics, predictions, targets = evaluate_model(model, loader, device)
        metrics[split_name] = split_metrics
        save_confusion_figure(predictions, targets, output_dir / f"confusion_{split_name}.png")

    report = {
        "schema_version": 1,
        "chapter": 3,
        "checkpoint": str(checkpoint_path),
        "variant": model.variant,
        "data_fingerprint": raw_data.fingerprint,
        "metrics": metrics,
        "branch_weights": branch_weight_report(model),
        "reparameterization": reparameterization_report(
            model,
            loaders.testing_loader,
            device,
            repeats=args.benchmark_repeats,
        ),
    }
    dump_json(output_dir / "evaluation_report.json", report)
    print(f"evaluation_report={output_dir / 'evaluation_report.json'}")


if __name__ == "__main__":
    main()
