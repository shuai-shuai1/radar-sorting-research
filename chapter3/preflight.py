from __future__ import annotations

import argparse
from datetime import datetime
import importlib.metadata
import platform
from pathlib import Path
import sys
import time
from typing import Dict

import torch

from .data import DataConfig, data_file_manifest, data_manifest_fingerprint
from .model import Chapter3ModernTCN
from .train import resolve_device
from .utils import (
    CHAPTER3_ROOT,
    OFFICIAL_SEED,
    RELEASE_LOCK_PATH,
    chapter3_code_fingerprint,
    dump_json,
    require_release_data_fingerprint,
    require_release_lock,
    require_source_lock,
    seed_everything,
    sha256_lf_normalized,
    trainable_parameter_count,
)


REQUIRED_DISTRIBUTIONS = (
    "torch",
    "numpy",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "einops",
    "joblib",
)


def _distribution_versions() -> Dict[str, str]:
    versions = {}
    for distribution in REQUIRED_DISTRIBUTIONS:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"missing required Python distribution: {distribution}") from exc
    return versions


def _full_model_check(variant: str, device: torch.device) -> Dict[str, object]:
    seed_everything(OFFICIAL_SEED)
    model = Chapter3ModernTCN(variant=variant).to(device).eval()
    parameter_count = trainable_parameter_count(model)
    seed_everything(OFFICIAL_SEED)
    inputs = torch.randn(1, 1024, 5, 128, device=device)
    with torch.no_grad():
        model(inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started_at = time.perf_counter()
    with torch.no_grad():
        before = model(inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - started_at
    if tuple(before.shape) != (1, 1024, 12):
        raise RuntimeError(f"{variant} produced an invalid output shape: {tuple(before.shape)}")
    if not torch.isfinite(before).all():
        raise RuntimeError(f"{variant} produced non-finite outputs")

    model.structural_reparam()
    with torch.no_grad():
        after = model(inputs)
    max_abs_difference = float((before - after).abs().max().item())
    if max_abs_difference > 1e-5:
        raise RuntimeError(
            f"{variant} reparameterization mismatch: max_abs_difference={max_abs_difference}"
        )
    report = {
        "variant": variant,
        "input_shape": list(inputs.shape),
        "output_shape": list(before.shape),
        "finite_output": True,
        "trainable_parameters_before_reparam": parameter_count,
        "trainable_parameters_after_reparam": trainable_parameter_count(model),
        "reparam_max_abs_difference": max_abs_difference,
        "forward_seconds": forward_seconds,
    }
    del model, inputs, before, after
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chapter 3 server readiness preflight")
    parser.add_argument("--data-root", type=Path, default=CHAPTER3_ROOT.parent)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--skip-full-forward",
        action="store_true",
        help="Only inspect dependencies/data; not recommended before an official run.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    require_release_lock()
    require_source_lock()
    device = resolve_device(args.device)
    versions = _distribution_versions()
    data_config = DataConfig(data_root=str(args.data_root), seed=OFFICIAL_SEED).normalized()
    file_manifest = data_file_manifest(data_config)
    fingerprint = data_manifest_fingerprint(file_manifest)
    require_release_data_fingerprint(fingerprint)

    model_checks = {}
    if not args.skip_full_forward:
        for variant in ("baseline", "block_ms"):
            model_checks[variant] = _full_model_check(variant, device)

    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else CHAPTER3_ROOT
        / "artifacts"
        / f"preflight_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    report = {
        "schema_version": 1,
        "server_ready": True,
        "source_lock": "passed",
        "release_lock": "passed",
        "release_lock_sha256": sha256_lf_normalized(RELEASE_LOCK_PATH),
        "chapter3_code_fingerprint": chapter3_code_fingerprint(),
        "seed": OFFICIAL_SEED,
        "python": sys.version,
        "platform": platform.platform(),
        "dependencies": versions,
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "selected_device": str(device),
        "selected_device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
        ),
        "data_root": data_config.data_root,
        "data_fingerprint": fingerprint,
        "data_files": file_manifest,
        "full_model_checks": model_checks,
    }
    dump_json(output_path, report)
    print(f"server_ready=true")
    print(f"data_fingerprint={fingerprint}")
    print(f"preflight_report={output_path}")


if __name__ == "__main__":
    main()
