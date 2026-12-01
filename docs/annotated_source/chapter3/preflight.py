# ============================================================================
# 注释副本：chapter3/preflight.py
# 模块定位：服务器运行前置检查
# 状态标记：正式前检查
# 核心职责：依赖、CUDA、锁、数据、两个完整模型、形状和重参数化
# 技术路径：依赖/数据/锁文件/代码身份 -> 快速失败或放行
# 输入/输出：只做验证，不修改训练数据；失败信息用于阻止错误实验消耗资源。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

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


# ------------------------------------------------------------------
# 【FunctionDef：_distribution_versions】函数 _distribution_versions：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：无显式业务参数。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _distribution_versions() -> Dict[str, str]:
    versions = {}
    for distribution in REQUIRED_DISTRIBUTIONS:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"missing required Python distribution: {distribution}") from exc
    return versions


# ------------------------------------------------------------------
# 【FunctionDef：_full_model_check】函数 _full_model_check：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：variant, device。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _full_model_check(variant: str, device: torch.device) -> Dict[str, object]:
    seed_everything(OFFICIAL_SEED)
    # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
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


# ------------------------------------------------------------------
# 【FunctionDef：_parse_args】函数 _parse_args：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：无显式业务参数。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
# 【关键步骤】配置入口：解析命令行参数，参数值将进入实验身份与产物记录。
def _parse_args() -> argparse.Namespace:
    # 【关键步骤】配置入口：解析命令行参数，参数值将进入实验身份与产物记录。
    parser = argparse.ArgumentParser(description="Chapter 3 server readiness preflight")
    parser.add_argument("--data-root", type=Path, default=CHAPTER3_ROOT.parent)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--skip-full-forward",
        action="store_true",
        help="Only inspect dependencies/data; not recommended before an official run.",
    )
    # 【关键步骤】配置入口：解析命令行参数，参数值将进入实验身份与产物记录。
    return parser.parse_args()


# ------------------------------------------------------------------
# 【FunctionDef：main】组织本脚本的端到端执行流程。
# 参数：无显式业务参数。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def main() -> None:
    # 【关键步骤】配置入口：解析命令行参数，参数值将进入实验身份与产物记录。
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
