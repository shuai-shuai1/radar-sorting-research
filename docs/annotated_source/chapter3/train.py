# ============================================================================
# 注释副本：chapter3/train.py
# 模块定位：Chapter 3 单个 run 入口
# 状态标记：单模型入口
# 核心职责：固定身份训练、best/last 事务检查点、严格恢复、最终三 split 评估和报告
# 技术路径：读取冻结配置 -> 建模/训练/验证 -> 最优权重 -> 测试与 run_report
# 输入/输出：支持安全恢复；产物必须携带 release/data/config 身份。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import platform
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from .data import DataConfig, build_eval_loaders, build_train_loader, load_raw_data
from .engine import (
    TRAIN_INPUT_TRACE_SPEC,
    branch_weight_report,
    evaluate_model,
    reparameterization_report,
    save_branch_weight_figure,
    save_confusion_figure,
    save_training_curves,
    train_one_epoch,
)
from .model import BASELINE_VARIANT, BLOCK_MS_VARIANT, Chapter3ModernTCN
from .utils import (
    CHAPTER3_ROOT,
    OFFICIAL_SEED,
    RELEASE_LOCK_PATH,
    SOURCE_LOCK_PATH,
    canonical_json_hash,
    chapter3_code_fingerprint,
    dump_json,
    load_source_lock,
    project_git_commit,
    require_release_data_fingerprint,
    require_release_lock,
    require_source_lock,
    seed_everything,
    sha256_lf_normalized,
    trainable_parameter_count,
)


# ------------------------------------------------------------------
# 【ClassDef：TrainingConfig】执行训练过程并返回本轮统计。
# 继承：无显式父类。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
@dataclass(frozen=True)
class TrainingConfig:
    seed: int = OFFICIAL_SEED
    batch_size: int = 32
    learning_rate: float = 0.00256
    max_epochs: int = 100
    milestones: tuple[int, ...] = (45, 75)
    gamma: float = 0.5
    weight_decay: float = 0.01
    amp: bool = True
    checkpoint_selection: str = "testing_loader_mini_loss"


# ------------------------------------------------------------------
# 【FunctionDef：resolve_device】解析、校验并规范化输入。
# 参数：specification。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def resolve_device(specification: str) -> torch.device:
    specification = str(specification)
    if specification == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(specification)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {specification}")
    return device


# ------------------------------------------------------------------
# 【FunctionDef：build_model】按配置构造并返回目标对象。
# 参数：variant, multiscale_kernels, fusion。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def build_model(
    variant: str,
    multiscale_kernels: Optional[Sequence[int]] = None,
    fusion: Optional[str] = None,
) -> Chapter3ModernTCN:
    kwargs = {
        "M": 5,
        "num_classes": 12,
        "D": 128,
        "num_layers": 24,
        "large_size": 51,
        "small_size": 5,
        "ffn_ratio": 2,
        "head_dropout": 0.5,
        "backbone_dropout": 0.0,
        "stem": False,
        "variant": variant,
    }
    if variant == BLOCK_MS_VARIANT:
        kwargs["multiscale_kernels"] = multiscale_kernels
        kwargs["fusion"] = fusion
    return Chapter3ModernTCN(**kwargs)


# ------------------------------------------------------------------
# 【FunctionDef：_checkpoint_payload】函数 _checkpoint_payload：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：model, optimizer, epoch, selection_loss, experiment_config, data_fingerprint, code_fingerprint。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _checkpoint_payload(
    model: Chapter3ModernTCN,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    selection_loss: float,
    experiment_config: Dict[str, object],
    data_fingerprint: str,
    code_fingerprint: str,
) -> Dict[str, object]:
    return {
        "schema_version": 1,
        "chapter": 3,
        "epoch": int(epoch),
        "selection_split": "testing_loader_mini",
        "selection_metric": "loss",
        "selection_loss": float(selection_loss),
        "variant": model.variant,
        "model_config": model.model_config(),
        "experiment_config": experiment_config,
        "data_fingerprint": data_fingerprint,
        "chapter3_code_fingerprint": code_fingerprint,
        "source_lock_sha256": sha256_lf_normalized(SOURCE_LOCK_PATH),
        "release_lock_sha256": sha256_lf_normalized(RELEASE_LOCK_PATH),
        "project_git_commit": project_git_commit(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }


# ------------------------------------------------------------------
# 【FunctionDef：_atomic_torch_save】函数 _atomic_torch_save：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：payload, path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _atomic_torch_save(payload: Dict[str, object], path: Path) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


# ------------------------------------------------------------------
# 【FunctionDef：_last_checkpoint_payload】函数 _last_checkpoint_payload：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：model, optimizer, scheduler, scaler, completed_epochs, history, best_loss, best_epoch, experiment_config, data_fingerprint, code_fingerprint, training_duration_seconds, peak_gpu_memory_bytes, resume_count。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _last_checkpoint_payload(
    model: Chapter3ModernTCN,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.MultiStepLR,
    scaler: torch.cuda.amp.GradScaler,
    completed_epochs: int,
    history: List[Dict[str, Any]],
    best_loss: float,
    best_epoch: Optional[int],
    experiment_config: Dict[str, object],
    data_fingerprint: str,
    code_fingerprint: str,
    training_duration_seconds: float,
    peak_gpu_memory_bytes: Optional[int],
    resume_count: int,
) -> Dict[str, object]:
    return {
        "schema_version": 2,
        "chapter": 3,
        "checkpoint_kind": "last_epoch",
        "completed_epochs": int(completed_epochs),
        "variant": model.variant,
        "model_config": model.model_config(),
        "experiment_config": experiment_config,
        "experiment_config_hash": canonical_json_hash(experiment_config),
        "data_fingerprint": data_fingerprint,
        "source_lock_sha256": sha256_lf_normalized(SOURCE_LOCK_PATH),
        "release_lock_sha256": sha256_lf_normalized(RELEASE_LOCK_PATH),
        "chapter3_code_fingerprint": code_fingerprint,
        "project_git_commit": project_git_commit(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "history": history,
        "best_loss": float(best_loss),
        "best_epoch": best_epoch,
        "training_duration_seconds": float(training_duration_seconds),
        "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
        "resume_count": int(resume_count),
    }


# ------------------------------------------------------------------
# 【FunctionDef：_validate_resume_checkpoint】函数 _validate_resume_checkpoint：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：checkpoint, model, experiment_config, data_fingerprint, code_fingerprint。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _validate_resume_checkpoint(
    checkpoint: Dict[str, object],
    model: Chapter3ModernTCN,
    experiment_config: Dict[str, object],
    data_fingerprint: str,
    code_fingerprint: str,
) -> None:
    expected = {
        "chapter": 3,
        "checkpoint_kind": "last_epoch",
        "variant": model.variant,
        "model_config": model.model_config(),
        "experiment_config_hash": canonical_json_hash(experiment_config),
        "data_fingerprint": data_fingerprint,
        "source_lock_sha256": sha256_lf_normalized(SOURCE_LOCK_PATH),
        "release_lock_sha256": sha256_lf_normalized(RELEASE_LOCK_PATH),
        "chapter3_code_fingerprint": code_fingerprint,
    }
    for key, expected_value in expected.items():
        actual_value = checkpoint.get(key)
        if actual_value != expected_value:
            raise RuntimeError(
                f"resume checkpoint mismatch for {key}: "
                f"expected={expected_value!r}, actual={actual_value!r}"
            )
    if checkpoint.get("experiment_config") != experiment_config:
        raise RuntimeError("resume checkpoint experiment_config is not exactly identical")


# ------------------------------------------------------------------
# 【FunctionDef：_best_checkpoint_matches】函数 _best_checkpoint_matches：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：checkpoint, model, best_epoch, best_loss, experiment_config, data_fingerprint, code_fingerprint。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _best_checkpoint_matches(
    checkpoint: Dict[str, object],
    model: Chapter3ModernTCN,
    best_epoch: int,
    best_loss: float,
    experiment_config: Dict[str, object],
    data_fingerprint: str,
    code_fingerprint: str,
) -> bool:
    return all(
        (
            checkpoint.get("chapter") == 3,
            checkpoint.get("variant") == model.variant,
            checkpoint.get("model_config") == model.model_config(),
            checkpoint.get("epoch") == int(best_epoch),
            checkpoint.get("selection_loss") == float(best_loss),
            checkpoint.get("experiment_config") == experiment_config,
            checkpoint.get("data_fingerprint") == data_fingerprint,
            checkpoint.get("source_lock_sha256") == sha256_lf_normalized(SOURCE_LOCK_PATH),
            checkpoint.get("release_lock_sha256") == sha256_lf_normalized(RELEASE_LOCK_PATH),
            checkpoint.get("chapter3_code_fingerprint") == code_fingerprint,
        )
    )


# ------------------------------------------------------------------
# 【FunctionDef：_recover_best_checkpoint】函数 _recover_best_checkpoint：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：checkpoint_path, pending_checkpoint_path, model, best_epoch, best_loss, experiment_config, data_fingerprint, code_fingerprint。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _recover_best_checkpoint(
    checkpoint_path: Path,
    pending_checkpoint_path: Path,
    model: Chapter3ModernTCN,
    best_epoch: Optional[int],
    best_loss: float,
    experiment_config: Dict[str, object],
    data_fingerprint: str,
    code_fingerprint: str,
) -> None:
    if best_epoch is None:
        return
    if checkpoint_path.is_file():
        # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if _best_checkpoint_matches(
            checkpoint,
            model,
            best_epoch,
            best_loss,
            experiment_config,
            data_fingerprint,
            code_fingerprint,
        ):
            return
    if pending_checkpoint_path.is_file():
        # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
        pending = torch.load(pending_checkpoint_path, map_location="cpu")
        if _best_checkpoint_matches(
            pending,
            model,
            best_epoch,
            best_loss,
            experiment_config,
            data_fingerprint,
            code_fingerprint,
        ):
            pending_checkpoint_path.replace(checkpoint_path)
            return
    raise RuntimeError(
        "last.pth references a best checkpoint that is neither committed nor recoverable"
    )


# ------------------------------------------------------------------
# 【FunctionDef：_parse_args】函数 _parse_args：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：无显式业务参数。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
# 【关键步骤】配置入口：解析命令行参数，参数值将进入实验身份与产物记录。
def _parse_args() -> argparse.Namespace:
    # 【关键步骤】配置入口：解析命令行参数，参数值将进入实验身份与产物记录。
    parser = argparse.ArgumentParser(description="Chapter 3 isolated ModernTCN training")
    parser.add_argument("--variant", required=True, choices=[BASELINE_VARIANT, BLOCK_MS_VARIANT])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-root", type=Path, default=CHAPTER3_ROOT / "artifacts" / "runs")
    parser.add_argument("--data-root", type=Path, default=CHAPTER3_ROOT.parent)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=OFFICIAL_SEED, choices=[OFFICIAL_SEED])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--generation-jobs", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=0.00256)
    parser.add_argument("--milestones", type=int, nargs="+", default=[45, 75])
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--amp", type=int, choices=[0, 1], default=1)
    parser.add_argument("--train-size1", type=int, default=100)
    parser.add_argument("--train-size2", type=int, default=100)
    parser.add_argument("--valid-size1", type=int, default=20)
    parser.add_argument("--valid-size2", type=int, default=50)
    parser.add_argument("--testing-mini-size1", type=int, default=20)
    parser.add_argument("--testing-mini-size2", type=int, default=50)
    parser.add_argument("--targetmini-size1", type=int, default=10)
    parser.add_argument("--targetmini-size2", type=int, default=100)
    parser.add_argument("--full-testing-max-windows", type=int, default=None)
    parser.add_argument("--multiscale-kernels", type=int, nargs="+", default=None)
    parser.add_argument("--fusion", choices=["softmax"], default=None)
    parser.add_argument("--benchmark-repeats", type=int, default=50)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume strictly from <run>/<variant>/last.pth at an epoch boundary.",
    )
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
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
    if args.max_epochs < 1:
        raise ValueError("max_epochs must be positive")
    if sorted(set(args.milestones)) != list(args.milestones):
        raise ValueError("milestones must be unique and ascending")
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= args.max_epochs:
        raise ValueError("stop-after-epoch must be within [1, max_epochs]")

    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_root.expanduser().resolve() / run_id / args.variant
    if args.resume:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"resume run directory does not exist: {run_dir}")
        if (run_dir / "final_report.json").is_file():
            raise RuntimeError(f"run is already complete and must not be resumed: {run_dir}")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path = run_dir / "best.pth"
    pending_checkpoint_path = run_dir / "best.pending.pth"
    last_checkpoint_path = run_dir / "last.pth"
    device = resolve_device(args.device)
    cuda_device_index = (
        device.index if device.type == "cuda" and device.index is not None else 0
    )
    run_started_at = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.set_device(cuda_device_index)

    training_config = TrainingConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_epochs=args.max_epochs,
        milestones=tuple(args.milestones),
        gamma=args.gamma,
        weight_decay=args.weight_decay,
        amp=bool(args.amp),
    )
    data_config = DataConfig(
        data_root=str(args.data_root),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        hard_ratio=0.80,
        seed=args.seed,
        generation_jobs=args.generation_jobs,
        train_size1=args.train_size1,
        train_size2=args.train_size2,
        valid_size1=args.valid_size1,
        valid_size2=args.valid_size2,
        testing_mini_size1=args.testing_mini_size1,
        testing_mini_size2=args.testing_mini_size2,
        targetmini_size1=args.targetmini_size1,
        targetmini_size2=args.targetmini_size2,
        full_testing_max_windows=args.full_testing_max_windows,
    ).normalized()

    seed_everything(args.seed)
    # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
    model = build_model(
        variant=args.variant,
        multiscale_kernels=args.multiscale_kernels,
        fusion=args.fusion,
    ).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(cuda_device_index)
    seed_everything(args.seed)
    raw_data = load_raw_data(data_config)
    require_release_data_fingerprint(raw_data.fingerprint)
    eval_loaders = build_eval_loaders(raw_data, data_config)

    # 【关键步骤】优化配置：学习率、权重衰减和调度策略会直接影响可复现性。
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=list(training_config.milestones),
        gamma=training_config.gamma,
    )
    amp_enabled = bool(training_config.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    experiment_config: Dict[str, object] = {
        "schema_version": 1,
        "chapter": 3,
        "variant": model.variant,
        "model": model.model_config(),
        "training": asdict(training_config),
        "data": data_config.to_dict(),
        "data_identity": {
            "file_hash": "sha256_full_content",
            "manifest_fingerprint": "sha256",
        },
        "selection_split": "testing_loader_mini",
        "selection_metric": "loss",
        "training_input_trace": TRAIN_INPUT_TRACE_SPEC,
    }
    code_fingerprint = chapter3_code_fingerprint()
    history: List[Dict[str, Any]] = []
    best_loss = float("inf")
    best_epoch: Optional[int] = None
    start_epoch = 0
    previous_training_duration_seconds = 0.0
    previous_peak_gpu_memory_bytes: Optional[int] = None
    resume_count = 0

    if args.resume:
        if not last_checkpoint_path.is_file():
            raise FileNotFoundError(f"resume checkpoint does not exist: {last_checkpoint_path}")
        # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
        last_checkpoint = torch.load(last_checkpoint_path, map_location=device)
        _validate_resume_checkpoint(
            last_checkpoint,
            # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
            model=model,
            experiment_config=experiment_config,
            data_fingerprint=raw_data.fingerprint,
            code_fingerprint=code_fingerprint,
        )
        # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
        model.load_state_dict(last_checkpoint["model_state_dict"], strict=True)
        # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
        optimizer.load_state_dict(last_checkpoint["optimizer_state_dict"])
        # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
        scheduler.load_state_dict(last_checkpoint["scheduler_state_dict"])
        # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
        scaler.load_state_dict(last_checkpoint["scaler_state_dict"])
        history = list(last_checkpoint["history"])
        start_epoch = int(last_checkpoint["completed_epochs"])
        best_loss = float(last_checkpoint["best_loss"])
        best_epoch_value = last_checkpoint.get("best_epoch")
        best_epoch = None if best_epoch_value is None else int(best_epoch_value)
        previous_training_duration_seconds = float(
            last_checkpoint.get("training_duration_seconds", 0.0)
        )
        previous_peak_value = last_checkpoint.get("peak_gpu_memory_bytes")
        previous_peak_gpu_memory_bytes = (
            None if previous_peak_value is None else int(previous_peak_value)
        )
        resume_count = int(last_checkpoint.get("resume_count", 0)) + 1
        expected_epochs = list(range(1, start_epoch + 1))
        actual_epochs = [int(record["epoch"]) for record in history]
        if actual_epochs != expected_epochs:
            raise RuntimeError(
                f"resume history is not contiguous: expected={expected_epochs}, actual={actual_epochs}"
            )
        if start_epoch > training_config.max_epochs:
            raise RuntimeError(
                f"resume checkpoint already completed {start_epoch} epochs, "
                f"which exceeds configured max_epochs={training_config.max_epochs}"
            )
        _recover_best_checkpoint(
            checkpoint_path=checkpoint_path,
            pending_checkpoint_path=pending_checkpoint_path,
            # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
            model=model,
            best_epoch=best_epoch,
            best_loss=best_loss,
            experiment_config=experiment_config,
            data_fingerprint=raw_data.fingerprint,
            code_fingerprint=code_fingerprint,
        )
        print(f"resuming variant={model.variant} from completed_epoch={start_epoch}")
    else:
        dump_json(run_dir / "data_file_manifest.json", list(raw_data.file_manifest))
        dump_json(run_dir / "experiment_config.json", experiment_config)
        dump_json(run_dir / "source_lock_snapshot.json", load_source_lock())

    current_training_started_at = time.perf_counter()
    # 【关键步骤】训练主循环：每轮训练、验证、选模和日志应保持同一评价口径。
    for epoch in range(start_epoch, training_config.max_epochs):
        epoch_started_at = time.perf_counter()
        train_loader = build_train_loader(raw_data, data_config, epoch=epoch)
        train_metrics = train_one_epoch(
            # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            amp_enabled=amp_enabled,
        )
        valid_metrics, _, _ = evaluate_model(model, eval_loaders.valid, device)
        selection_metrics, _, _ = evaluate_model(model, eval_loaders.testing_loader_mini, device)
        epoch_record = {
            "epoch": epoch + 1,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train": train_metrics,
            "valid": valid_metrics,
            "testing_loader_mini": selection_metrics,
            "duration_seconds": time.perf_counter() - epoch_started_at,
            "raw_window_fingerprint": train_loader.chapter3_raw_window_fingerprint,
        }
        epoch_record["training_pulses_per_second"] = (
            float(train_metrics["pulse_count"]) / float(epoch_record["duration_seconds"])
            if epoch_record["duration_seconds"] > 0
            else None
        )
        history.append(epoch_record)

        selection_loss = float(selection_metrics["loss"])
        best_improved = selection_loss < best_loss
        if best_improved:
            best_loss = selection_loss
            best_epoch = epoch + 1
            _atomic_torch_save(
                _checkpoint_payload(
                    # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
                    model=model,
                    optimizer=optimizer,
                    epoch=best_epoch,
                    selection_loss=best_loss,
                    experiment_config=experiment_config,
                    data_fingerprint=raw_data.fingerprint,
                    code_fingerprint=code_fingerprint,
                ),
                pending_checkpoint_path,
            )
        scheduler.step()
        dump_json(run_dir / "history.json", history)
        current_training_duration_seconds = time.perf_counter() - current_training_started_at
        cumulative_training_duration_seconds = (
            previous_training_duration_seconds + current_training_duration_seconds
        )
        current_peak_gpu_memory_bytes = (
            int(torch.cuda.max_memory_allocated(cuda_device_index))
            if device.type == "cuda"
            else None
        )
        cumulative_peak_gpu_memory_bytes = (
            current_peak_gpu_memory_bytes
            if previous_peak_gpu_memory_bytes is None
            else (
                previous_peak_gpu_memory_bytes
                if current_peak_gpu_memory_bytes is None
                else max(previous_peak_gpu_memory_bytes, current_peak_gpu_memory_bytes)
            )
        )
        _atomic_torch_save(
            _last_checkpoint_payload(
                # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                completed_epochs=epoch + 1,
                history=history,
                best_loss=best_loss,
                best_epoch=best_epoch,
                experiment_config=experiment_config,
                data_fingerprint=raw_data.fingerprint,
                code_fingerprint=code_fingerprint,
                training_duration_seconds=cumulative_training_duration_seconds,
                peak_gpu_memory_bytes=cumulative_peak_gpu_memory_bytes,
                resume_count=resume_count,
            ),
            last_checkpoint_path,
        )
        if best_improved:
            pending_checkpoint_path.replace(checkpoint_path)
        print(
            f"epoch={epoch + 1}/{training_config.max_epochs} "
            f"train_loss={train_metrics['loss']:.6f} "
            f"valid_loss={valid_metrics['loss']:.6f} "
            f"mini_loss={selection_loss:.6f} best={best_loss:.6f}"
        )
        if args.stop_after_epoch is not None and epoch + 1 >= args.stop_after_epoch:
            print(f"stopped_after_epoch={epoch + 1} resumable_checkpoint={last_checkpoint_path}")
            return

    training_duration_seconds = (
        previous_training_duration_seconds
        + time.perf_counter()
        - current_training_started_at
    )
    current_peak_gpu_memory_bytes = (
        int(torch.cuda.max_memory_allocated(cuda_device_index))
        if device.type == "cuda"
        else None
    )
    training_peak_gpu_memory_bytes = (
        current_peak_gpu_memory_bytes
        if previous_peak_gpu_memory_bytes is None
        else (
            previous_peak_gpu_memory_bytes
            if current_peak_gpu_memory_bytes is None
            else max(previous_peak_gpu_memory_bytes, current_peak_gpu_memory_bytes)
        )
    )
    save_training_curves(history, run_dir / "training_curves.png")

    if best_epoch is None or not checkpoint_path.is_file():
        raise RuntimeError("no valid best checkpoint was created")

    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("variant") != model.variant:
        raise RuntimeError("checkpoint variant does not match the training model")
    if checkpoint.get("chapter3_code_fingerprint") != code_fingerprint:
        raise RuntimeError("best checkpoint was produced by different Chapter 3 code")
    if checkpoint.get("source_lock_sha256") != sha256_lf_normalized(SOURCE_LOCK_PATH):
        raise RuntimeError("best checkpoint source lock does not match the current lock")
    if checkpoint.get("release_lock_sha256") != sha256_lf_normalized(RELEASE_LOCK_PATH):
        raise RuntimeError("best checkpoint release lock does not match the current release")
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    final_metrics: Dict[str, object] = {}
    for split_name, loader in (
        ("valid", eval_loaders.valid),
        ("targetmini", eval_loaders.targetmini),
        ("testing_loader", eval_loaders.testing_loader),
    ):
        metrics, predictions, targets = evaluate_model(model, loader, device)
        final_metrics[split_name] = metrics
        save_confusion_figure(
            predictions,
            targets,
            run_dir / f"confusion_{split_name}.png",
        )

    reparam_report = reparameterization_report(
        model,
        eval_loaders.testing_loader,
        device,
        repeats=args.benchmark_repeats,
    )
    if not reparam_report["equivalent_within_1e-5"]:
        raise RuntimeError(f"structural reparameterization failed: {reparam_report}")

    branch_weights = branch_weight_report(model)
    save_branch_weight_figure(
        branch_weights,
        run_dir / "branch_weights.png",
        kernels=tuple(model.multiscale_kernels or ()),
    )
    final_report = {
        "schema_version": 1,
        "chapter": 3,
        "variant": model.variant,
        "run_id": run_id,
        "best_epoch": best_epoch,
        "best_testing_loader_mini_loss": best_loss,
        "checkpoint": str(checkpoint_path),
        "experiment_config": experiment_config,
        "experiment_config_hash": canonical_json_hash(experiment_config),
        "data_fingerprint": raw_data.fingerprint,
        "source_lock_sha256": sha256_lf_normalized(SOURCE_LOCK_PATH),
        "release_lock_sha256": sha256_lf_normalized(RELEASE_LOCK_PATH),
        "chapter3_code_fingerprint": code_fingerprint,
        "resume": {
            "resumed": bool(resume_count > 0),
            "resume_count": resume_count,
            "last_checkpoint": str(last_checkpoint_path),
            "completed_epochs": len(history),
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
            ),
            "amp_enabled": amp_enabled,
            "training_duration_seconds": training_duration_seconds,
            "current_invocation_full_run_duration_seconds": time.perf_counter() - run_started_at,
            "peak_gpu_memory_bytes_during_training": training_peak_gpu_memory_bytes,
        },
        "trainable_parameters": trainable_parameter_count(model),
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "training_data_fingerprints": [
            {
                "epoch": record["epoch"],
                "raw_windows_full_sha256": record["raw_window_fingerprint"],
                "all_batches_wvemb_masked_trace_sha256": record["train"][
                    "batch_input_trace_fingerprint"
                ],
                "batch_count": record["train"]["batch_count"],
            }
            for record in history
        ],
        "metrics": final_metrics,
        "branch_weights": branch_weights,
        "reparameterization": reparam_report,
    }
    dump_json(run_dir / "final_report.json", final_report)
    print(f"final_report={run_dir / 'final_report.json'}")


if __name__ == "__main__":
    main()
