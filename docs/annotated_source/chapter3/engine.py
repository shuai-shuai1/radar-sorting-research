# ============================================================================
# 注释副本：chapter3/engine.py
# 模块定位：Chapter 3 单轮训练与评估引擎
# 状态标记：活跃依赖
# 核心职责：单轮训练、评估、逐脉冲指标、输入轨迹、混淆矩阵、重参数化 benchmark、曲线与成对图
# 技术路径：batch 搬运 -> 前向/损失 -> 反向更新或无梯度评估 -> 指标聚合
# 输入/输出：不决定实验身份，只执行上层传入的模型、数据和优化器。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import time
from typing import Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
import torch
from torch import nn
from torch.utils.data import DataLoader

from .utils import (
    assert_finite_gradients,
    assert_finite_tensor,
    full_tensor_pair_hash,
    sampled_tensor_pair_hash,
    trainable_parameter_count,
)


NUM_CLASSES = 12
TRAIN_INPUT_TRACE_SPEC = {
    "hash": "sha256",
    "stage": "after_wvemb_and_random_mask_before_device_transfer",
    "samples_per_batch": "all",
    "pulse_indices_per_sample": "first_and_last",
    "includes_targets": True,
}


# ------------------------------------------------------------------
# 【FunctionDef：pulse_cross_entropy】函数 pulse_cross_entropy：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：logits, targets。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def pulse_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return nn.functional.cross_entropy(logits.reshape(-1, NUM_CLASSES), targets.reshape(-1))


# ------------------------------------------------------------------
# 【FunctionDef：training_batch_trace_sample_hash】执行训练过程并返回本轮统计。
# 参数：inputs, targets。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def training_batch_trace_sample_hash(
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> str:
    if inputs.ndim < 2 or targets.ndim < 2:
        raise ValueError("training trace expects batched pulse tensors")
    if inputs.shape[0] != targets.shape[0] or inputs.shape[1] != targets.shape[1]:
        raise ValueError("training inputs and targets disagree on batch/pulse dimensions")
    pulse_indices = [0]
    if inputs.shape[1] > 1:
        pulse_indices.append(int(inputs.shape[1]) - 1)
    sampled_inputs = inputs[:, pulse_indices].contiguous()
    sampled_targets = targets[:, pulse_indices].contiguous()
    return full_tensor_pair_hash(sampled_inputs, sampled_targets)


# ------------------------------------------------------------------
# 【FunctionDef：train_one_epoch】执行训练过程并返回本轮统计。
# 参数：model, loader, optimizer, device, scaler, amp_enabled。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler,
    amp_enabled: bool,
) -> Dict[str, object]:
    model.train()
    total_loss = 0.0
    total_pulses = 0
    correct = 0
    first_batch_input_fingerprint = None
    batch_input_trace = hashlib.sha256()
    batch_count = 0

    for batch_index, (inputs, targets) in enumerate(loader):
        batch_fingerprint = training_batch_trace_sample_hash(inputs, targets)
        batch_input_trace.update(
            f"{batch_index}|{batch_fingerprint}\n".encode("ascii")
        )
        batch_count += 1
        if first_batch_input_fingerprint is None:
            first_batch_input_fingerprint = sampled_tensor_pair_hash(
                inputs,
                targets,
                sample_count=1,
                pulse_count=64,
            )
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        assert_finite_tensor(inputs, "train inputs")

        with torch.cuda.amp.autocast(enabled=amp_enabled):
            logits = model(inputs)
            assert_finite_tensor(logits, "train logits")
            # 【关键步骤】损失计算：注意标签形状、忽略位置和多分支权重。
            loss = pulse_cross_entropy(logits, targets)
            assert_finite_tensor(loss, "train loss")

        # 【关键步骤】反向传播：此前应已完成非有限值检查和必要的梯度缩放。
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert_finite_gradients(model)
        scaler.step(optimizer)
        scaler.update()

        flattened_targets = targets.reshape(-1)
        pulse_count = int(flattened_targets.numel())
        total_loss += float(loss.detach().item()) * pulse_count
        total_pulses += pulse_count
        correct += int((logits.detach().argmax(dim=-1).reshape(-1) == flattened_targets).sum().item())

    if total_pulses == 0:
        raise RuntimeError("training loader produced no pulses")
    return {
        "loss": total_loss / total_pulses,
        "accuracy": correct / total_pulses,
        "pulse_count": total_pulses,
        "first_batch_input_fingerprint": first_batch_input_fingerprint,
        "batch_input_trace_fingerprint": batch_input_trace.hexdigest(),
        "batch_count": batch_count,
    }


# ------------------------------------------------------------------
# 【FunctionDef：evaluate_model】在无参数更新条件下计算评估指标。
# 参数：model, loader, device。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    model.eval()
    predictions = []
    targets_all = []
    total_loss = 0.0
    total_pulses = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        assert_finite_tensor(inputs, "evaluation inputs")
        logits = model(inputs)
        assert_finite_tensor(logits, "evaluation logits")
        # 【关键步骤】损失计算：注意标签形状、忽略位置和多分支权重。
        loss = pulse_cross_entropy(logits, targets)
        assert_finite_tensor(loss, "evaluation loss")

        target_flat = targets.reshape(-1)
        prediction_flat = logits.argmax(dim=-1).reshape(-1)
        pulse_count = int(target_flat.numel())
        total_loss += float(loss.item()) * pulse_count
        total_pulses += pulse_count
        predictions.append(prediction_flat.cpu().numpy())
        targets_all.append(target_flat.cpu().numpy())

    if total_pulses == 0:
        raise RuntimeError("evaluation loader produced no pulses")
    predictions_np = np.concatenate(predictions)
    targets_np = np.concatenate(targets_all)
    precision, recall, per_class_f1, support = precision_recall_fscore_support(
        targets_np,
        predictions_np,
        labels=np.arange(NUM_CLASSES),
        zero_division=0,
    )
    metrics: Dict[str, object] = {
        "loss": total_loss / total_pulses,
        "accuracy": float(accuracy_score(targets_np, predictions_np)),
        "macro_f1": float(f1_score(targets_np, predictions_np, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(targets_np, predictions_np, average="weighted", zero_division=0)
        ),
        "pulse_count": total_pulses,
        "window_count": len(loader.dataset),
        "per_class": [
            {
                "class_id": class_index + 1,
                "precision": float(precision[class_index]),
                "recall": float(recall[class_index]),
                "f1": float(per_class_f1[class_index]),
                "support": int(support[class_index]),
            }
            for class_index in range(NUM_CLASSES)
        ],
    }
    return metrics, predictions_np, targets_np


# ------------------------------------------------------------------
# 【FunctionDef：save_confusion_figure】将结果持久化到指定位置。
# 参数：predictions, targets, output_path, normalize。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def save_confusion_figure(
    predictions: np.ndarray,
    targets: np.ndarray,
    output_path: Path,
    normalize: bool = True,
) -> None:
    matrix = confusion_matrix(targets, predictions, labels=np.arange(NUM_CLASSES)).astype(np.float64)
    if normalize:
        denominator = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, denominator, out=np.zeros_like(matrix), where=denominator > 0)

    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0.0)
    figure.colorbar(image, ax=axis)
    axis.set(
        xlabel="Predicted class",
        ylabel="True class",
        xticks=np.arange(NUM_CLASSES),
        yticks=np.arange(NUM_CLASSES),
        xticklabels=np.arange(1, NUM_CLASSES + 1),
        yticklabels=np.arange(1, NUM_CLASSES + 1),
    )
    axis.set_title("Normalized confusion matrix" if normalize else "Confusion matrix")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


# ------------------------------------------------------------------
# 【FunctionDef：_latency_ms】函数 _latency_ms：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：model, inputs, device, warmup, repeats。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
@torch.no_grad()
def _latency_ms(
    model: nn.Module,
    inputs: torch.Tensor,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> float:
    model.eval()
    for _ in range(max(1, warmup)):
        model(inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(max(1, repeats)):
        model(inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000.0 / max(1, repeats)


# ------------------------------------------------------------------
# 【FunctionDef：reparameterization_report】函数 reparameterization_report：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：model, loader, device, warmup, repeats。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
@torch.no_grad()
def reparameterization_report(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    warmup: int = 3,
    repeats: int = 10,
) -> Dict[str, object]:
    try:
        inputs, _ = next(iter(loader))
    except StopIteration as exc:
        raise RuntimeError("cannot benchmark an empty loader") from exc
    inputs = inputs[:1].to(device)

    candidate = copy.deepcopy(model).to(device).eval()
    before_output = candidate(inputs)
    params_before = trainable_parameter_count(candidate)
    latency_before = _latency_ms(candidate, inputs, device, warmup, repeats)
    candidate.structural_reparam()
    after_output = candidate(inputs)
    params_after = trainable_parameter_count(candidate)
    latency_after = _latency_ms(candidate, inputs, device, warmup, repeats)
    max_abs_difference = float((before_output - after_output).abs().max().item())

    return {
        "max_abs_output_difference": max_abs_difference,
        "equivalent_within_1e-5": bool(max_abs_difference <= 1e-5),
        "trainable_parameters_before": params_before,
        "trainable_parameters_after": params_after,
        "latency_ms_before": latency_before,
        "latency_ms_after": latency_after,
        "latency_change_ratio": (
            None if latency_before <= 0 else (latency_after - latency_before) / latency_before
        ),
        "benchmark_batch_size": int(inputs.shape[0]),
        "benchmark_repeats": int(repeats),
    }


# ------------------------------------------------------------------
# 【FunctionDef：branch_weight_report】函数 branch_weight_report：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：model。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def branch_weight_report(model: nn.Module) -> Optional[Dict[str, object]]:
    if not hasattr(model, "multiscale_branch_weights"):
        return None
    weights = model.multiscale_branch_weights()
    if not weights:
        return None
    values = [weight.detach().cpu().tolist() for weight in weights]
    return {
        "per_block": values,
        "mean": torch.stack([weight.detach().cpu() for weight in weights]).mean(dim=0).tolist(),
    }


# ------------------------------------------------------------------
# 【FunctionDef：save_training_curves】将结果持久化到指定位置。
# 参数：history, output_path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def save_training_curves(history, output_path: Path) -> None:
    if not history:
        raise ValueError("cannot plot empty training history")
    epochs = [record["epoch"] for record in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(
        # 【关键步骤】损失计算：注意标签形状、忽略位置和多分支权重。
        epochs, [record["train"]["loss"] for record in history], marker="o", label="train"
    )
    axes[0].plot(
        # 【关键步骤】损失计算：注意标签形状、忽略位置和多分支权重。
        epochs, [record["valid"]["loss"] for record in history], marker="o", label="valid"
    )
    axes[0].plot(
        epochs,
        [record["testing_loader_mini"]["loss"] for record in history],
        marker="o",
        label="testing_loader_mini",
    )
    # 【关键步骤】损失计算：注意标签形状、忽略位置和多分支权重。
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Loss curves")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(
        epochs,
        [record["train"]["accuracy"] for record in history],
        marker="o",
        label="train",
    )
    axes[1].plot(
        epochs,
        [record["valid"]["accuracy"] for record in history],
        marker="o",
        label="valid",
    )
    axes[1].plot(
        epochs,
        [record["testing_loader_mini"]["accuracy"] for record in history],
        marker="o",
        label="testing_loader_mini",
    )
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy curves", ylim=(0.0, 1.0))
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


# ------------------------------------------------------------------
# 【FunctionDef：save_branch_weight_figure】将结果持久化到指定位置。
# 参数：branch_report, output_path, kernels。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def save_branch_weight_figure(
    branch_report: Optional[Dict[str, object]],
    output_path: Path,
    kernels=(9, 21, 51),
) -> None:
    if branch_report is None:
        return
    weights = np.asarray(branch_report["per_block"], dtype=np.float64)
    figure, axis = plt.subplots(figsize=(6.5, max(5.0, weights.shape[0] * 0.24)))
    image = axis.imshow(weights, cmap="viridis", aspect="auto", vmin=0.0, vmax=1.0)
    figure.colorbar(image, ax=axis, label="Softmax weight")
    axis.set(
        xlabel="Temporal kernel size",
        ylabel="ModernTCN block",
        xticks=np.arange(len(kernels)),
        xticklabels=[str(kernel) for kernel in kernels],
        yticks=np.arange(weights.shape[0]),
        yticklabels=[str(index + 1) for index in range(weights.shape[0])],
        title="Per-block multi-scale fusion weights",
    )
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


# ------------------------------------------------------------------
# 【FunctionDef：save_pair_comparison_figure】将结果持久化到指定位置。
# 参数：baseline_report, block_ms_report, output_path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def save_pair_comparison_figure(
    baseline_report: Dict[str, object],
    block_ms_report: Dict[str, object],
    output_path: Path,
) -> None:
    variants = ("Baseline", "Block-MS")
    reports = (baseline_report, block_ms_report)
    splits = ("valid", "targetmini", "testing_loader")
    x = np.arange(len(splits))
    width = 0.36

    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    for axis, metric, title in (
        (axes[0, 0], "accuracy", "Accuracy"),
        (axes[0, 1], "macro_f1", "Macro-F1"),
    ):
        for index, (variant, report) in enumerate(zip(variants, reports)):
            values = [float(report["metrics"][split][metric]) * 100.0 for split in splits]
            axis.bar(x + (index - 0.5) * width, values, width, label=variant)
        axis.set_xticks(x, ["Valid", "Target-mini", "Testing"])
        axis.set_ylabel("Percent")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        axis.legend()

    parameters = [float(report["trainable_parameters"]) / 1e6 for report in reports]
    axes[1, 0].bar(variants, parameters, color=("#4C78A8", "#F58518"))
    axes[1, 0].set(ylabel="Million parameters", title="Training-time model size")
    axes[1, 0].grid(axis="y", alpha=0.25)

    latencies = [
        float(report["reparameterization"]["latency_ms_after"])
        for report in reports
    ]
    axes[1, 1].bar(variants, latencies, color=("#4C78A8", "#F58518"))
    axes[1, 1].set(ylabel="Milliseconds / window", title="Post-reparameterization latency")
    axes[1, 1].grid(axis="y", alpha=0.25)

    figure.suptitle("Chapter 3 paired experiment comparison")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
