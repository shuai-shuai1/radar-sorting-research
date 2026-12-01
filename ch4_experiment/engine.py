import hashlib
from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
import torch
from torch import nn
from torch.utils.data import DataLoader

from .utils import (
    assert_finite_gradients, assert_finite_tensor, full_tensor_pair_hash, sampled_tensor_pair_hash,
)


NUM_CLASSES = 12


def pulse_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return nn.functional.cross_entropy(logits.reshape(-1, NUM_CLASSES), targets.reshape(-1))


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
            loss = pulse_cross_entropy(logits, targets)
            assert_finite_tensor(loss, "train loss")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if not amp_enabled:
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
