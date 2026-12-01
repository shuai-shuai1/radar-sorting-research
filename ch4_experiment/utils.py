import hashlib
import os
import random

import numpy as np
import torch


OFFICIAL_SEED = 3407


def seed_everything(seed: int = OFFICIAL_SEED) -> None:
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def sampled_tensor_pair_hash(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    sample_count: int = 4,
    pulse_count: int = 64,
) -> str:
    digest = hashlib.sha256()
    digest.update(str(tuple(inputs.shape)).encode("ascii"))
    digest.update(str(tuple(targets.shape)).encode("ascii"))
    indices = list(range(min(sample_count, int(inputs.shape[0]))))
    if inputs.shape[0] > sample_count:
        indices.extend(range(max(sample_count, int(inputs.shape[0]) - sample_count), int(inputs.shape[0])))
    indices = sorted(set(indices))
    for index in indices:
        input_sample = inputs[index, :pulse_count].detach().cpu().contiguous().numpy()
        target_sample = targets[index, :pulse_count].detach().cpu().contiguous().numpy()
        digest.update(input_sample.tobytes())
        digest.update(target_sample.tobytes())
    return digest.hexdigest()


def full_tensor_pair_hash(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> str:
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    digest = hashlib.sha256()
    for name, tensor in (("inputs", inputs), ("targets", targets)):
        contiguous = tensor.detach().cpu().contiguous()
        digest.update(name.encode("ascii"))
        digest.update(str(tuple(contiguous.shape)).encode("ascii"))
        digest.update(str(contiguous.dtype).encode("ascii"))
        byte_array = contiguous.view(torch.uint8).numpy()
        byte_view = memoryview(byte_array).cast("B")
        for offset in range(0, len(byte_view), chunk_bytes):
            digest.update(byte_view[offset : offset + chunk_bytes])
    return digest.hexdigest()


def assert_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"{name} contains non-finite values")


def assert_finite_gradients(model: torch.nn.Module) -> None:
    bad = []
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            bad.append(name)
    if bad:
        raise RuntimeError(f"non-finite gradients: {bad}")


def trainable_parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
