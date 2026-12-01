from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
from typing import Any, Dict, Iterable, Mapping

import numpy as np
import torch


CHAPTER3_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = CHAPTER3_ROOT.parent
SOURCE_LOCK_PATH = CHAPTER3_ROOT / "source_lock.json"
RELEASE_LOCK_PATH = CHAPTER3_ROOT / "release_lock.json"
OFFICIAL_SEED = 3407
TRAINING_CODE_FILES = (
    "__init__.py",
    "model.py",
    "data.py",
    "engine.py",
    "train.py",
    "evaluate.py",
    "run_pair.py",
    "utils.py",
)
RELEASE_LOCK_FILES = (
    "README.md",
    "__init__.py",
    "build_release_lock.py",
    "collect_results.py",
    "data.py",
    "engine.py",
    "evaluate.py",
    "model.py",
    "preflight.py",
    "requirements.txt",
    "run_pair.py",
    "run_server.sh",
    "source_lock.json",
    "train.py",
    "utils.py",
    "tests/__init__.py",
    "tests/test_isolation.py",
    "tests/test_model_contract.py",
    "tests/test_reporting.py",
    "tests/test_resume.py",
    "tests/test_training_smoke.py",
)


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_lf_normalized(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def chapter3_code_fingerprint(root: Path = CHAPTER3_ROOT) -> str:
    digest = hashlib.sha256()
    for relative_path in TRAINING_CODE_FILES:
        path = root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"missing Chapter 3 source file: {path}")
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()


def load_source_lock(path: Path = SOURCE_LOCK_PATH) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_release_lock(path: Path = RELEASE_LOCK_PATH) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Chapter 3 release lock is missing: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def verify_release_lock(
    chapter3_root: Path = CHAPTER3_ROOT,
    lock_path: Path = RELEASE_LOCK_PATH,
) -> Dict[str, str]:
    lock = load_release_lock(lock_path)
    if lock.get("hash_mode") != "sha256_lf_normalized":
        raise RuntimeError(f"unsupported release lock hash mode: {lock.get('hash_mode')!r}")
    locked_files = lock.get("locked_files")
    if not isinstance(locked_files, dict):
        raise RuntimeError("release lock locked_files must be a mapping")
    expected_paths = set(RELEASE_LOCK_FILES)
    actual_paths = set(locked_files)
    mismatches: Dict[str, str] = {}
    for missing in sorted(expected_paths - actual_paths):
        mismatches[missing] = "missing_from_release_lock"
    for unexpected in sorted(actual_paths - expected_paths):
        mismatches[unexpected] = "unexpected_in_release_lock"
    for relative_path in sorted(expected_paths & actual_paths):
        path = chapter3_root / relative_path
        if not path.is_file():
            mismatches[relative_path] = "missing"
            continue
        actual_hash = sha256_lf_normalized(path)
        expected_hash = locked_files[relative_path]
        if actual_hash != expected_hash:
            mismatches[relative_path] = f"expected={expected_hash}, actual={actual_hash}"
    return mismatches


def require_release_lock() -> None:
    mismatches = verify_release_lock()
    if mismatches:
        details = "; ".join(f"{path}: {reason}" for path, reason in mismatches.items())
        raise RuntimeError(f"Chapter 3 release lock failed: {details}")


def require_release_data_fingerprint(actual_fingerprint: str) -> None:
    lock = load_release_lock()
    data_identity = lock.get("data_identity")
    if not isinstance(data_identity, dict):
        raise RuntimeError("release lock data_identity must be a mapping")
    expected = data_identity.get("fingerprint")
    if actual_fingerprint != expected:
        raise RuntimeError(
            "release data fingerprint mismatch: "
            f"expected={expected!r}, actual={actual_fingerprint!r}"
        )


def verify_source_lock(
    project_root: Path = PROJECT_ROOT,
    lock_path: Path = SOURCE_LOCK_PATH,
) -> Dict[str, str]:
    lock = load_source_lock(lock_path)
    if lock.get("hash_mode") != "sha256_lf_normalized":
        raise RuntimeError(f"unsupported source lock hash mode: {lock.get('hash_mode')!r}")
    mismatches: Dict[str, str] = {}
    for relative_path, expected_hash in lock["locked_files"].items():
        path = project_root / relative_path
        if not path.is_file():
            mismatches[relative_path] = "missing"
            continue
        actual_hash = sha256_lf_normalized(path)
        if actual_hash != expected_hash:
            mismatches[relative_path] = f"expected={expected_hash}, actual={actual_hash}"
    return mismatches


def require_source_lock() -> None:
    mismatches = verify_source_lock()
    if mismatches:
        details = "; ".join(f"{path}: {reason}" for path, reason in mismatches.items())
        raise RuntimeError(f"Baseline/Chapter 4 source lock failed: {details}")


def project_git_commit(project_root: Path = PROJECT_ROOT) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def canonical_json_hash(value: Mapping[str, Any]) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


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


def ensure_only_allowed_differences(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    allowed_paths: Iterable[str],
) -> Dict[str, Dict[str, Any]]:
    allowed = set(allowed_paths)
    differences: Dict[str, Dict[str, Any]] = {}
    all_keys = sorted(set(left) | set(right))
    for key in all_keys:
        left_value = left.get(key)
        right_value = right.get(key)
        if left_value != right_value:
            differences[key] = {"baseline": left_value, "block_ms": right_value}
            if key not in allowed:
                raise RuntimeError(
                    f"paired experiment differs outside the allowed fields: {key}: "
                    f"{left_value!r} != {right_value!r}"
                )
    return differences
