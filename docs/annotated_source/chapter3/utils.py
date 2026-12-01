# ============================================================================
# 注释副本：chapter3/utils.py
# 模块定位：seed、源码/数据哈希、source/release lock、代码指纹、JSON、有限值、差异白名单
# 状态标记：活跃依赖
# 核心职责：seed、源码/数据哈希、source/release lock、代码指纹、JSON、有限值、差异白名单
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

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


# ------------------------------------------------------------------
# 【FunctionDef：seed_everything】函数 seed_everything：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：seed。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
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


# ------------------------------------------------------------------
# 【FunctionDef：sha256_file】函数 sha256_file：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ------------------------------------------------------------------
# 【FunctionDef：sha256_lf_normalized】函数 sha256_lf_normalized：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def sha256_lf_normalized(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------
# 【FunctionDef：chapter3_code_fingerprint】函数 chapter3_code_fingerprint：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：root。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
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


# ------------------------------------------------------------------
# 【FunctionDef：load_source_lock】读取或构造调用方需要的数据对象。
# 参数：path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def load_source_lock(path: Path = SOURCE_LOCK_PATH) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


# ------------------------------------------------------------------
# 【FunctionDef：load_release_lock】读取或构造调用方需要的数据对象。
# 参数：path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def load_release_lock(path: Path = RELEASE_LOCK_PATH) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Chapter 3 release lock is missing: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


# ------------------------------------------------------------------
# 【FunctionDef：verify_release_lock】函数 verify_release_lock：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：chapter3_root, lock_path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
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


# ------------------------------------------------------------------
# 【FunctionDef：require_release_lock】函数 require_release_lock：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：无显式业务参数。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def require_release_lock() -> None:
    mismatches = verify_release_lock()
    if mismatches:
        details = "; ".join(f"{path}: {reason}" for path, reason in mismatches.items())
        raise RuntimeError(f"Chapter 3 release lock failed: {details}")


# ------------------------------------------------------------------
# 【FunctionDef：require_release_data_fingerprint】函数 require_release_data_fingerprint：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：actual_fingerprint。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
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


# ------------------------------------------------------------------
# 【FunctionDef：verify_source_lock】函数 verify_source_lock：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：project_root, lock_path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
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


# ------------------------------------------------------------------
# 【FunctionDef：require_source_lock】函数 require_source_lock：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：无显式业务参数。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def require_source_lock() -> None:
    mismatches = verify_source_lock()
    if mismatches:
        details = "; ".join(f"{path}: {reason}" for path, reason in mismatches.items())
        raise RuntimeError(f"Baseline/Chapter 4 source lock failed: {details}")


# ------------------------------------------------------------------
# 【FunctionDef：project_git_commit】函数 project_git_commit：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：project_root。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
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


# ------------------------------------------------------------------
# 【FunctionDef：canonical_json_hash】函数 canonical_json_hash：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：value。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def canonical_json_hash(value: Mapping[str, Any]) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------
# 【FunctionDef：sampled_tensor_pair_hash】函数 sampled_tensor_pair_hash：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：inputs, targets, sample_count, pulse_count。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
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


# ------------------------------------------------------------------
# 【FunctionDef：full_tensor_pair_hash】函数 full_tensor_pair_hash：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：inputs, targets, chunk_bytes。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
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


# ------------------------------------------------------------------
# 【FunctionDef：dump_json】将结果持久化到指定位置。
# 参数：path, value。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
        json.dump(value, handle, ensure_ascii=False, indent=2)


# ------------------------------------------------------------------
# 【FunctionDef：assert_finite_tensor】函数 assert_finite_tensor：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：tensor, name。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def assert_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"{name} contains non-finite values")


# ------------------------------------------------------------------
# 【FunctionDef：assert_finite_gradients】函数 assert_finite_gradients：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：model。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def assert_finite_gradients(model: torch.nn.Module) -> None:
    bad = []
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            bad.append(name)
    if bad:
        raise RuntimeError(f"non-finite gradients: {bad}")


# ------------------------------------------------------------------
# 【FunctionDef：trainable_parameter_count】执行训练过程并返回本轮统计。
# 参数：model。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def trainable_parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


# ------------------------------------------------------------------
# 【FunctionDef：ensure_only_allowed_differences】函数 ensure_only_allowed_differences：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：left, right, allowed_paths。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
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
