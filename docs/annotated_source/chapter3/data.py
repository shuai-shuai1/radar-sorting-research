# ============================================================================
# 注释副本：chapter3/data.py
# 模块定位：Chapter 3 数据边界
# 状态标记：活跃依赖
# 核心职责：锁定 TXT 清单、全文件哈希、复用 Baseline 窗口/WVEmb、pickle-safe adapter、确定性 loader
# 技术路径：冻结数据缓存 -> split 检查 -> Dataset/DataLoader -> 可追溯的数据身份
# 输入/输出：负责 baseline/block-MS 配对实验共用的输入契约和防泄漏检查。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
import hashlib
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .utils import OFFICIAL_SEED, PROJECT_ROOT, full_tensor_pair_hash, seed_everything


BASELINE_ROOT = PROJECT_ROOT / "baseline"
BASELINE_ROOT_STR = str(BASELINE_ROOT)
if BASELINE_ROOT_STR not in sys.path:
    sys.path.insert(0, BASELINE_ROOT_STR)

from mix_data_pos_all import (  # noqa: E402
    TAG_LEN,
    WINDOW_SIZE,
    mix_data_gen,
    read_txt,
    target_domain_data_gen,
    to_dict,
)
from my_datastes import MyDataSet  # noqa: E402


# ------------------------------------------------------------------
# 【ClassDef：DataConfig】类 DataConfig：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：无显式父类。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
@dataclass(frozen=True)
class DataConfig:
    data_root: str = str(PROJECT_ROOT)
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = True
    hard_ratio: float = 0.80
    seed: int = OFFICIAL_SEED
    generation_jobs: int = 1
    train_size1: int = 100
    train_size2: int = 100
    valid_size1: int = 20
    valid_size2: int = 50
    testing_mini_size1: int = 20
    testing_mini_size2: int = 50
    targetmini_size1: int = 10
    targetmini_size2: int = 100
    full_testing_max_windows: Optional[int] = None

    # ------------------------------------------------------------------
    # 【FunctionDef：normalized】解析、校验并规范化输入。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def normalized(self) -> "DataConfig":
        root = Path(self.data_root).expanduser().resolve()
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        if not 0.0 <= self.hard_ratio <= 1.0:
            raise ValueError("hard_ratio must be in [0, 1]")
        if self.generation_jobs == 0:
            raise ValueError("generation_jobs cannot be zero")
        if self.full_testing_max_windows is not None and self.full_testing_max_windows < 1:
            raise ValueError("full_testing_max_windows must be positive when provided")
        return DataConfig(**{**asdict(self), "data_root": str(root)})

    # ------------------------------------------------------------------
    # 【FunctionDef：to_dict】函数 to_dict：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return asdict(self.normalized())


# ------------------------------------------------------------------
# 【ClassDef：RawDataFrames】类 RawDataFrames：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：无显式父类。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
@dataclass(frozen=True)
class RawDataFrames:
    train: Tuple[pd.DataFrame, ...]
    test: Tuple[pd.DataFrame, ...]
    fingerprint: str
    file_manifest: Tuple[Dict[str, object], ...]


# ------------------------------------------------------------------
# 【ClassDef：EvalLoaders】在无参数更新条件下计算评估指标。
# 继承：无显式父类。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
@dataclass(frozen=True)
class EvalLoaders:
    valid: DataLoader
    testing_loader_mini: DataLoader
    targetmini: DataLoader
    testing_loader: DataLoader


# ------------------------------------------------------------------
# 【FunctionDef：_expected_files】函数 _expected_files：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：data_root。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _expected_files(data_root: Path) -> Tuple[List[Path], List[Path]]:
    train_dir = data_root / "训练数据集"
    test_dir = data_root / "验证数据集"
    train_files = [train_dir / f"信号类型{index + 1}训练集.txt" for index in range(TAG_LEN)]
    test_files = [test_dir / f"验证集{index + 1}.txt" for index in range(3)]
    missing = [path for path in [*train_files, *test_files] if not path.is_file()]
    if missing:
        joined = ", ".join(str(path) for path in missing[:5])
        raise FileNotFoundError(f"missing radar data files: {joined}")
    return train_files, test_files


# ------------------------------------------------------------------
# 【FunctionDef：_full_file_hash】函数 _full_file_hash：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：path, chunk_bytes。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _full_file_hash(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ------------------------------------------------------------------
# 【FunctionDef：data_file_manifest】函数 data_file_manifest：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：data_config。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def data_file_manifest(data_config: DataConfig) -> List[Dict[str, object]]:
    config = data_config.normalized()
    root = Path(config.data_root)
    train_files, test_files = _expected_files(root)
    manifest = []
    for path in sorted([*train_files, *test_files]):
        manifest.append(
            {
                "relative_path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _full_file_hash(path),
            }
        )
    return manifest


# ------------------------------------------------------------------
# 【FunctionDef：data_manifest_fingerprint】函数 data_manifest_fingerprint：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：manifest。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def data_manifest_fingerprint(manifest: Sequence[Dict[str, object]]) -> str:
    digest = hashlib.sha256()
    for item in manifest:
        digest.update(
            (
                f"{item['relative_path']}|{item['size_bytes']}|"
                f"{item['sha256']}\n"
            ).encode("utf-8")
        )
    return digest.hexdigest()


# ------------------------------------------------------------------
# 【FunctionDef：load_raw_data】读取或构造调用方需要的数据对象。
# 参数：data_config。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def load_raw_data(data_config: DataConfig) -> RawDataFrames:
    config = data_config.normalized()
    root = Path(config.data_root)
    train_files, test_files = _expected_files(root)
    manifest = tuple(data_file_manifest(config))
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    train = tuple(read_txt(str(path)) for path in train_files)
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    test = tuple(read_txt(str(path)) for path in test_files)
    return RawDataFrames(
        train=train,
        test=test,
        fingerprint=data_manifest_fingerprint(manifest),
        file_manifest=manifest,
    )


# ------------------------------------------------------------------
# 【FunctionDef：windows_to_tensors】函数 windows_to_tensors：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：windows。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def windows_to_tensors(windows: List[List[np.ndarray]]) -> Tuple[torch.Tensor, torch.Tensor]:
    if not windows:
        raise ValueError("window collection is empty")
    inputs = np.asarray([window[0] for window in windows], dtype=np.float32)
    targets = np.asarray([window[-1] for window in windows], dtype=np.int64) - 1
    return torch.from_numpy(inputs), torch.from_numpy(targets)


# ------------------------------------------------------------------
# 【FunctionDef：random_value_mask】函数 random_value_mask：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：x。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def random_value_mask(x: torch.Tensor) -> torch.Tensor:
    return torch.rand_like(x) * 2 - 1


# ------------------------------------------------------------------
# 【FunctionDef：embedding_mask_start】Pickle-safe equivalent of Baseline MyDataSet's local d_mod lambda.。
# 参数：value。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def embedding_mask_start(value: float) -> np.int64:
    """Pickle-safe equivalent of Baseline MyDataSet's local d_mod lambda."""
    return np.floor(8 * np.log2(value)).astype(np.int64) + 1


# ------------------------------------------------------------------
# 【FunctionDef：_make_dataset】函数 _make_dataset：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：inputs, targets, hard。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _make_dataset(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    hard: Optional[float],
) -> MyDataSet:
    dataset = MyDataSet(
        inputs,
        targets,
        hard=hard,
        f_mask=random_value_mask,
    )
    # Baseline stores d_mod as a closure over self, which cannot be pickled by
    # spawn-based DataLoader workers. Rebinding only that callable preserves the
    # exact WVEmb/masking formula while keeping baseline/** untouched.
    dataset.d_mod = embedding_mask_start
    return dataset


# ------------------------------------------------------------------
# 【FunctionDef：_seed_worker】函数 _seed_worker：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：worker_id, base_seed。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _seed_worker(worker_id: int, base_seed: int) -> None:
    worker_seed = (int(base_seed) + int(worker_id)) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


# ------------------------------------------------------------------
# 【FunctionDef：_make_loader】函数 _make_loader：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：dataset, config, shuffle, loader_seed。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _make_loader(
    dataset: MyDataSet,
    config: DataConfig,
    shuffle: bool,
    loader_seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(loader_seed))
    # 【关键步骤】批处理装载：这里决定 batch、shuffle、worker 和样本顺序语义。
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        generator=generator,
        worker_init_fn=partial(_seed_worker, base_seed=int(loader_seed)),
        persistent_workers=bool(config.num_workers > 0),
    )


# ------------------------------------------------------------------
# 【FunctionDef：build_train_loader】按配置构造并返回目标对象。
# 参数：raw_data, data_config, epoch。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def build_train_loader(
    raw_data: RawDataFrames,
    data_config: DataConfig,
    epoch: int,
) -> DataLoader:
    config = data_config.normalized()
    epoch_seed = int(config.seed) + int(epoch)
    seed_everything(epoch_seed)
    windows = mix_data_gen(
        list(raw_data.train),
        config.train_size1,
        config.train_size2,
        n_jobs=config.generation_jobs,
        if_time_reshap=True,
    )
    inputs, targets = windows_to_tensors(windows)
    dataset = _make_dataset(inputs, targets, hard=config.hard_ratio)
    loader = _make_loader(dataset, config, shuffle=True, loader_seed=epoch_seed)
    loader.chapter3_raw_window_fingerprint = full_tensor_pair_hash(inputs, targets)
    return loader


# ------------------------------------------------------------------
# 【FunctionDef：_build_full_testing_windows】函数 _build_full_testing_windows：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：test_frames, max_windows。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _build_full_testing_windows(
    test_frames: Sequence[pd.DataFrame],
    max_windows: Optional[int] = None,
) -> List[List[np.ndarray]]:
    windows: List[List[np.ndarray]] = []
    for frame in test_frames:
        for start in range(0, frame.shape[0] - WINDOW_SIZE, WINDOW_SIZE):
            features, labels = to_dict(frame.iloc[start : start + WINDOW_SIZE])
            windows.append([features, labels])
            if max_windows is not None and len(windows) >= max_windows:
                return windows
    return windows


# ------------------------------------------------------------------
# 【FunctionDef：build_eval_loaders】按配置构造并返回目标对象。
# 参数：raw_data, data_config。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def build_eval_loaders(raw_data: RawDataFrames, data_config: DataConfig) -> EvalLoaders:
    config = data_config.normalized()
    seed_everything(config.seed)

    valid_windows = mix_data_gen(
        list(raw_data.train),
        config.valid_size1,
        config.valid_size2,
        n_jobs=config.generation_jobs,
        if_time_reshap=True,
    )
    testing_mini_windows = target_domain_data_gen(
        raw_data.test[2],
        config.testing_mini_size1,
        config.testing_mini_size2,
        n_jobs=config.generation_jobs,
    )
    targetmini_windows = target_domain_data_gen(
        raw_data.test[2],
        config.targetmini_size1,
        config.targetmini_size2,
        n_jobs=config.generation_jobs,
    )
    full_testing_windows = _build_full_testing_windows(
        raw_data.test,
        max_windows=config.full_testing_max_windows,
    )

    # ------------------------------------------------------------------
    # 【FunctionDef：dataset】函数 dataset：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：windows。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def dataset(windows: List[List[np.ndarray]]) -> MyDataSet:
        inputs, targets = windows_to_tensors(windows)
        return _make_dataset(inputs, targets, hard=None)

    return EvalLoaders(
        valid=_make_loader(dataset(valid_windows), config, shuffle=False, loader_seed=config.seed + 1001),
        testing_loader_mini=_make_loader(
            dataset(testing_mini_windows), config, shuffle=False, loader_seed=config.seed + 1002
        ),
        targetmini=_make_loader(
            dataset(targetmini_windows), config, shuffle=False, loader_seed=config.seed + 1003
        ),
        testing_loader=_make_loader(
            dataset(full_testing_windows), config, shuffle=False, loader_seed=config.seed + 1004
        ),
    )


__all__ = [
    "DataConfig",
    "EvalLoaders",
    "RawDataFrames",
    "build_eval_loaders",
    "build_train_loader",
    "data_file_manifest",
    "data_manifest_fingerprint",
    "embedding_mask_start",
    "load_raw_data",
    "random_value_mask",
    "windows_to_tensors",
]
