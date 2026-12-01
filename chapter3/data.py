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

    def to_dict(self) -> Dict[str, object]:
        return asdict(self.normalized())


@dataclass(frozen=True)
class RawDataFrames:
    train: Tuple[pd.DataFrame, ...]
    test: Tuple[pd.DataFrame, ...]
    fingerprint: str
    file_manifest: Tuple[Dict[str, object], ...]


@dataclass(frozen=True)
class EvalLoaders:
    valid: DataLoader
    testing_loader_mini: DataLoader
    targetmini: DataLoader
    testing_loader: DataLoader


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


def _full_file_hash(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be positive")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def load_raw_data(data_config: DataConfig) -> RawDataFrames:
    config = data_config.normalized()
    root = Path(config.data_root)
    train_files, test_files = _expected_files(root)
    manifest = tuple(data_file_manifest(config))
    train = tuple(read_txt(str(path)) for path in train_files)
    test = tuple(read_txt(str(path)) for path in test_files)
    return RawDataFrames(
        train=train,
        test=test,
        fingerprint=data_manifest_fingerprint(manifest),
        file_manifest=manifest,
    )


def windows_to_tensors(windows: List[List[np.ndarray]]) -> Tuple[torch.Tensor, torch.Tensor]:
    if not windows:
        raise ValueError("window collection is empty")
    inputs = np.asarray([window[0] for window in windows], dtype=np.float32)
    targets = np.asarray([window[-1] for window in windows], dtype=np.int64) - 1
    return torch.from_numpy(inputs), torch.from_numpy(targets)


def random_value_mask(x: torch.Tensor) -> torch.Tensor:
    return torch.rand_like(x) * 2 - 1


def embedding_mask_start(value: float) -> np.int64:
    """Pickle-safe equivalent of Baseline MyDataSet's local d_mod lambda."""
    return np.floor(8 * np.log2(value)).astype(np.int64) + 1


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


def _seed_worker(worker_id: int, base_seed: int) -> None:
    worker_seed = (int(base_seed) + int(worker_id)) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _make_loader(
    dataset: MyDataSet,
    config: DataConfig,
    shuffle: bool,
    loader_seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(loader_seed))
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
