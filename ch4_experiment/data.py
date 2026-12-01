from dataclasses import dataclass, replace
from functools import partial
import hashlib
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from mix_data_pos_all import TAG_LEN, mix_data_gen, read_txt, target_domain_data_gen, to_dict
from my_datastes import MyDataSet


@dataclass(frozen=True)
class DataConfig:
    data_root: str
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = True

    def normalized(self):
        if self.batch_size < 1 or self.num_workers < 0:
            raise ValueError("Batch size must be positive and number of workers nonnegative")
        return replace(self, data_root=str(Path(self.data_root).expanduser().resolve()))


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
    # exact WVEmb/masking formula without changing the upstream dataset.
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
