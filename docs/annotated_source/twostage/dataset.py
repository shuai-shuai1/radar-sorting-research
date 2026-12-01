# ============================================================================
# 注释副本：twostage/dataset.py
# 模块定位：Stage 2 数据集与先验装配
# 状态标记：活跃依赖
# 核心职责：加载 NPY/NPZ 缓存，构造 WVEmb 主输入、12 类先验和 6 维 prior_meta，支持训练池切换
# 技术路径：NPY/NPZ 缓存 -> WVEmb 主输入 + 12 类 prior + 6 维 prior_meta + 标签
# 输入/输出：统一 train/valid/testing 的样本契约，并支持训练池切换。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.utils.data as data

from config import NUM_CLASSES, resolve_paths
from utils import ensure_in_path


# ------------------------------------------------------------------
# 【FunctionDef：_resolve_fmask】函数 _resolve_fmask：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：mode。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _resolve_fmask(mode: str) -> Callable:
    if mode == "r":
        return lambda x: torch.rand_like(x) * 2 - 1
    if mode == "m":
        return lambda x: torch.mean(x, axis=0)
    if mode == "c":
        return lambda x: torch.zeros_like(x)
    raise ValueError(f"unsupported fmask mode: {mode}")


# ------------------------------------------------------------------
# 【FunctionDef：_load_windows】函数 _load_windows：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：split, windows_dir。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _load_windows(split: str, windows_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    x = np.load(windows_dir / f"{split}_inputs.npy", allow_pickle=False)
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    y = np.load(windows_dir / f"{split}_targets.npy", allow_pickle=False)
    return x, y


# ------------------------------------------------------------------
# 【FunctionDef：_load_priors】函数 _load_priors：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：split, priors_dir。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _load_priors(split: str, priors_dir: Path):
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    p = np.load(priors_dir / f"{split}_priors.npz", allow_pickle=False)
    prior_margin = p["prior_margin"] if "prior_margin" in p.files else np.zeros_like(p["prior_confidence"])
    largest_cluster_ratio = (
        p["largest_cluster_ratio"] if "largest_cluster_ratio" in p.files else np.zeros_like(p["prior_confidence"])
    )
    return {
        "prior_vec": p["prior_vec"],
        "prior_confidence": p["prior_confidence"],
        "prior_entropy": p["prior_entropy"],
        "prior_margin": prior_margin,
        "all_noise_flag": p["all_noise_flag"],
        "fallback_flag": p["fallback_flag"],
        "largest_cluster_ratio": largest_cluster_ratio,
    }


# ------------------------------------------------------------------
# 【FunctionDef：_load_train_pool】函数 _load_train_pool：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：pool_dir。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _load_train_pool(pool_dir: Path):
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    x = np.load(pool_dir / "train_inputs.npy", allow_pickle=False)
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    y = np.load(pool_dir / "train_targets.npy", allow_pickle=False)
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    p = np.load(pool_dir / "train_priors.npz", allow_pickle=False)
    prior_margin = p["prior_margin"] if "prior_margin" in p.files else np.zeros_like(p["prior_confidence"])
    largest_cluster_ratio = (
        p["largest_cluster_ratio"] if "largest_cluster_ratio" in p.files else np.zeros_like(p["prior_confidence"])
    )
    return x, y, {
        "prior_vec": p["prior_vec"],
        "prior_confidence": p["prior_confidence"],
        "prior_entropy": p["prior_entropy"],
        "prior_margin": prior_margin,
        "all_noise_flag": p["all_noise_flag"],
        "fallback_flag": p["fallback_flag"],
        "largest_cluster_ratio": largest_cluster_ratio,
    }


# ------------------------------------------------------------------
# 【FunctionDef：_load_split_meta】函数 _load_split_meta：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：windows_dir。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _load_split_meta(windows_dir: Path):
    meta_path = windows_dir / "split_meta.json"
    if not meta_path.exists():
        return {}
    import json

    return json.loads(meta_path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------
# 【ClassDef：TwoStageDataset】类 TwoStageDataset：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：data.Dataset。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class TwoStageDataset(data.Dataset):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：base_dataset, prior_vec, prior_meta。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, base_dataset: data.Dataset, prior_vec: np.ndarray, prior_meta: np.ndarray):
        self.base_dataset = base_dataset
        self.prior_vec = torch.as_tensor(prior_vec, dtype=torch.float32)
        self.prior_meta = torch.as_tensor(prior_meta, dtype=torch.float32)

        n = len(base_dataset)
        if int(self.prior_vec.shape[0]) != n:
            raise ValueError(f"prior_vec N mismatch: {self.prior_vec.shape[0]} != {n}")
        if int(self.prior_meta.shape[0]) != n:
            raise ValueError(f"prior_meta N mismatch: {self.prior_meta.shape[0]} != {n}")
        if int(self.prior_vec.shape[1]) != NUM_CLASSES:
            raise ValueError(f"prior_vec C mismatch: {self.prior_vec.shape[1]} != {NUM_CLASSES}")

    # ------------------------------------------------------------------
    # 【FunctionDef：__len__】函数 __len__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.base_dataset)

    # ------------------------------------------------------------------
    # 【FunctionDef：__getitem__】函数 __getitem__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：idx。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __getitem__(self, idx):
        x, y = self.base_dataset[idx]
        return x, self.prior_vec[idx], self.prior_meta[idx], y


# ------------------------------------------------------------------
# 【FunctionDef：load_split_dataset】读取或构造调用方需要的数据对象。
# 参数：split, learnable_emb, hard, fmask, train_pool_id。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def load_split_dataset(
    split: str,
    learnable_emb: bool = False,
    hard: Optional[float] = None,
    fmask: str = "r",
    train_pool_id: Optional[int] = None,
):
    paths = resolve_paths()
    ensure_in_path(paths.baseline_root)

    from my_datastes import MyDataSet, MyDataSet_woEmb

    split_meta = _load_split_meta(paths.windows_dir)
    if split == "train" and train_pool_id is not None:
        pool_dir = paths.windows_dir / "train_pools" / f"pool_{int(train_pool_id):02d}"
        if pool_dir.exists():
            x, y, p = _load_train_pool(pool_dir)
        elif int(train_pool_id) == 0:
            # Backward compatibility: allow pool_00 to fall back to canonical train cache.
            x, y = _load_windows(split, paths.windows_dir)
            p = _load_priors(split, paths.priors_dir)
        else:
            raise FileNotFoundError(f"train pool not found: {pool_dir}")
    else:
        x, y = _load_windows(split, paths.windows_dir)
        p = _load_priors(split, paths.priors_dir)

    if split in split_meta:
        expected = int(split_meta[split].get("n_windows", x.shape[0]))
        if int(x.shape[0]) != expected:
            raise ValueError(f"split {split}: windows size mismatch with split_meta ({x.shape[0]} != {expected})")
    if x.shape[0] != p["prior_vec"].shape[0]:
        raise ValueError(f"split {split}: windows/prior size mismatch")

    prior_meta = np.stack(
        [
            p["prior_confidence"],
            p["prior_entropy"],
            p["all_noise_flag"],
            p["fallback_flag"],
            p["prior_margin"],
            p["largest_cluster_ratio"],
        ],
        axis=1,
    ).astype(np.float32)

    x_t = torch.from_numpy(x.astype(np.float32))
    y_t = torch.from_numpy(y.astype(np.int64))

    if learnable_emb:
        base = MyDataSet_woEmb(x_t, y_t, hard=hard)
    else:
        base = MyDataSet(x_t, y_t, hard=hard, f_mask=_resolve_fmask(fmask))

    ds = TwoStageDataset(base_dataset=base, prior_vec=p["prior_vec"], prior_meta=prior_meta)
    return ds


# ------------------------------------------------------------------
# 【FunctionDef：make_loader】按配置构造并返回目标对象。
# 参数：split, batch_size, shuffle, num_workers, pin_memory, learnable_emb, hard, fmask, train_pool_id。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def make_loader(
    split: str,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    learnable_emb: bool = False,
    hard: Optional[float] = None,
    fmask: str = "r",
    train_pool_id: Optional[int] = None,
):
    ds = load_split_dataset(
        split=split,
        learnable_emb=learnable_emb,
        hard=hard,
        fmask=fmask,
        train_pool_id=train_pool_id,
    )
    # 【关键步骤】批处理装载：这里决定 batch、shuffle、worker 和样本顺序语义。
    return data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
