# ============================================================================
# 注释副本：chapter3/tests/test_reporting.py
# 模块定位：训练曲线、分支权重和成对比较图
# 状态标记：测试
# 核心职责：训练曲线、分支权重和成对比较图
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

from pathlib import Path
import tempfile
import unittest

import torch

from chapter3.engine import (
    save_branch_weight_figure,
    save_pair_comparison_figure,
    save_training_curves,
)


# ------------------------------------------------------------------
# 【FunctionDef：_report】函数 _report：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：scale。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _report(scale: float):
    per_class = [
        {
            "class_id": index + 1,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "support": 10,
        }
        for index in range(12)
    ]
    return {
        "trainable_parameters": int(9_000_000 * scale),
        "metrics": {
            split: {
                "accuracy": 0.8 * scale,
                "macro_f1": 0.79 * scale,
                "per_class": per_class,
            }
            for split in ("valid", "targetmini", "testing_loader")
        },
        "reparameterization": {"latency_ms_after": 5.0 * scale},
    }


# ------------------------------------------------------------------
# 【ClassDef：ReportingTest】类 ReportingTest：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：unittest.TestCase。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class ReportingTest(unittest.TestCase):
    # ------------------------------------------------------------------
    # 【FunctionDef：test_all_thesis_figures_are_written】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_all_thesis_figures_are_written(self) -> None:
        history = [
            {
                "epoch": 1,
                "train": {"loss": 2.0, "accuracy": 0.2},
                "valid": {"loss": 2.1, "accuracy": 0.18},
                "testing_loader_mini": {"loss": 2.2, "accuracy": 0.17},
            },
            {
                "epoch": 2,
                "train": {"loss": 1.5, "accuracy": 0.4},
                "valid": {"loss": 1.7, "accuracy": 0.35},
                "testing_loader_mini": {"loss": 1.8, "accuracy": 0.32},
            },
        ]
        branch_report = {
            "per_block": [torch.softmax(torch.tensor([-0.5, -0.5, 1.0]), dim=0).tolist()] * 24,
            "mean": torch.softmax(torch.tensor([-0.5, -0.5, 1.0]), dim=0).tolist(),
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            paths = (
                root / "training.png",
                root / "branches.png",
                root / "pair.png",
            )
            save_training_curves(history, paths[0])
            save_branch_weight_figure(branch_report, paths[1])
            save_pair_comparison_figure(_report(1.0), _report(1.01), paths[2])
            for path in paths:
                self.assertTrue(path.is_file(), path)
                self.assertGreater(path.stat().st_size, 1000, path)


if __name__ == "__main__":
    unittest.main()
