# ============================================================================
# 注释副本：chapter3/tests/test_resume.py
# 模块定位：恢复身份、原子检查点和 pending best 修复
# 状态标记：测试
# 核心职责：恢复身份、原子检查点和 pending best 修复
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

import copy
from pathlib import Path
import tempfile
import unittest

import torch

from chapter3.model import Chapter3ModernTCN
from chapter3.train import (
    _atomic_torch_save,
    _recover_best_checkpoint,
    _validate_resume_checkpoint,
)
from chapter3.utils import (
    RELEASE_LOCK_PATH,
    SOURCE_LOCK_PATH,
    canonical_json_hash,
    chapter3_code_fingerprint,
    sha256_lf_normalized,
)


# ------------------------------------------------------------------
# 【ClassDef：ResumeTest】类 ResumeTest：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：unittest.TestCase。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class ResumeTest(unittest.TestCase):
    # ------------------------------------------------------------------
    # 【FunctionDef：setUp】函数 setUp：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def setUp(self) -> None:
        # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
        self.model = Chapter3ModernTCN(
            M=5,
            num_classes=12,
            D=8,
            num_layers=1,
            large_size=51,
            small_size=5,
            ffn_ratio=2,
            head_dropout=0.0,
            backbone_dropout=0.0,
            stem=False,
            variant="baseline",
        )
        self.experiment_config = {
            "schema_version": 1,
            "chapter": 3,
            "variant": "baseline",
            "model": self.model.model_config(),
        }
        self.data_fingerprint = "data-fingerprint"
        self.code_fingerprint = chapter3_code_fingerprint()
        self.checkpoint = {
            "chapter": 3,
            "checkpoint_kind": "last_epoch",
            "variant": "baseline",
            "model_config": self.model.model_config(),
            "experiment_config": self.experiment_config,
            "experiment_config_hash": canonical_json_hash(self.experiment_config),
            "data_fingerprint": self.data_fingerprint,
            "source_lock_sha256": sha256_lf_normalized(SOURCE_LOCK_PATH),
            "release_lock_sha256": sha256_lf_normalized(RELEASE_LOCK_PATH),
            "chapter3_code_fingerprint": self.code_fingerprint,
        }

    # ------------------------------------------------------------------
    # 【FunctionDef：test_resume_validation_accepts_only_exact_identity】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_resume_validation_accepts_only_exact_identity(self) -> None:
        _validate_resume_checkpoint(
            self.checkpoint,
            # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
            model=self.model,
            experiment_config=self.experiment_config,
            data_fingerprint=self.data_fingerprint,
            code_fingerprint=self.code_fingerprint,
        )
        changed = copy.deepcopy(self.checkpoint)
        changed["data_fingerprint"] = "different-data"
        with self.assertRaisesRegex(RuntimeError, "data_fingerprint"):
            _validate_resume_checkpoint(
                changed,
                # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
                model=self.model,
                experiment_config=self.experiment_config,
                data_fingerprint=self.data_fingerprint,
                code_fingerprint=self.code_fingerprint,
            )

    # ------------------------------------------------------------------
    # 【FunctionDef：test_atomic_checkpoint_replace_leaves_no_temporary_file】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_atomic_checkpoint_replace_leaves_no_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "last.pth"
            _atomic_torch_save({"epoch": 1}, path)
            _atomic_torch_save({"epoch": 2}, path)
            # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
            self.assertEqual(torch.load(path, map_location="cpu")["epoch"], 2)
            self.assertFalse(path.with_suffix(".pth.tmp").exists())

    # ------------------------------------------------------------------
    # 【FunctionDef：test_resume_promotes_a_committed_pending_best_checkpoint】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_resume_promotes_a_committed_pending_best_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            best_path = root / "best.pth"
            pending_path = root / "best.pending.pth"
            pending = copy.deepcopy(self.checkpoint)
            pending.update(
                {
                    "epoch": 1,
                    "selection_loss": 0.25,
                    "model_state_dict": self.model.state_dict(),
                }
            )
            # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
            torch.save(pending, pending_path)
            _recover_best_checkpoint(
                checkpoint_path=best_path,
                pending_checkpoint_path=pending_path,
                # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
                model=self.model,
                best_epoch=1,
                best_loss=0.25,
                experiment_config=self.experiment_config,
                data_fingerprint=self.data_fingerprint,
                code_fingerprint=self.code_fingerprint,
            )
            self.assertTrue(best_path.is_file())
            self.assertFalse(pending_path.exists())
            # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
            self.assertEqual(torch.load(best_path, map_location="cpu")["epoch"], 1)


if __name__ == "__main__":
    unittest.main()
