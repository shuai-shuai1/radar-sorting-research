# ============================================================================
# 注释副本：chapter3/tests/test_model_contract.py
# 模块定位：模型等价、多尺度结构/梯度、非法配置、重参数化、checkpoint
# 状态标记：测试
# 核心职责：模型等价、多尺度结构/梯度、非法配置、重参数化、checkpoint
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import types
import unittest

import torch

from chapter3.model import (
    BLOCK_MS_VARIANT,
    Chapter3ModernTCN,
    MultiScaleReparamLargeKernelConv,
)
from chapter3.utils import PROJECT_ROOT, SOURCE_LOCK_PATH


SMALL_CONFIG = {
    "M": 5,
    "num_classes": 12,
    "D": 8,
    "num_layers": 2,
    "large_size": 51,
    "small_size": 5,
    "ffn_ratio": 2,
    "head_dropout": 0.0,
    "backbone_dropout": 0.0,
    "stem": False,
}


# ------------------------------------------------------------------
# 【FunctionDef：_load_current_baseline_module】函数 _load_current_baseline_module：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：无显式业务参数。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _load_current_baseline_module() -> types.ModuleType:
    path = PROJECT_ROOT / "baseline" / "ModernTCN.py"
    spec = importlib.util.spec_from_file_location("chapter3_locked_current_modern_tcn", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------
# 【FunctionDef：_load_archived_baseline_module】函数 _load_archived_baseline_module：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：无显式业务参数。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _load_archived_baseline_module() -> types.ModuleType:
    with SOURCE_LOCK_PATH.open("r", encoding="utf-8") as handle:
        archived = json.load(handle)["archived_baseline"]
    git_dir = Path(
        os.environ.get(
            "CHAPTER3_ARCHIVE_GIT_DIR",
            archived.get("local_git_dir_hint", ""),
        )
    )
    if not git_dir.is_dir():
        raise unittest.SkipTest(
            "portable checkout has no local archive; current locked Baseline equivalence remains covered"
        )
    source = subprocess.check_output(
        [
            "git",
            f"--git-dir={git_dir}",
            "show",
            f"{archived['commit']}:{archived['path']}",
        ],
        text=True,
        encoding="utf-8",
    )
    module = types.ModuleType("chapter3_archived_modern_tcn")
    module.__file__ = f"{git_dir}:{archived['path']}"
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


# ------------------------------------------------------------------
# 【ClassDef：ModelContractTest】类 ModelContractTest：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：unittest.TestCase。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class ModelContractTest(unittest.TestCase):
    # ------------------------------------------------------------------
    # 【FunctionDef：_assert_models_equal】函数 _assert_models_equal：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：reference, candidate。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def _assert_models_equal(self, reference, candidate) -> None:
        reference_state = reference.state_dict()
        candidate_state = candidate.state_dict()
        self.assertEqual(list(reference_state), list(candidate_state))
        for key in reference_state:
            self.assertTrue(torch.equal(reference_state[key], candidate_state[key]), key)
        inputs = torch.randn(1, 32, 5, 8)
        reference.eval()
        candidate.eval()
        with torch.no_grad():
            difference = (reference(inputs) - candidate(inputs)).abs().max().item()
        self.assertEqual(difference, 0.0)

    # ------------------------------------------------------------------
    # 【FunctionDef：test_baseline_matches_archived_original】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_baseline_matches_archived_original(self) -> None:
        archived = _load_archived_baseline_module()
        archived_kwargs = {**SMALL_CONFIG, "large_sizes": SMALL_CONFIG["large_size"]}
        del archived_kwargs["large_size"]
        torch.manual_seed(3407)
        reference = archived.ModernTCNnew(**archived_kwargs)
        torch.manual_seed(3407)
        candidate = Chapter3ModernTCN(variant="baseline", **SMALL_CONFIG)
        self._assert_models_equal(reference, candidate)

    # ------------------------------------------------------------------
    # 【FunctionDef：test_baseline_matches_locked_single_scale_path】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_baseline_matches_locked_single_scale_path(self) -> None:
        current = _load_current_baseline_module()
        current.USE_MULTISCALE_DW = False
        current_kwargs = {**SMALL_CONFIG, "large_sizes": SMALL_CONFIG["large_size"]}
        del current_kwargs["large_size"]
        torch.manual_seed(3407)
        reference = current.ModernTCNnew(**current_kwargs)
        torch.manual_seed(3407)
        candidate = Chapter3ModernTCN(variant="baseline", **SMALL_CONFIG)
        self._assert_models_equal(reference, candidate)

    # ------------------------------------------------------------------
    # 【FunctionDef：test_block_ms_matches_frozen_chapter4_backbone】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_block_ms_matches_frozen_chapter4_backbone(self) -> None:
        current = _load_current_baseline_module()
        current.USE_MULTISCALE_DW = True
        current_kwargs = {**SMALL_CONFIG, "large_sizes": SMALL_CONFIG["large_size"]}
        del current_kwargs["large_size"]
        torch.manual_seed(3407)
        reference = current.ModernTCNnew(**current_kwargs)
        torch.manual_seed(3407)
        candidate = Chapter3ModernTCN(variant=BLOCK_MS_VARIANT, **SMALL_CONFIG)
        self._assert_models_equal(reference, candidate)

    # ------------------------------------------------------------------
    # 【FunctionDef：test_multiscale_structure_and_gradients】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_multiscale_structure_and_gradients(self) -> None:
        torch.manual_seed(3407)
        # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
        model = Chapter3ModernTCN(variant=BLOCK_MS_VARIANT, **SMALL_CONFIG)
        inputs = torch.randn(2, 32, 5, 8)
        targets = torch.randint(0, 12, (2, 32))
        logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (2, 32, 12))
        # 【关键步骤】损失计算：注意标签形状、忽略位置和多分支权重。
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 12), targets.reshape(-1))
        # 【关键步骤】反向传播：此前应已完成非有限值检查和必要的梯度缩放。
        loss.backward()
        for block in model.stages.blocks:
            self.assertIsInstance(block.dw, MultiScaleReparamLargeKernelConv)
            self.assertEqual(block.dw.kernel_sizes, (9, 21, 51))
            self.assertEqual(
                [branch.small_kernel for branch in block.dw.branches],
                [None, None, 5],
            )
            self.assertEqual(
                [hasattr(branch, "small_conv") for branch in block.dw.branches],
                [False, False, True],
            )
            self.assertIsNotNone(block.dw.branch_logits.grad)
            self.assertTrue(torch.isfinite(block.dw.branch_logits.grad).all())

    # ------------------------------------------------------------------
    # 【FunctionDef：test_multiscale_kernel_contract_rejects_invalid_combinations】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_multiscale_kernel_contract_rejects_invalid_combinations(self) -> None:
        for kernels in ((9, 21, 49), (9, 20, 51), (9, 9, 51)):
            with self.subTest(kernels=kernels):
                with self.assertRaises(ValueError):
                    Chapter3ModernTCN(
                        variant=BLOCK_MS_VARIANT,
                        multiscale_kernels=kernels,
                        **SMALL_CONFIG,
                    )

    # ------------------------------------------------------------------
    # 【FunctionDef：test_default_variant_is_baseline】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_default_variant_is_baseline(self) -> None:
        # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
        model = Chapter3ModernTCN(**SMALL_CONFIG)
        self.assertEqual(model.variant, "baseline")
        self.assertIsNone(model.multiscale_kernels)

    # ------------------------------------------------------------------
    # 【FunctionDef：test_structural_reparameterization_is_equivalent】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_structural_reparameterization_is_equivalent(self) -> None:
        inputs = torch.randn(1, 32, 5, 8)
        for variant in ("baseline", BLOCK_MS_VARIANT):
            torch.manual_seed(3407)
            # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
            model = Chapter3ModernTCN(variant=variant, **SMALL_CONFIG).eval()
            with torch.no_grad():
                before = model(inputs)
            model.structural_reparam()
            with torch.no_grad():
                after = model(inputs)
            self.assertLessEqual((before - after).abs().max().item(), 1e-5, variant)

    # ------------------------------------------------------------------
    # 【FunctionDef：test_checkpoint_round_trip_is_strict】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_checkpoint_round_trip_is_strict(self) -> None:
        torch.manual_seed(3407)
        # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
        model = Chapter3ModernTCN(variant=BLOCK_MS_VARIANT, **SMALL_CONFIG).eval()
        inputs = torch.randn(1, 32, 5, 8)
        with torch.no_grad():
            expected = model(inputs)
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "checkpoint.pth"
            # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
            torch.save(
                {
                    "chapter": 3,
                    "variant": model.variant,
                    "model_config": model.model_config(),
                    "model_state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
            # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            restored = Chapter3ModernTCN(**checkpoint["model_config"]).eval()
            # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
            restored.load_state_dict(checkpoint["model_state_dict"], strict=True)
            with torch.no_grad():
                actual = restored(inputs)
        self.assertTrue(torch.equal(expected, actual))

    # ------------------------------------------------------------------
    # 【FunctionDef：test_baseline_rejects_multiscale_configuration】在无参数更新条件下计算评估指标。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def test_baseline_rejects_multiscale_configuration(self) -> None:
        with self.assertRaises(ValueError):
            Chapter3ModernTCN(
                variant="baseline",
                multiscale_kernels=(9, 21, 51),
                **SMALL_CONFIG,
            )


if __name__ == "__main__":
    unittest.main()
