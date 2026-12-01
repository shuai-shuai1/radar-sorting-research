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


def _load_current_baseline_module() -> types.ModuleType:
    path = PROJECT_ROOT / "baseline" / "ModernTCN.py"
    spec = importlib.util.spec_from_file_location("chapter3_locked_current_modern_tcn", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


class ModelContractTest(unittest.TestCase):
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

    def test_baseline_matches_archived_original(self) -> None:
        archived = _load_archived_baseline_module()
        archived_kwargs = {**SMALL_CONFIG, "large_sizes": SMALL_CONFIG["large_size"]}
        del archived_kwargs["large_size"]
        torch.manual_seed(3407)
        reference = archived.ModernTCNnew(**archived_kwargs)
        torch.manual_seed(3407)
        candidate = Chapter3ModernTCN(variant="baseline", **SMALL_CONFIG)
        self._assert_models_equal(reference, candidate)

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

    def test_multiscale_structure_and_gradients(self) -> None:
        torch.manual_seed(3407)
        model = Chapter3ModernTCN(variant=BLOCK_MS_VARIANT, **SMALL_CONFIG)
        inputs = torch.randn(2, 32, 5, 8)
        targets = torch.randint(0, 12, (2, 32))
        logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (2, 32, 12))
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 12), targets.reshape(-1))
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

    def test_multiscale_kernel_contract_rejects_invalid_combinations(self) -> None:
        for kernels in ((9, 21, 49), (9, 20, 51), (9, 9, 51)):
            with self.subTest(kernels=kernels):
                with self.assertRaises(ValueError):
                    Chapter3ModernTCN(
                        variant=BLOCK_MS_VARIANT,
                        multiscale_kernels=kernels,
                        **SMALL_CONFIG,
                    )

    def test_default_variant_is_baseline(self) -> None:
        model = Chapter3ModernTCN(**SMALL_CONFIG)
        self.assertEqual(model.variant, "baseline")
        self.assertIsNone(model.multiscale_kernels)

    def test_structural_reparameterization_is_equivalent(self) -> None:
        inputs = torch.randn(1, 32, 5, 8)
        for variant in ("baseline", BLOCK_MS_VARIANT):
            torch.manual_seed(3407)
            model = Chapter3ModernTCN(variant=variant, **SMALL_CONFIG).eval()
            with torch.no_grad():
                before = model(inputs)
            model.structural_reparam()
            with torch.no_grad():
                after = model(inputs)
            self.assertLessEqual((before - after).abs().max().item(), 1e-5, variant)

    def test_checkpoint_round_trip_is_strict(self) -> None:
        torch.manual_seed(3407)
        model = Chapter3ModernTCN(variant=BLOCK_MS_VARIANT, **SMALL_CONFIG).eval()
        inputs = torch.randn(1, 32, 5, 8)
        with torch.no_grad():
            expected = model(inputs)
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "checkpoint.pth"
            torch.save(
                {
                    "chapter": 3,
                    "variant": model.variant,
                    "model_config": model.model_config(),
                    "model_state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            restored = Chapter3ModernTCN(**checkpoint["model_config"]).eval()
            restored.load_state_dict(checkpoint["model_state_dict"], strict=True)
            with torch.no_grad():
                actual = restored(inputs)
        self.assertTrue(torch.equal(expected, actual))

    def test_baseline_rejects_multiscale_configuration(self) -> None:
        with self.assertRaises(ValueError):
            Chapter3ModernTCN(
                variant="baseline",
                multiscale_kernels=(9, 21, 51),
                **SMALL_CONFIG,
            )


if __name__ == "__main__":
    unittest.main()
