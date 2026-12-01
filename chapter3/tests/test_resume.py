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


class ResumeTest(unittest.TestCase):
    def setUp(self) -> None:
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

    def test_resume_validation_accepts_only_exact_identity(self) -> None:
        _validate_resume_checkpoint(
            self.checkpoint,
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
                model=self.model,
                experiment_config=self.experiment_config,
                data_fingerprint=self.data_fingerprint,
                code_fingerprint=self.code_fingerprint,
            )

    def test_atomic_checkpoint_replace_leaves_no_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "last.pth"
            _atomic_torch_save({"epoch": 1}, path)
            _atomic_torch_save({"epoch": 2}, path)
            self.assertEqual(torch.load(path, map_location="cpu")["epoch"], 2)
            self.assertFalse(path.with_suffix(".pth.tmp").exists())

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
            torch.save(pending, pending_path)
            _recover_best_checkpoint(
                checkpoint_path=best_path,
                pending_checkpoint_path=pending_path,
                model=self.model,
                best_epoch=1,
                best_loss=0.25,
                experiment_config=self.experiment_config,
                data_fingerprint=self.data_fingerprint,
                code_fingerprint=self.code_fingerprint,
            )
            self.assertTrue(best_path.is_file())
            self.assertFalse(pending_path.exists())
            self.assertEqual(torch.load(best_path, map_location="cpu")["epoch"], 1)


if __name__ == "__main__":
    unittest.main()
