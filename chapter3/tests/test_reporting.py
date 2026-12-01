from pathlib import Path
import tempfile
import unittest

import torch

from chapter3.engine import (
    save_branch_weight_figure,
    save_pair_comparison_figure,
    save_training_curves,
)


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


class ReportingTest(unittest.TestCase):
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
