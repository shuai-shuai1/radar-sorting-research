import unittest
import pickle
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from chapter3.data import MyDataSet, _full_file_hash, _make_dataset, random_value_mask
from chapter3.engine import (
    evaluate_model,
    train_one_epoch,
    training_batch_trace_sample_hash,
)
from chapter3.model import BLOCK_MS_VARIANT, Chapter3ModernTCN
from chapter3.utils import full_tensor_pair_hash, sampled_tensor_pair_hash, seed_everything


SMALL_MODEL = {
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


class TrainingSmokeTest(unittest.TestCase):
    def test_data_file_hash_covers_complete_file(self) -> None:
        payload = b"first" + (b"middle" * 100) + b"last"
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "data.bin"
            path.write_bytes(payload)
            self.assertEqual(_full_file_hash(path, chunk_bytes=17), hashlib.sha256(payload).hexdigest())

    def test_wvemb_dataset_adapter_is_pickle_safe_and_equivalent(self) -> None:
        inputs = torch.linspace(0.0, 100.0, steps=8 * 5).reshape(1, 8, 5)
        targets = torch.zeros(1, 8, 1, dtype=torch.long)
        adapted = _make_dataset(inputs, targets, hard=0.8)
        pickle.dumps(adapted)

        seed_everything(3407)
        expected_dataset = MyDataSet(
            inputs,
            targets,
            hard=0.8,
            pos_d=128,
            f_mask=random_value_mask,
        )
        expected, _ = expected_dataset[0]
        seed_everything(3407)
        actual, _ = adapted[0]
        self.assertTrue(torch.equal(expected, actual))

    def test_sampled_training_input_hash_detects_changes(self) -> None:
        inputs = torch.zeros(2, 128, 5, 8)
        targets = torch.zeros(2, 128, dtype=torch.long)
        original = sampled_tensor_pair_hash(inputs, targets)
        self.assertEqual(original, sampled_tensor_pair_hash(inputs.clone(), targets.clone()))
        changed = inputs.clone()
        changed[0, 0, 0, 0] = 1.0
        self.assertNotEqual(original, sampled_tensor_pair_hash(changed, targets))

    def test_full_window_hash_detects_changes_outside_sampled_regions(self) -> None:
        inputs = torch.zeros(10, 128, 5)
        targets = torch.zeros(10, 128, dtype=torch.long)
        sampled = sampled_tensor_pair_hash(inputs, targets)
        full = full_tensor_pair_hash(inputs, targets)
        changed = inputs.clone()
        changed[5, 64, 2] = 1.0
        self.assertEqual(sampled, sampled_tensor_pair_hash(changed, targets))
        self.assertNotEqual(full, full_tensor_pair_hash(changed, targets))

    def test_training_trace_covers_every_sample_at_boundary_pulses(self) -> None:
        inputs = torch.zeros(4, 8, 5, 8)
        targets = torch.zeros(4, 8, dtype=torch.long)
        original = training_batch_trace_sample_hash(inputs, targets)
        changed = inputs.clone()
        changed[2, -1, 4, 7] = 1.0
        self.assertNotEqual(original, training_batch_trace_sample_hash(changed, targets))

    def test_training_epoch_trace_combines_every_batch_in_order(self) -> None:
        inputs = torch.randn(5, 8, 5, 8)
        targets = torch.randint(0, 12, (5, 8))
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2, shuffle=False)
        expected = hashlib.sha256()
        for batch_index, (batch_inputs, batch_targets) in enumerate(loader):
            batch_hash = training_batch_trace_sample_hash(batch_inputs, batch_targets)
            expected.update(f"{batch_index}|{batch_hash}\n".encode("ascii"))

        seed_everything(3407)
        model = Chapter3ModernTCN(
            variant="baseline", **{**SMALL_MODEL, "num_layers": 1}
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.00256)
        metrics = train_one_epoch(
            model=model,
            loader=loader,
            optimizer=optimizer,
            device=torch.device("cpu"),
            scaler=torch.cuda.amp.GradScaler(enabled=False),
            amp_enabled=False,
        )
        self.assertEqual(metrics["batch_count"], 3)
        self.assertEqual(metrics["batch_input_trace_fingerprint"], expected.hexdigest())

    def test_inherited_wvemb_and_mask_are_reproducible(self) -> None:
        inputs = torch.linspace(0.0, 100.0, steps=8 * 5).reshape(1, 8, 5)
        targets = torch.zeros(1, 8, 1, dtype=torch.long)
        seed_everything(3407)
        first_dataset = MyDataSet(
            inputs,
            targets,
            hard=0.8,
            pos_d=128,
            f_mask=random_value_mask,
        )
        first, _ = first_dataset[0]
        seed_everything(3407)
        second_dataset = MyDataSet(
            inputs,
            targets,
            hard=0.8,
            pos_d=128,
            f_mask=random_value_mask,
        )
        second, _ = second_dataset[0]
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(tuple(first.shape), (8, 5, 128))

    def test_both_variants_complete_one_training_step(self) -> None:
        inputs = torch.randn(2, 32, 5, 8)
        targets = torch.randint(0, 12, (2, 32))
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2, shuffle=False)
        device = torch.device("cpu")

        for variant in ("baseline", BLOCK_MS_VARIANT):
            seed_everything(3407)
            model = Chapter3ModernTCN(variant=variant, **SMALL_MODEL).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.00256)
            scaler = torch.cuda.amp.GradScaler(enabled=False)
            train_metrics = train_one_epoch(
                model=model,
                loader=loader,
                optimizer=optimizer,
                device=device,
                scaler=scaler,
                amp_enabled=False,
            )
            self.assertTrue(np.isfinite(train_metrics["loss"]), variant)
            self.assertTrue(np.isfinite(train_metrics["accuracy"]), variant)
            self.assertEqual(train_metrics["batch_count"], 1)
            self.assertEqual(len(train_metrics["batch_input_trace_fingerprint"]), 64)
            eval_metrics, _, _ = evaluate_model(model, loader, device)
            self.assertTrue(np.isfinite(eval_metrics["loss"]), variant)
            self.assertIn("weighted_f1", eval_metrics)
            self.assertEqual(len(eval_metrics["per_class"]), 12)
            self.assertEqual(
                sum(class_metrics["support"] for class_metrics in eval_metrics["per_class"]),
                int(targets.numel()),
            )
            if variant == BLOCK_MS_VARIANT:
                for block in model.stages.blocks:
                    self.assertIsNotNone(block.dw.branch_logits.grad)


if __name__ == "__main__":
    unittest.main()
