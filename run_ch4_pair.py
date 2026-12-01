"""Run a ModernTCN variant or the paired Chapter 4 experiment.

Use Python 3.11 with PyTorch 2.1.0 and CUDA 12.1. Point --data-root
to the directory containing the original 训练数据集 and 验证数据集 folders.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


SEED = 3407
TRAIN_WINDOWS = 20_000
VALID_WINDOWS = 2_000
SELECTION_WINDOWS = 1_000
SELECTION_SEED = SEED + 2
SELECTION_RULE = "minimum_testing_loader_mini_cross_entropy"
TARGET_WINDOWS = 1_000
COMPLEX_WINDOWS = 5_214
WINDOW_LENGTH = 1024
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.00256
MILESTONES = (45, 75)
GAMMA = 0.5
WEIGHT_DECAY = 0.01
MASK_RATIO = 0.80
VARIANTS = ("baseline", "block_ms")


def model_config(variant):
    return {
        "M": 5, "num_classes": 12, "D": 128, "large_sizes": 51, "small_size": 5,
        "ffn_ratio": 2, "num_layers": 24, "head_dropout": 0.5,
        "multiscale_kernels": [9, 21, 51] if variant == "block_ms" else None,
    }


@dataclass(frozen=True)
class Split:
    inputs: object
    targets: object
    fingerprint: str


def source_fingerprints(project_root):
    paths = (
        "ModernTCN.py",
        "my_datastes.py",
        "mix_data_pos_all.py",
        "ch4_experiment/data.py",
        "ch4_experiment/engine.py",
        "ch4_experiment/plots.py",
        "ch4_experiment/utils.py",
    )
    return {
        name: hashlib.sha256(
            (project_root / name).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for name in paths
    }


def make_split(windows, expected_count, data, utils):
    inputs, targets = data.windows_to_tensors(windows)
    if targets.ndim == 3 and targets.shape[-1] == 1:
        targets = targets.squeeze(-1)
    if inputs.shape != (expected_count, WINDOW_LENGTH, 5):
        raise ValueError(f"Incorrect input shape: {tuple(inputs.shape)}")
    if targets.shape != (expected_count, WINDOW_LENGTH):
        raise ValueError(f"Incorrect target shape: {tuple(targets.shape)}")
    if int(targets.min()) < 0 or int(targets.max()) > 11:
        raise ValueError("Expected 12 classes indexed from 0 to 11")
    return Split(inputs, targets, utils.full_tensor_pair_hash(inputs, targets))


def source_split(frames, count, seed, data, utils):
    utils.seed_everything(seed)
    windows = data.mix_data_gen(
        frames, count // 100, 100, n_jobs=1, if_time_reshap=True
    )
    return make_split(windows, count, data, utils)


def build_selection_split(test_file, data, utils):
    test_iii = data.read_txt(str(test_file))
    utils.seed_everything(SELECTION_SEED)
    windows = data.target_domain_data_gen(test_iii, 20, 50, n_jobs=1)
    return make_split(windows, SELECTION_WINDOWS, data, utils)


def target_splits(test_files, data, utils):
    frames = [data.read_txt(str(path)) for path in test_files]
    utils.seed_everything(SEED)
    random_sample = data.target_domain_data_gen(frames[2], 10, 100, n_jobs=1)
    target = make_split(random_sample, TARGET_WINDOWS, data, utils)
    del random_sample
    complex_windows = [
        data.to_dict(frame.iloc[start : start + WINDOW_LENGTH])
        for frame in frames
        for start in range(0, len(frame) - WINDOW_LENGTH + 1, WINDOW_LENGTH)
    ]
    return {
        "targetmini": target,
        "complex_test": make_split(complex_windows, COMPLEX_WINDOWS, data, utils),
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def save_checkpoint(torch, path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def run_training(torch, model, variant, train, valid, selection, folder, protocol, config, data,
                 engine, plots, utils, device):
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=MILESTONES, gamma=GAMMA
    )
    amp_enabled = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    train_dataset = data._make_dataset(train.inputs, train.targets, hard=MASK_RATIO)
    valid_dataset = data._make_dataset(valid.inputs, valid.targets, hard=None)
    valid_loader = data._make_loader(valid_dataset, config, shuffle=False, loader_seed=SEED)
    selection_dataset = data._make_dataset(selection.inputs, selection.targets, hard=None)
    selection_loader = data._make_loader(
        selection_dataset, config, shuffle=False, loader_seed=SELECTION_SEED,
    )
    folder.mkdir(exist_ok=True)
    last_path = folder / "last.pth"
    best_path = folder / "best.pth"
    model_parameters = model_config(variant)
    start_epoch = 1
    history = []
    best = {"epoch": None, "loss": float("inf"), "weights": None}
    if last_path.is_file():
        last = torch.load(last_path, map_location="cpu", weights_only=True)
        if last["protocol"] != protocol or last["model_config"] != model_parameters:
            raise ValueError(f"Resume configuration does not match {last_path}")
        model.load_state_dict(last["weights"])
        optimizer.load_state_dict(last["optimizer"])
        scheduler.load_state_dict(last["scheduler"])
        scaler.load_state_dict(last["scaler"])
        start_epoch = last["epoch"] + 1
        history = last["history"]
        best = last["best"]
        del last

    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_seed = SEED + epoch - 1
        utils.seed_everything(epoch_seed)
        train_loader = data._make_loader(
            train_dataset, config, shuffle=True, loader_seed=epoch_seed
        )
        learning_rate = optimizer.param_groups[0]["lr"]
        training = engine.train_one_epoch(
            model, train_loader, optimizer, device, scaler, amp_enabled=amp_enabled
        )
        validation, _, _ = engine.evaluate_model(model, valid_loader, device)
        selection_metrics, _, _ = engine.evaluate_model(model, selection_loader, device)
        if selection_metrics["loss"] < best["loss"]:
            best = {
                "epoch": epoch,
                "loss": selection_metrics["loss"],
                "source_validation_loss": validation["loss"],
                "weights": {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                },
            }
        history.append({
            "epoch": epoch, "learning_rate": learning_rate,
            "train": training, "source_validation": validation,
            "testing_loader_mini": selection_metrics,
        })
        scheduler.step()
        scheduler_state = scheduler.state_dict()
        # The milestones are already fixed by the protocol. Leave the scheduler's
        # Counter out of the tensor-only checkpoint and keep the constructed value.
        scheduler_state.pop("milestones")
        save_checkpoint(torch, last_path, {
            "epoch": epoch, "protocol": protocol, "model_config": model_parameters,
            "weights": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler_state, "scaler": scaler.state_dict(),
            "history": history, "best": best,
        })
        if epoch % 5 == 0 and epoch < EPOCHS:
            plots.save_loss_figure(history, folder / "loss.png", variant)
        print(
            f"{variant} {epoch}/{EPOCHS} train CE={training['loss']:.6f} "
            f"source validation CE={validation['loss']:.6f} "
            f"testing_loader_mini CE={selection_metrics['loss']:.6f} "
            f"best epoch={best['epoch']}", flush=True
        )

    if best["epoch"] is None:
        raise RuntimeError("No checkpoint selected on testing_loader_mini")
    save_checkpoint(torch, best_path, {
        **best, "protocol": protocol, "model_config": model_parameters,
        "selection": SELECTION_RULE,
    })
    write_json(folder / "history.json", history)
    plots.save_loss_figure(history, folder / "loss.png", variant)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variant", choices=VARIANTS, help="Train one variant; omit to train both.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    variants = (args.variant,) if args.variant else VARIANTS
    project = Path(__file__).resolve().parent
    data_root = (args.data_root or project).resolve()
    output = args.output.resolve()
    fingerprints = source_fingerprints(project)

    import torch
    from ModernTCN import ModernTCNnew
    from ch4_experiment import data, engine, plots, utils
    from sklearn.metrics import confusion_matrix

    torch_version = str(torch.__version__)
    if torch_version.split("+")[0] != "2.1.0" or torch.version.cuda != "12.1":
        raise RuntimeError(
            f"Thesis protocol requires PyTorch 2.1.0/CUDA 12.1. "
            f"Detected PyTorch {torch_version}, CUDA {torch.version.cuda}."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment.")
    device = torch.device("cuda:0")
    device_name = torch.cuda.get_device_name(0)
    if "RTX 4090" not in device_name:
        raise RuntimeError(f"Thesis protocol requires a single RTX 4090. Found: {device_name}")
    config = data.DataConfig(
        data_root=str(data_root), batch_size=BATCH_SIZE, num_workers=args.num_workers,
    ).normalized()
    train_files, test_files = data._expected_files(data_root)
    file_manifest = data.data_file_manifest(config)
    if args.resume:
        if not (output / "protocol.json").is_file():
            raise FileNotFoundError("Resume requires an existing protocol.json.")
    else:
        output.mkdir(parents=True, exist_ok=False)
    print("Preparing the fixed source training and validation windows.", flush=True)
    frames = [data.read_txt(str(path)) for path in train_files]
    train = source_split(frames, TRAIN_WINDOWS, SEED, data, utils)
    valid = source_split(frames, VALID_WINDOWS, SEED + 1, data, utils)
    del frames
    print("Preparing the fixed Test-III testing_loader_mini selection windows.", flush=True)
    selection = build_selection_split(test_files[2], data, utils)
    protocol = {
        "variants": list(variants),
        "seed": SEED, "window_length": WINDOW_LENGTH, "batch_size": BATCH_SIZE,
        "epochs": EPOCHS, "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY, "scheduler": "MultiStepLR",
        "milestones": list(MILESTONES), "gamma": GAMMA, "amp": True,
        "random_value_mask_ratio": MASK_RATIO, "num_workers": config.num_workers,
        "train_windows": TRAIN_WINDOWS, "source_validation_windows": VALID_WINDOWS,
        "targetmini_windows": TARGET_WINDOWS, "complex_test_windows": COMPLEX_WINDOWS,
        "targetmini_seed": SEED, "source_validation_window_seed": SEED + 1,
        "selection": SELECTION_RULE,
        "selection_split": "testing_loader_mini",
        "testing_loader_mini_windows": SELECTION_WINDOWS,
        "testing_loader_mini_seed": SELECTION_SEED,
        "testing_loader_mini_windows_sha256": selection.fingerprint,
        "soft_prior": False, "rcvg": False, "late_fusion": False,
        "torch": torch_version, "cuda": torch.version.cuda, "gpu": device_name,
        "data_files": file_manifest, "source_files": fingerprints,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "train_windows_sha256": train.fingerprint,
        "source_validation_windows_sha256": valid.fingerprint,
    }
    protocol_path = output / "protocol.json"
    if args.resume and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Resume protocol or input windows differ from the original run.")
    write_json(protocol_path, protocol)

    histories = {}
    for variant in variants:
        utils.seed_everything(SEED)
        model = ModernTCNnew(**model_config(variant))
        histories[variant] = run_training(
            torch, model, variant, train, valid, selection, output / variant, protocol, config,
            data, engine, plots, utils, device,
        )
        del model
        torch.cuda.empty_cache()
    if len(variants) == 2:
        train_traces = [
            [record["train"]["batch_input_trace_fingerprint"] for record in histories[variant]]
            for variant in variants
        ]
        if train_traces[0] != train_traces[1]:
            raise RuntimeError("The two runs used different shuffled and masked training inputs.")
    del train, selection

    print("Best checkpoint selection complete. Running final evaluation.", flush=True)
    splits = {"source_validation": valid, **target_splits(test_files, data, utils)}
    results = {}
    for variant in variants:
        folder = output / variant
        checkpoint = torch.load(folder / "best.pth", map_location="cpu", weights_only=True)
        model = ModernTCNnew(**model_config(variant)).to(device)
        model.load_state_dict(checkpoint["weights"])
        report = {
            "best_epoch": checkpoint["epoch"],
            "selection_rule": checkpoint["selection"],
            "selection_loss": checkpoint["loss"],
            "source_validation_loss": checkpoint["source_validation_loss"],
            "model": checkpoint["model_config"],
            "trainable_parameters": utils.trainable_parameter_count(model),
            "metrics": {},
        }
        for name, split in splits.items():
            dataset = data._make_dataset(split.inputs, split.targets, hard=None)
            loader = data._make_loader(dataset, config, shuffle=False, loader_seed=SEED)
            metrics, truth, prediction = engine.evaluate_model(model, loader, device)
            matrix = confusion_matrix(truth, prediction, labels=range(12))
            report["metrics"][name] = {
                **metrics, "window_sha256": split.fingerprint, "confusion_matrix": matrix.tolist(),
            }
            plots.save_confusion_figure(
                matrix, metrics["accuracy"], metrics["weighted_f1"],
                folder / f"confusion_{name}.png", f"{variant} / {name}",
            )
        write_json(folder / "final_report.json", report)
        results[variant] = report
        del model
    if len(variants) == 1:
        print(f"Report saved to {output / variants[0] / 'final_report.json'}", flush=True)
        return

    deltas = {
        name: {
            metric: 100 * (
                results["block_ms"]["metrics"][name][metric]
                - results["baseline"]["metrics"][name][metric]
            )
            for metric in ("accuracy", "weighted_f1")
        }
        for name in splits
    }
    write_json(output / "comparison.json", {
        "variants": results, "block_ms_minus_baseline_percentage_points": deltas,
        "training_input_traces_match": True,
    })
    print(f"Comparison saved to {output / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
