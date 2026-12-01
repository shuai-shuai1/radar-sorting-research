from pathlib import Path
import sys

import torch
from torch import nn


TWOSTAGE_ROOT = Path(__file__).resolve().parents[1]
TWOSTAGE_ROOT_STR = str(TWOSTAGE_ROOT)
if TWOSTAGE_ROOT_STR not in sys.path:
    sys.path.insert(0, TWOSTAGE_ROOT_STR)

from ModernTCN_stage_ms import StageMultiBranchModernTCN  # noqa: E402


def main() -> None:
    torch.manual_seed(3407)
    model = StageMultiBranchModernTCN(
        M=5,
        num_classes=12,
        D=128,
        num_layers=24,
        ffn_ratio=2,
        head_dropout=0.5,
    )
    model.train()

    x = torch.randn(2, 1024, 5, 128)
    y = model(x)
    assert y.shape == (2, 1024, 12), f"unexpected output shape: {tuple(y.shape)}"
    assert torch.isfinite(y).all(), "output contains non-finite values"

    target = torch.randint(0, 12, (2, 1024))
    loss = nn.CrossEntropyLoss()(y.reshape(-1, 12), target.reshape(-1))
    assert torch.isfinite(loss).all(), "loss is non-finite"
    loss.backward()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    weights = model.branch_weights().detach().cpu().tolist()
    print(f"output_shape={tuple(y.shape)}")
    print(f"finite_output={bool(torch.isfinite(y).all().item())}")
    print(f"loss={float(loss.detach().item()):.6f}")
    print("backward=ok")
    print(f"trainable_params={trainable_params}")
    print(f"branch_weights={weights}")


if __name__ == "__main__":
    main()
