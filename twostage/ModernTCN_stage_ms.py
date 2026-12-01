from pathlib import Path
import sys
from typing import Tuple

import torch
from torch import nn


BASELINE_ROOT = Path(__file__).resolve().parents[1] / "baseline"
BASELINE_ROOT_STR = str(BASELINE_ROOT)
if BASELINE_ROOT_STR not in sys.path:
    sys.path.insert(0, BASELINE_ROOT_STR)

from ModernTCN import ReparamLargeKernelConv  # noqa: E402


class SingleScaleBlock(nn.Module):
    def __init__(
        self,
        kernel_size: int,
        small_size: int,
        dmodel: int,
        dff: int,
        nvars: int,
        small_kernel_merged: bool = False,
        drop: float = 0.0,
    ):
        super().__init__()
        kernel_size = int(kernel_size)
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        if small_size is not None and int(small_size) > kernel_size:
            raise ValueError(f"small_size must be <= kernel_size, got {small_size}>{kernel_size}")

        self.dw = ReparamLargeKernelConv(
            in_channels=nvars * dmodel,
            out_channels=nvars * dmodel,
            kernel_size=kernel_size,
            stride=1,
            groups=nvars * dmodel,
            small_kernel=small_size,
            small_kernel_merged=small_kernel_merged,
            nvars=nvars,
        )
        self.norm = nn.BatchNorm1d(dmodel)

        self.ffn1pw1 = nn.Conv1d(
            in_channels=nvars * dmodel,
            out_channels=nvars * dff,
            kernel_size=1,
            stride=1,
            padding=0,
            dilation=1,
            groups=nvars,
        )
        self.ffn1act = nn.GELU()
        self.ffn1pw2 = nn.Conv1d(
            in_channels=nvars * dff,
            out_channels=nvars * dmodel,
            kernel_size=1,
            stride=1,
            padding=0,
            dilation=1,
            groups=nvars,
        )
        self.ffn1drop1 = nn.Dropout(drop)
        self.ffn1drop2 = nn.Dropout(drop)

        self.ffn2pw1 = nn.Conv1d(
            in_channels=nvars * dmodel,
            out_channels=nvars * dff,
            kernel_size=1,
            stride=1,
            padding=0,
            dilation=1,
            groups=dmodel,
        )
        self.ffn2act = nn.GELU()
        self.ffn2pw2 = nn.Conv1d(
            in_channels=nvars * dff,
            out_channels=nvars * dmodel,
            kernel_size=1,
            stride=1,
            padding=0,
            dilation=1,
            groups=dmodel,
        )
        self.ffn2drop1 = nn.Dropout(drop)
        self.ffn2drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        bsz, nvars, dmodel, seq_len = x.shape

        x = x.reshape(bsz, nvars * dmodel, seq_len)
        x = self.dw(x)
        x = x.reshape(bsz, nvars, dmodel, seq_len)
        x = x.reshape(bsz * nvars, dmodel, seq_len)
        x = self.norm(x)
        x = x.reshape(bsz, nvars, dmodel, seq_len)
        x = x.reshape(bsz, nvars * dmodel, seq_len)

        x = self.ffn1drop1(self.ffn1pw1(x))
        x = self.ffn1act(x)
        x = self.ffn1drop2(self.ffn1pw2(x))
        x = x.reshape(bsz, nvars, dmodel, seq_len)

        x = x.permute(0, 2, 1, 3)
        x = x.reshape(bsz, dmodel * nvars, seq_len)
        x = self.ffn2drop1(self.ffn2pw1(x))
        x = self.ffn2act(x)
        x = self.ffn2drop2(self.ffn2pw2(x))
        x = x.reshape(bsz, dmodel, nvars, seq_len)
        x = x.permute(0, 2, 1, 3)

        return shortcut + x


class SingleScaleStage(nn.Module):
    def __init__(
        self,
        kernel_size: int,
        ffn_ratio: int,
        num_blocks: int,
        small_size: int,
        dmodel: int,
        nvars: int,
        small_kernel_merged: bool = False,
        drop: float = 0.0,
    ):
        super().__init__()
        dff = int(dmodel) * int(ffn_ratio)
        self.kernel_size = int(kernel_size)
        self.blocks = nn.ModuleList(
            [
                SingleScaleBlock(
                    kernel_size=self.kernel_size,
                    small_size=small_size,
                    dmodel=dmodel,
                    dff=dff,
                    nvars=nvars,
                    small_kernel_merged=small_kernel_merged,
                    drop=drop,
                )
                for _ in range(int(num_blocks))
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class StageMultiBranchModernTCN(nn.Module):
    branch_kernel_sizes: Tuple[int, int, int] = (9, 21, 51)

    def __init__(
        self,
        M: int,
        num_classes: int,
        D: int = 128,
        large_sizes: int = 51,
        ffn_ratio: int = 2,
        num_layers: int = 24,
        small_size: int = 5,
        small_kernel_merged: bool = False,
        backbone_dropout: float = 0.0,
        head_dropout: float = 0.5,
        stem: bool = False,
    ):
        super().__init__()
        if int(large_sizes) != max(self.branch_kernel_sizes):
            raise ValueError(
                f"stage_ms uses fixed kernels {self.branch_kernel_sizes}; "
                f"large_sizes must be {max(self.branch_kernel_sizes)}, got {large_sizes}"
            )

        self.num_layers = int(num_layers)
        self.nvars = int(M)
        self.dmodel = int(D)

        if stem:
            self.stem = nn.Sequential(
                nn.Conv1d(1, D, kernel_size=1, stride=1),
                nn.BatchNorm1d(D),
            )

        self.stage_9 = SingleScaleStage(
            kernel_size=9,
            ffn_ratio=ffn_ratio,
            num_blocks=num_layers,
            small_size=small_size,
            dmodel=D,
            nvars=M,
            small_kernel_merged=small_kernel_merged,
            drop=backbone_dropout,
        )
        self.stage_21 = SingleScaleStage(
            kernel_size=21,
            ffn_ratio=ffn_ratio,
            num_blocks=num_layers,
            small_size=small_size,
            dmodel=D,
            nvars=M,
            small_kernel_merged=small_kernel_merged,
            drop=backbone_dropout,
        )
        self.stage_51 = SingleScaleStage(
            kernel_size=51,
            ffn_ratio=ffn_ratio,
            num_blocks=num_layers,
            small_size=small_size,
            dmodel=D,
            nvars=M,
            small_kernel_merged=small_kernel_merged,
            drop=backbone_dropout,
        )
        self.branch_logits = nn.Parameter(torch.zeros(3))
        self.classificationhead = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(D * M, num_classes),
        )

    def branch_weights(self) -> torch.Tensor:
        return torch.softmax(self.branch_logits, dim=0)

    def stages(self, x_emb: torch.Tensor) -> torch.Tensor:
        h9 = self.stage_9(x_emb)
        h21 = self.stage_21(x_emb)
        h51 = self.stage_51(x_emb)
        weights = self.branch_weights().to(device=x_emb.device, dtype=x_emb.dtype)
        return weights[0] * h9 + weights[1] * h21 + weights[2] * h51

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "stem"):
            if x.ndim != 3:
                raise ValueError(f"stem=True expects x [B,L,M], got {tuple(x.shape)}")
            bsz, seq_len, nvars = x.shape
            if int(nvars) != self.nvars:
                raise ValueError(f"x channels mismatch: {nvars}!={self.nvars}")
            x = x.permute(0, 2, 1).unsqueeze(2)
            x = x.reshape(bsz * self.nvars, 1, seq_len)
            x_emb = self.stem(x)
            x_emb = x_emb.reshape(bsz, self.nvars, self.dmodel, seq_len)
        else:
            if x.ndim != 4:
                raise ValueError(f"stem=False expects x [B,L,M,D], got {tuple(x.shape)}")
            bsz, seq_len, nvars, dmodel = x.shape
            if int(nvars) != self.nvars:
                raise ValueError(f"x channels mismatch: {nvars}!={self.nvars}")
            if int(dmodel) != self.dmodel:
                raise ValueError(f"x emb dim mismatch: {dmodel}!={self.dmodel}")
            x_emb = x.permute(0, 2, 3, 1)

        x_emb = self.stages(x_emb)
        tokens = x_emb.reshape(bsz, self.nvars * self.dmodel, seq_len).permute(0, 2, 1)
        return self.classificationhead(tokens)

    def structural_reparam(self) -> None:
        for module in self.modules():
            if hasattr(module, "merge_kernel"):
                module.merge_kernel()
