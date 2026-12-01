# ============================================================================
# 注释副本：chapter3/model.py
# 模块定位：Chapter 3 模型工厂
# 状态标记：活跃依赖
# 核心职责：显式 baseline/block_ms 两变体、卷积/BN 融合、逐块多尺度、模型配置自描述
# 技术路径：统一模型配置 -> baseline 或 block-MS -> 一致的输入输出接口
# 输入/输出：配对实验只允许受控变量不同，其余结构和训练口径由配置锁定。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
from einops import rearrange
from torch import nn
import torch.nn.functional as F


BASELINE_VARIANT = "baseline"
BLOCK_MS_VARIANT = "block_ms"
SUPPORTED_VARIANTS = (BASELINE_VARIANT, BLOCK_MS_VARIANT)
DEFAULT_MULTISCALE_KERNELS = (9, 21, 51)


# ------------------------------------------------------------------
# 【FunctionDef：_conv_bn】函数 _conv_bn：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：in_channels, out_channels, kernel_size, stride, padding, groups, dilation, bias。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _conv_bn(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
    padding: Optional[int],
    groups: int,
    dilation: int = 1,
    bias: bool = False,
) -> nn.Sequential:
    if padding is None:
        padding = kernel_size // 2
    result = nn.Sequential()
    result.add_module(
        "conv",
        nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        ),
    )
    result.add_module("bn", nn.BatchNorm1d(out_channels))
    return result


# ------------------------------------------------------------------
# 【FunctionDef：_fuse_bn】函数 _fuse_bn：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：conv, bn。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _fuse_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> Tuple[torch.Tensor, torch.Tensor]:
    kernel = conv.weight
    running_mean = bn.running_mean
    running_var = bn.running_var
    gamma = bn.weight
    beta = bn.bias
    std = (running_var + bn.eps).sqrt()
    scale = (gamma / std).reshape(-1, 1, 1)
    return kernel * scale, beta - running_mean * gamma / std


# ------------------------------------------------------------------
# 【ClassDef：ReparamLargeKernelConv】Original single-scale ModernTCN depthwise convolution.。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class ReparamLargeKernelConv(nn.Module):
    """Original single-scale ModernTCN depthwise convolution."""

    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：in_channels, out_channels, kernel_size, stride, groups, small_kernel, small_kernel_merged。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        groups: int,
        small_kernel: Optional[int],
        small_kernel_merged: bool = False,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.small_kernel = None if small_kernel is None else int(small_kernel)
        padding = self.kernel_size // 2

        if small_kernel_merged:
            self.lkb_reparam = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=self.kernel_size,
                stride=stride,
                padding=padding,
                dilation=1,
                groups=groups,
                bias=True,
            )
            return

        self.lkb_origin = _conv_bn(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=self.kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            dilation=1,
            bias=False,
        )
        if self.small_kernel is not None:
            if self.small_kernel > self.kernel_size:
                raise ValueError("small_kernel cannot be larger than kernel_size")
            self.small_conv = _conv_bn(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=self.small_kernel,
                stride=stride,
                padding=self.small_kernel // 2,
                groups=groups,
                dilation=1,
                bias=False,
            )

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：inputs。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "lkb_reparam"):
            return self.lkb_reparam(inputs)

        out = self.lkb_origin(inputs)
        if hasattr(self, "small_conv"):
            out = out + self.small_conv(inputs)
        return out

    # ------------------------------------------------------------------
    # 【FunctionDef：_pad_kernel】函数 _pad_kernel：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：kernel, target_size。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    @staticmethod
    def _pad_kernel(kernel: torch.Tensor, target_size: int) -> torch.Tensor:
        pad_total = int(target_size) - int(kernel.shape[-1])
        if pad_total < 0:
            raise ValueError("target_size cannot be smaller than the source kernel")
        return F.pad(kernel, (pad_total // 2, pad_total - pad_total // 2))

    # ------------------------------------------------------------------
    # 【FunctionDef：get_equivalent_kernel_bias】读取或构造调用方需要的数据对象。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def get_equivalent_kernel_bias(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "lkb_reparam"):
            return self.lkb_reparam.weight, self.lkb_reparam.bias

        eq_kernel, eq_bias = _fuse_bn(self.lkb_origin[0], self.lkb_origin[1])
        if hasattr(self, "small_conv"):
            small_kernel, small_bias = _fuse_bn(self.small_conv[0], self.small_conv[1])
            eq_kernel = eq_kernel + self._pad_kernel(small_kernel, self.kernel_size)
            eq_bias = eq_bias + small_bias
        return eq_kernel, eq_bias

    # ------------------------------------------------------------------
    # 【FunctionDef：merge_kernel】函数 merge_kernel：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def merge_kernel(self) -> None:
        if hasattr(self, "lkb_reparam"):
            return

        eq_kernel, eq_bias = self.get_equivalent_kernel_bias()
        origin = self.lkb_origin[0]
        self.lkb_reparam = nn.Conv1d(
            in_channels=origin.in_channels,
            out_channels=origin.out_channels,
            kernel_size=origin.kernel_size,
            stride=origin.stride,
            padding=origin.padding,
            dilation=origin.dilation,
            groups=origin.groups,
            bias=True,
        ).to(device=eq_kernel.device, dtype=eq_kernel.dtype)
        self.lkb_reparam.weight.data.copy_(eq_kernel)
        self.lkb_reparam.bias.data.copy_(eq_bias)
        del self.lkb_origin
        if hasattr(self, "small_conv"):
            del self.small_conv


# ------------------------------------------------------------------
# 【ClassDef：MultiScaleReparamLargeKernelConv】Per-block multi-scale depthwise convolution used by the Chapter 3 method.。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class MultiScaleReparamLargeKernelConv(nn.Module):
    """Per-block multi-scale depthwise convolution used by the Chapter 3 method."""

    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：in_channels, out_channels, kernel_sizes, stride, groups, small_kernel, small_kernel_merged, fusion。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: Sequence[int],
        stride: int,
        groups: int,
        small_kernel: Optional[int],
        small_kernel_merged: bool = False,
        fusion: str = "softmax",
    ) -> None:
        super().__init__()
        self.kernel_sizes = tuple(sorted(int(k) for k in kernel_sizes))
        if len(self.kernel_sizes) < 2:
            raise ValueError("kernel_sizes must contain at least two kernels")
        if len(set(self.kernel_sizes)) != len(self.kernel_sizes):
            raise ValueError("kernel_sizes must be unique")
        if any(k <= 0 or k % 2 == 0 for k in self.kernel_sizes):
            raise ValueError("kernel_sizes must contain positive odd integers")
        if fusion != "softmax":
            raise ValueError(f"unsupported fusion mode: {fusion!r}")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.max_kernel_size = max(self.kernel_sizes)
        self.stride = int(stride)
        self.groups = int(groups)
        self.fusion = fusion

        branches = []
        for kernel_size in self.kernel_sizes:
            branch_small_kernel = None
            if (
                small_kernel is not None
                and kernel_size == self.max_kernel_size
                and int(small_kernel) < kernel_size
            ):
                branch_small_kernel = int(small_kernel)
            branches.append(
                ReparamLargeKernelConv(
                    in_channels=self.in_channels,
                    out_channels=self.out_channels,
                    kernel_size=kernel_size,
                    stride=self.stride,
                    groups=self.groups,
                    small_kernel=branch_small_kernel,
                    small_kernel_merged=small_kernel_merged,
                )
            )
        self.branches = nn.ModuleList(branches)

        init_logits = torch.full((len(self.kernel_sizes),), -0.5, dtype=torch.float32)
        init_logits[-1] = 1.0
        self.branch_logits = nn.Parameter(init_logits)

    # ------------------------------------------------------------------
    # 【FunctionDef：branch_weights】函数 branch_weights：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：device, dtype。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def branch_weights(self, device=None, dtype=None) -> torch.Tensor:
        weights = torch.softmax(self.branch_logits, dim=0)
        if device is not None or dtype is not None:
            weights = weights.to(
                device=device if device is not None else weights.device,
                dtype=dtype if dtype is not None else weights.dtype,
            )
        return weights

    # ------------------------------------------------------------------
    # 【FunctionDef：_pad_to_max_kernel】函数 _pad_to_max_kernel：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：kernel。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def _pad_to_max_kernel(self, kernel: torch.Tensor) -> torch.Tensor:
        return ReparamLargeKernelConv._pad_kernel(kernel, self.max_kernel_size)

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：inputs。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "dw_reparam"):
            return self.dw_reparam(inputs)

        weights = self.branch_weights(device=inputs.device, dtype=inputs.dtype)
        output = None
        for branch_weight, branch in zip(weights, self.branches):
            branch_output = branch(inputs) * branch_weight
            output = branch_output if output is None else output + branch_output
        if output is None:
            raise RuntimeError("multi-scale convolution has no branches")
        return output

    # ------------------------------------------------------------------
    # 【FunctionDef：get_equivalent_kernel_bias】读取或构造调用方需要的数据对象。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def get_equivalent_kernel_bias(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "dw_reparam"):
            return self.dw_reparam.weight, self.dw_reparam.bias

        weights = self.branch_weights()
        equivalent_kernel = None
        equivalent_bias = None
        for branch_weight, branch in zip(weights, self.branches):
            branch_kernel, branch_bias = branch.get_equivalent_kernel_bias()
            branch_kernel = self._pad_to_max_kernel(branch_kernel)
            branch_weight = branch_weight.to(device=branch_kernel.device, dtype=branch_kernel.dtype)
            weighted_kernel = branch_kernel * branch_weight
            weighted_bias = branch_bias * branch_weight.to(
                device=branch_bias.device, dtype=branch_bias.dtype
            )
            equivalent_kernel = (
                weighted_kernel if equivalent_kernel is None else equivalent_kernel + weighted_kernel
            )
            equivalent_bias = weighted_bias if equivalent_bias is None else equivalent_bias + weighted_bias

        if equivalent_kernel is None or equivalent_bias is None:
            raise RuntimeError("failed to build an equivalent multi-scale kernel")
        return equivalent_kernel, equivalent_bias

    # ------------------------------------------------------------------
    # 【FunctionDef：merge_kernel】函数 merge_kernel：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def merge_kernel(self) -> None:
        if hasattr(self, "dw_reparam"):
            return

        equivalent_kernel, equivalent_bias = self.get_equivalent_kernel_bias()
        self.dw_reparam = nn.Conv1d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.max_kernel_size,
            stride=self.stride,
            padding=self.max_kernel_size // 2,
            dilation=1,
            groups=self.groups,
            bias=True,
        ).to(device=equivalent_kernel.device, dtype=equivalent_kernel.dtype)
        self.dw_reparam.weight.data.copy_(equivalent_kernel)
        self.dw_reparam.bias.data.copy_(equivalent_bias)
        del self.branches
        del self.branch_logits


# ------------------------------------------------------------------
# 【FunctionDef：_resolve_variant_config】函数 _resolve_variant_config：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：variant, large_size, multiscale_kernels, fusion。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def _resolve_variant_config(
    variant: str,
    large_size: int,
    multiscale_kernels: Optional[Sequence[int]],
    fusion: Optional[str],
) -> Tuple[str, Optional[Tuple[int, ...]], Optional[str]]:
    variant = str(variant)
    if variant not in SUPPORTED_VARIANTS:
        raise ValueError(f"unsupported variant={variant!r}; expected one of {SUPPORTED_VARIANTS}")

    if variant == BASELINE_VARIANT:
        if multiscale_kernels is not None or fusion is not None:
            raise ValueError("baseline variant does not accept multi-scale-specific configuration")
        return variant, None, None

    kernels = DEFAULT_MULTISCALE_KERNELS if multiscale_kernels is None else tuple(multiscale_kernels)
    kernels = tuple(sorted(int(k) for k in kernels))
    if len(set(kernels)) != len(kernels):
        raise ValueError("multiscale_kernels must be unique")
    if any(k <= 0 or k % 2 == 0 for k in kernels):
        raise ValueError("multiscale_kernels must contain positive odd integers")
    if max(kernels) != int(large_size):
        raise ValueError(
            f"max(multiscale_kernels) must equal large_size={large_size}, got {kernels}"
        )
    resolved_fusion = "softmax" if fusion is None else str(fusion)
    if resolved_fusion != "softmax":
        raise ValueError(f"unsupported fusion mode: {resolved_fusion!r}")
    return variant, kernels, resolved_fusion


# ------------------------------------------------------------------
# 【ClassDef：Block】类 Block：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class Block(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：large_size, small_size, dmodel, dff, nvars, variant, multiscale_kernels, fusion, small_kernel_merged, drop。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(
        self,
        large_size: int,
        small_size: int,
        dmodel: int,
        dff: int,
        nvars: int,
        variant: str,
        multiscale_kernels: Optional[Tuple[int, ...]],
        fusion: Optional[str],
        small_kernel_merged: bool = False,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        if variant == BLOCK_MS_VARIANT:
            if multiscale_kernels is None or fusion is None:
                raise ValueError("block_ms requires resolved kernels and fusion")
            self.dw = MultiScaleReparamLargeKernelConv(
                in_channels=nvars * dmodel,
                out_channels=nvars * dmodel,
                kernel_sizes=multiscale_kernels,
                stride=1,
                groups=nvars * dmodel,
                small_kernel=small_size,
                small_kernel_merged=small_kernel_merged,
                fusion=fusion,
            )
        else:
            self.dw = ReparamLargeKernelConv(
                in_channels=nvars * dmodel,
                out_channels=nvars * dmodel,
                kernel_size=large_size,
                stride=1,
                groups=nvars * dmodel,
                small_kernel=small_size,
                small_kernel_merged=small_kernel_merged,
            )

        self.norm = nn.BatchNorm1d(dmodel)
        self.ffn1pw1 = nn.Conv1d(nvars * dmodel, nvars * dff, 1, groups=nvars)
        self.ffn1act = nn.GELU()
        self.ffn1pw2 = nn.Conv1d(nvars * dff, nvars * dmodel, 1, groups=nvars)
        self.ffn1drop1 = nn.Dropout(drop)
        self.ffn1drop2 = nn.Dropout(drop)

        self.ffn2pw1 = nn.Conv1d(nvars * dmodel, nvars * dff, 1, groups=dmodel)
        self.ffn2act = nn.GELU()
        self.ffn2pw2 = nn.Conv1d(nvars * dff, nvars * dmodel, 1, groups=dmodel)
        self.ffn2drop1 = nn.Dropout(drop)
        self.ffn2drop2 = nn.Dropout(drop)
        self.ffn_ratio = dff // dmodel

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        batch_size, nvars, dmodel, length = x.shape
        x = x.reshape(batch_size, nvars * dmodel, length)
        x = self.dw(x)
        x = x.reshape(batch_size * nvars, dmodel, length)
        x = self.norm(x)
        x = x.reshape(batch_size, nvars * dmodel, length)

        x = self.ffn1drop1(self.ffn1pw1(x))
        x = self.ffn1act(x)
        x = self.ffn1drop2(self.ffn1pw2(x))
        x = x.reshape(batch_size, nvars, dmodel, length)

        x = x.permute(0, 2, 1, 3).reshape(batch_size, dmodel * nvars, length)
        x = self.ffn2drop1(self.ffn2pw1(x))
        x = self.ffn2act(x)
        x = self.ffn2drop2(self.ffn2pw2(x))
        x = x.reshape(batch_size, dmodel, nvars, length).permute(0, 2, 1, 3)
        return residual + x


# ------------------------------------------------------------------
# 【ClassDef：Stage】类 Stage：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class Stage(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：ffn_ratio, num_blocks, large_size, small_size, dmodel, nvars, variant, multiscale_kernels, fusion, small_kernel_merged, drop。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(
        self,
        ffn_ratio: int,
        num_blocks: int,
        large_size: int,
        small_size: int,
        dmodel: int,
        nvars: int,
        variant: str,
        multiscale_kernels: Optional[Tuple[int, ...]],
        fusion: Optional[str],
        small_kernel_merged: bool = False,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        dff = dmodel * ffn_ratio
        self.blocks = nn.ModuleList(
            [
                Block(
                    large_size=large_size,
                    small_size=small_size,
                    dmodel=dmodel,
                    dff=dff,
                    nvars=nvars,
                    variant=variant,
                    multiscale_kernels=multiscale_kernels,
                    fusion=fusion,
                    small_kernel_merged=small_kernel_merged,
                    drop=drop,
                )
                for _ in range(num_blocks)
            ]
        )

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


# ------------------------------------------------------------------
# 【ClassDef：Chapter3ModernTCN】Isolated single-scale/multi-scale ModernTCN comparison model.。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class Chapter3ModernTCN(nn.Module):
    """Isolated single-scale/multi-scale ModernTCN comparison model."""

    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：M, num_classes, D, num_layers, large_size, small_size, ffn_ratio, head_dropout, backbone_dropout, stem, variant, multiscale_kernels, fusion, small_kernel_merged。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(
        self,
        M: int = 5,
        num_classes: int = 12,
        D: int = 128,
        num_layers: int = 24,
        large_size: int = 51,
        small_size: int = 5,
        ffn_ratio: int = 2,
        head_dropout: float = 0.5,
        backbone_dropout: float = 0.0,
        stem: bool = False,
        variant: str = BASELINE_VARIANT,
        multiscale_kernels: Optional[Sequence[int]] = None,
        fusion: Optional[str] = None,
        small_kernel_merged: bool = False,
    ) -> None:
        super().__init__()
        variant, kernels, resolved_fusion = _resolve_variant_config(
            variant=variant,
            large_size=large_size,
            multiscale_kernels=multiscale_kernels,
            fusion=fusion,
        )
        self.variant = variant
        self.multiscale_kernels = kernels
        self.fusion = resolved_fusion
        self.num_layers = int(num_layers)
        self.input_channels = int(M)
        self.num_classes = int(num_classes)
        self.d_model = int(D)
        self.large_size = int(large_size)
        self.small_size = int(small_size)
        self.ffn_ratio = int(ffn_ratio)
        self.head_dropout = float(head_dropout)
        self.backbone_dropout = float(backbone_dropout)
        self.use_stem = bool(stem)

        if self.use_stem:
            self.stem = nn.Sequential(
                nn.Conv1d(1, self.d_model, kernel_size=1, stride=1),
                nn.BatchNorm1d(self.d_model),
            )

        self.stages = Stage(
            ffn_ratio=self.ffn_ratio,
            num_blocks=self.num_layers,
            large_size=self.large_size,
            small_size=self.small_size,
            dmodel=self.d_model,
            nvars=self.input_channels,
            variant=self.variant,
            multiscale_kernels=self.multiscale_kernels,
            fusion=self.fusion,
            small_kernel_merged=small_kernel_merged,
            drop=self.backbone_dropout,
        )
        self.classificationhead = nn.Sequential(
            nn.Dropout(self.head_dropout),
            nn.Linear(self.d_model * self.input_channels, self.num_classes),
        )

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_stem:
            batch_size = x.shape[0]
            x = rearrange(x, "b l m -> (b m) 1 l")
            x_emb = self.stem(x)
            x_emb = rearrange(x_emb, "(b m) d n -> b m d n", b=batch_size)
        else:
            x_emb = rearrange(x, "b l m d -> b m d l")

        x_emb = self.stages(x_emb)
        tokens = rearrange(x_emb, "b m d n -> b n (m d)")
        return self.classificationhead(tokens)

    # ------------------------------------------------------------------
    # 【FunctionDef：structural_reparam】函数 structural_reparam：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def structural_reparam(self) -> None:
        for module in self.modules():
            if module is not self and hasattr(module, "merge_kernel"):
                module.merge_kernel()

    # ------------------------------------------------------------------
    # 【FunctionDef：model_config】函数 model_config：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def model_config(self) -> Dict[str, object]:
        return {
            "variant": self.variant,
            "multiscale_kernels": (
                None if self.multiscale_kernels is None else list(self.multiscale_kernels)
            ),
            "fusion": self.fusion,
            "M": self.input_channels,
            "num_classes": self.num_classes,
            "D": self.d_model,
            "num_layers": self.num_layers,
            "large_size": self.large_size,
            "small_size": self.small_size,
            "ffn_ratio": self.ffn_ratio,
            "head_dropout": self.head_dropout,
            "backbone_dropout": self.backbone_dropout,
            "stem": self.use_stem,
        }

    # ------------------------------------------------------------------
    # 【FunctionDef：multiscale_branch_weights】函数 multiscale_branch_weights：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def multiscale_branch_weights(self) -> Tuple[torch.Tensor, ...]:
        weights = []
        for block in self.stages.blocks:
            if isinstance(block.dw, MultiScaleReparamLargeKernelConv):
                weights.append(block.dw.branch_weights())
        return tuple(weights)


__all__ = [
    "BASELINE_VARIANT",
    "BLOCK_MS_VARIANT",
    "DEFAULT_MULTISCALE_KERNELS",
    "Chapter3ModernTCN",
    "MultiScaleReparamLargeKernelConv",
    "ReparamLargeKernelConv",
]
