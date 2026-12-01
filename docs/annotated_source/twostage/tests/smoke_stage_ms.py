# ============================================================================
# 注释副本：twostage/tests/smoke_stage_ms.py
# 模块定位：验证 Stage-MS 形状、有限 loss、反向、参数量和分支权重
# 状态标记：测试
# 核心职责：验证 Stage-MS 形状、有限 loss、反向、参数量和分支权重
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

from pathlib import Path
import sys

import torch
from torch import nn


TWOSTAGE_ROOT = Path(__file__).resolve().parents[1]
TWOSTAGE_ROOT_STR = str(TWOSTAGE_ROOT)
if TWOSTAGE_ROOT_STR not in sys.path:
    sys.path.insert(0, TWOSTAGE_ROOT_STR)

from ModernTCN_stage_ms import StageMultiBranchModernTCN  # noqa: E402


# ------------------------------------------------------------------
# 【FunctionDef：main】组织本脚本的端到端执行流程。
# 参数：无显式业务参数。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def main() -> None:
    torch.manual_seed(3407)
    # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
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
    # 【关键步骤】损失计算：注意标签形状、忽略位置和多分支权重。
    loss = nn.CrossEntropyLoss()(y.reshape(-1, 12), target.reshape(-1))
    assert torch.isfinite(loss).all(), "loss is non-finite"
    # 【关键步骤】反向传播：此前应已完成非有限值检查和必要的梯度缩放。
    loss.backward()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    weights = model.branch_weights().detach().cpu().tolist()
    print(f"output_shape={tuple(y.shape)}")
    print(f"finite_output={bool(torch.isfinite(y).all().item())}")
    # 【关键步骤】损失计算：注意标签形状、忽略位置和多分支权重。
    print(f"loss={float(loss.detach().item()):.6f}")
    print("backward=ok")
    print(f"trainable_params={trainable_params}")
    print(f"branch_weights={weights}")


if __name__ == "__main__":
    main()
