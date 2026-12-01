# ============================================================================
# 注释副本：twostage/eval.py
# 模块定位：TwoStage 独立重评入口
# 状态标记：分析/评估
# 核心职责：从 checkpoint 重评 fused/anchor/attn，按活动模式输出指标、混淆矩阵和 JSON
# 技术路径：载入 checkpoint -> 恢复活动模式 -> fused/anchor/attn 多 split 指标 -> 报告与图
# 输入/输出：用于验证训练报告，不能用不同模式的结果冒充训练时配置。
# 来源说明：本项目新增实现；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.cuda.amp import autocast

from config import NUM_CLASSES, USE_ATTENTION_DEFAULT, resolve_paths
from dataset import make_loader
from model import TwoStageFusionModel
from utils import dump_json, save_confusion_figure, seed_everything


# ------------------------------------------------------------------
# 【FunctionDef：criterion】函数 criterion：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：outputs, targets。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def criterion(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return nn.CrossEntropyLoss()(outputs.view(-1, NUM_CLASSES), targets.view(-1))


# ------------------------------------------------------------------
# 【FunctionDef：eval_epoch】在无参数更新条件下计算评估指标。
# 参数：model, loader, device, amp_enabled。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
@torch.no_grad()
def eval_epoch(model, loader, device, amp_enabled: bool):
    model.eval()
    total_loss_fused = 0.0
    total_loss_anchor = 0.0
    total_loss_attn = 0.0
    preds_fused = []
    preds_anchor = []
    preds_attn = []
    tgts = []

    for x_main, prior_vec, prior_meta, y in loader:
        x_main = x_main.to(device)
        prior_vec = prior_vec.to(device)
        prior_meta = prior_meta.to(device)
        y = y.to(device)

        with autocast(enabled=amp_enabled):
            aux = model(
                x_main=x_main,
                prior_vec=prior_vec,
                prior_meta=prior_meta,
                return_aux=True,
            )
            out_fused = aux["logits"]
            out_anchor = aux["logits_anchor"]
            out_attn = aux["logits_main_attn"]
            loss_fused = criterion(out_fused, y)
            loss_anchor = criterion(out_anchor, y)
            loss_attn = criterion(out_attn, y)

        total_loss_fused += float(loss_fused.item())
        total_loss_anchor += float(loss_anchor.item())
        total_loss_attn += float(loss_attn.item())
        preds_fused.append(torch.argmax(out_fused.view(-1, NUM_CLASSES), dim=-1).cpu().numpy())
        preds_anchor.append(torch.argmax(out_anchor.view(-1, NUM_CLASSES), dim=-1).cpu().numpy())
        preds_attn.append(torch.argmax(out_attn.view(-1, NUM_CLASSES), dim=-1).cpu().numpy())
        tgts.append(y.view(-1).cpu().numpy())

    p_fused = np.concatenate(preds_fused) if preds_fused else np.array([], dtype=np.int64)
    p_anchor = np.concatenate(preds_anchor) if preds_anchor else np.array([], dtype=np.int64)
    p_attn = np.concatenate(preds_attn) if preds_attn else np.array([], dtype=np.int64)
    t = np.concatenate(tgts) if tgts else np.array([], dtype=np.int64)
    acc_fused = float((p_fused == t).mean()) if p_fused.size > 0 else 0.0
    acc_anchor = float((p_anchor == t).mean()) if p_anchor.size > 0 else 0.0
    acc_attn = float((p_attn == t).mean()) if p_attn.size > 0 else 0.0
    return {
        "fused": {
            "loss": float(total_loss_fused / max(1, len(loader))),
            "acc": float(acc_fused),
            "preds": p_fused,
            "tgts": t,
        },
        "anchor": {
            "loss": float(total_loss_anchor / max(1, len(loader))),
            "acc": float(acc_anchor),
            "preds": p_anchor,
            "tgts": t,
        },
        "attn": {
            "loss": float(total_loss_attn / max(1, len(loader))),
            "acc": float(acc_attn),
            "preds": p_attn,
            "tgts": t,
        },
    }


# ------------------------------------------------------------------
# 【FunctionDef：main】组织本脚本的端到端执行流程。
# 参数：无显式业务参数。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def main() -> None:
    # 【关键步骤】配置入口：解析命令行参数，参数值将进入实验身份与产物记录。
    parser = argparse.ArgumentParser(description="twostage standalone eval")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=44)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--num_layers", type=int, default=24)
    parser.add_argument("--ratio", type=int, default=2)
    parser.add_argument("--ls", type=int, default=51)
    parser.add_argument("--ss", type=int, default=5)
    parser.add_argument("--dp", type=float, default=0.5)
    parser.add_argument("--backbone_variant", type=str, default="block_ms", choices=["block_ms", "stage_ms"])
    parser.add_argument("--learnable_emb", action="store_true", default=False)
    parser.add_argument("--fmask", type=str, default="r", choices=["r", "m", "c"])
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--amp", type=str, default="off", choices=["auto", "off"])
    parser.add_argument("--use_attention", type=int, default=USE_ATTENTION_DEFAULT, choices=[0, 1])
    parser.add_argument("--gate_bias_init", type=float, default=-1.2)
    parser.add_argument("--gate_attn_bias_init", type=float, default=-0.2)
    parser.add_argument("--quality_floor", type=float, default=0.15)
    parser.add_argument("--quality_conf_weight", type=float, default=0.6)
    parser.add_argument("--quality_margin_weight", type=float, default=0.4)
    parser.add_argument("--prior_suppress_floor", type=float, default=0.05)
    parser.add_argument("--attn_suppress_floor", type=float, default=0.30)
    parser.add_argument("--g_attn_floor", type=float, default=0.01)
    parser.add_argument("--g_prior_cap", type=float, default=0.22)
    parser.add_argument("--g_attn_cap", type=float, default=0.25)
    parser.add_argument("--enable_rcvg", type=int, default=0, choices=[0, 1])
    parser.add_argument("--rcvg_cutoff", type=float, default=0.65)
    parser.add_argument("--rcvg_temp", type=float, default=0.10)
    parser.add_argument("--rcvg_max_suppress", type=float, default=0.12)
    parser.add_argument("--rcvg_min_keep", type=float, default=0.88)
    parser.add_argument("--inference_mode", type=str, default="auto", choices=["auto", "fused", "anchor"])
    # 【关键步骤】配置入口：解析命令行参数，参数值将进入实验身份与产物记录。
    args = parser.parse_args()

    paths = resolve_paths()
    seed_everything(args.seed)

    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.amp == "auto" and device.type == "cuda")

    # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
    model = TwoStageFusionModel(
        input_channels=5,
        d_model=128,
        ffn_ratio=args.ratio,
        num_layers=args.num_layers,
        large_sizes=args.ls,
        small_size=args.ss,
        head_dropout=args.dp,
        stem=args.learnable_emb,
        use_attention=bool(args.use_attention),
        gate_bias_init=float(args.gate_bias_init),
        gate_attn_bias_init=float(args.gate_attn_bias_init),
        quality_floor=float(args.quality_floor),
        quality_conf_weight=float(args.quality_conf_weight),
        quality_margin_weight=float(args.quality_margin_weight),
        prior_suppress_floor=float(args.prior_suppress_floor),
        attn_suppress_floor=float(args.attn_suppress_floor),
        g_attn_floor=float(args.g_attn_floor),
        g_prior_cap=float(args.g_prior_cap),
        g_attn_cap=float(args.g_attn_cap),
        enable_rcvg=bool(args.enable_rcvg),
        rcvg_cutoff=float(args.rcvg_cutoff),
        rcvg_temp=float(args.rcvg_temp),
        rcvg_max_suppress=float(args.rcvg_max_suppress),
        rcvg_min_keep=float(args.rcvg_min_keep),
        backbone_variant=str(args.backbone_variant),
    ).to(device)

    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    ckpt = torch.load(args.ckpt, map_location=device)
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    model.load_state_dict(ckpt["model_state_dict"])
    if args.inference_mode == "auto":
        infer_mode = str(ckpt.get("best_infer_mode", "fused"))
    else:
        infer_mode = str(args.inference_mode)
    if infer_mode not in {"fused", "anchor"}:
        infer_mode = "fused"
    print(f"inference_mode: {infer_mode}")

    loaders = {
        "valid": make_loader("valid", args.batch_size, True, args.num_workers, True, args.learnable_emb, None, args.fmask),
        "testing_loader": make_loader("testing_loader", args.batch_size, True, args.num_workers, True, args.learnable_emb, None, args.fmask),
        "targetmini": make_loader("targetmini", args.batch_size, True, args.num_workers, True, args.learnable_emb, None, args.fmask),
    }

    results = {}
    stem = Path(args.ckpt).stem
    variant_marker = f"backbone-{args.backbone_variant}"
    if variant_marker not in stem:
        stem = f"{stem}_{variant_marker}"
    for split, loader in loaders.items():
        eval_pack = eval_epoch(model, loader, device, amp_enabled)
        fused_pack = eval_pack["fused"]
        anchor_pack = eval_pack["anchor"]
        attn_pack = eval_pack["attn"]
        active_pack = eval_pack[infer_mode]
        # 【关键步骤】损失计算：注意标签形状、忽略位置和多分支权重。
        loss = float(active_pack["loss"])
        if not np.isfinite(loss):
            # 【关键步骤】损失计算：注意标签形状、忽略位置和多分支权重。
            raise FloatingPointError(f"Non-finite eval loss on split={split}: {loss}")
        fig = paths.saved_figs_dir / f"{stem}_{split}_{infer_mode}_eval.png"
        metrics = save_confusion_figure(active_pack["preds"], active_pack["tgts"], fig, f"{stem}_{split}_{infer_mode}")
        print(
            f"Average loss({infer_mode}): {loss} | "
            # 【关键步骤】损失计算：注意标签形状、忽略位置和多分支权重。
            f"fused={float(fused_pack['loss']):.6f}, anchor={float(anchor_pack['loss']):.6f}, "
            f"attn={float(attn_pack['loss']):.6f}"
        )
        results[split] = {
            "active_mode": infer_mode,
            "loss": float(loss),
            "loss_fused": float(fused_pack["loss"]),
            "loss_anchor": float(anchor_pack["loss"]),
            "loss_attn": float(attn_pack["loss"]),
            "acc_fused": float(fused_pack["acc"]),
            "acc_anchor": float(anchor_pack["acc"]),
            "acc_attn": float(attn_pack["acc"]),
            **metrics,
        }

    report = {
        "checkpoint": str(Path(args.ckpt).resolve()),
        "protocol": "baseline-source-aligned",
        "backbone_variant": str(args.backbone_variant),
        "use_attention": bool(args.use_attention),
        "inference_mode": infer_mode,
        "gate_config": {
            "gate_bias_init": float(args.gate_bias_init),
            "gate_attn_bias_init": float(args.gate_attn_bias_init),
            "quality_floor": float(args.quality_floor),
            "quality_conf_weight": float(args.quality_conf_weight),
            "quality_margin_weight": float(args.quality_margin_weight),
            "prior_suppress_floor": float(args.prior_suppress_floor),
            "attn_suppress_floor": float(args.attn_suppress_floor),
            "g_attn_floor": float(args.g_attn_floor),
            "g_prior_cap": float(args.g_prior_cap),
            "g_attn_cap": float(args.g_attn_cap),
            "enable_rcvg": bool(args.enable_rcvg),
            "rcvg_cutoff": float(args.rcvg_cutoff),
            "rcvg_temp": float(args.rcvg_temp),
            "rcvg_max_suppress": float(args.rcvg_max_suppress),
            "rcvg_min_keep": float(args.rcvg_min_keep),
        },
        "stage2_attention": "prior-guided cross-attention on main token features"
        if bool(args.use_attention)
        else "off",
        "eval": results,
    }
    out = paths.saved_models_dir / f"{stem}_eval_report.json"
    dump_json(report, out)
    print(f"eval report: {out}")


if __name__ == "__main__":
    main()
