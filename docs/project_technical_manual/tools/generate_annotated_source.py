from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs" / "annotated_source"
INDEX = ROOT / "docs" / "project_technical_manual" / "07_逐脚本职责索引.md"
CODE_SUFFIXES = {".py", ".sh", ".ipynb"}
SOURCE_AREAS = ("baseline", "twostage", "chapter3")


MODULE_CONTEXT = {
    "baseline/tcn_pos_all.py": (
        "历史基线的训练与评估总入口",
        "原始 TXT 脉冲数据 -> 动态窗口/WVEmb -> ModernTCN -> 逐脉冲分类与多场景评估",
        "读取数据集目录、命令行和环境开关；写入权重、曲线、混淆矩阵与评估统计。",
    ),
    "baseline/mix_data_pos_all.py": (
        "基线数据生成主模块",
        "TXT 字段读取 -> 类内物理扰动 -> 多类混合与 TOA 排序 -> 1024 长度切窗",
        "输入雷达脉冲表；返回或保存窗口特征、标签以及目标域窗口。",
    ),
    "baseline/ModernTCN.py": (
        "基线 ModernTCN 主干",
        "序列分块/嵌入 -> 多阶段时域卷积 -> 分类头 -> 每个脉冲的类别 logits",
        "核心输入通常为 [B, M, D, N]；输出按调用路径整理为逐位置分类分数。",
    ),
    "baseline/my_datastes.py": (
        "WVEmb 数据适配与随机掩码",
        "窗口特征 -> 离散索引/连续值嵌入表示 -> 模型输入与标签",
        "Dataset 在取样阶段产生训练输入；随机增强只应在训练模式启用。",
    ),
    "baseline/my_tools.py": (
        "训练、评估和可视化工具",
        "随机性控制、部分权重加载、指标计算、曲线/混淆矩阵/t-SNE 输出",
        "多数函数有文件写入副作用，调用方应显式提供保存目录。",
    ),
    "twostage/build_priors.py": (
        "TwoStage 的 Stage 1 先验构建入口",
        "窗口缓存 -> 35 维统计 -> UMAP/HDBSCAN -> 清洗/调参/校准/KNN 回填 -> 12 类先验",
        "读取 baseline 侧数据生成逻辑；写入窗口缓存、先验数组、模型和质量审计 JSON。",
    ),
    "twostage/dataset.py": (
        "Stage 2 数据集与先验装配",
        "NPY/NPZ 缓存 -> WVEmb 主输入 + 12 类 prior + 6 维 prior_meta + 标签",
        "统一 train/valid/testing 的样本契约，并支持训练池切换。",
    ),
    "twostage/model.py": (
        "TwoStage 后期融合模型",
        "ModernTCN anchor -> 先验清洗/可靠性估计 -> RCVG/注意力/冲突抑制 -> fused logits",
        "前向返回 fused、anchor、attention 等多路结果；训练与评估必须使用一致的活动模式。",
    ),
    "twostage/ModernTCN_stage_ms.py": (
        "Stage-MS 多分支时域主干",
        "9/21/51 三套完整 Stage 并行提取 -> 分支权重融合 -> 分类特征",
        "与 block_ms 是互斥主干方案，检查点结构不可无条件混用。",
    ),
    "twostage/train.py": (
        "Stage 2 训练总入口",
        "配置解析 -> 数据装载 -> 三输出损失训练 -> 验证选模 -> checkpoint/最终报告",
        "写入 joint/mini 检查点和 final_report；包含 AMP、非有限值保护与目标软门。",
    ),
    "twostage/eval.py": (
        "TwoStage 独立重评入口",
        "载入 checkpoint -> 恢复活动模式 -> fused/anchor/attn 多 split 指标 -> 报告与图",
        "用于验证训练报告，不能用不同模式的结果冒充训练时配置。",
    ),
    "twostage/postrun_auto_analysis.py": (
        "训练后自动分析入口",
        "定位报告/检查点 -> 重评 -> 类级与混淆差分分析 -> 回归门 -> 摘要打包",
        "只消费已有结果，不负责训练；输出分析图、JSON 和归档。",
    ),
    "twostage/run.sh": (
        "TwoStage Shell 总编排入口",
        "环境变量 -> 可选 Stage 1 -> Stage 2 训练 -> 最佳检查点定位 -> 独立评估",
        "依赖 Linux/Bash 环境；环境变量共同决定实验身份。",
    ),
    "chapter3/data.py": (
        "Chapter 3 数据边界",
        "冻结数据缓存 -> split 检查 -> Dataset/DataLoader -> 可追溯的数据身份",
        "负责 baseline/block-MS 配对实验共用的输入契约和防泄漏检查。",
    ),
    "chapter3/model.py": (
        "Chapter 3 模型工厂",
        "统一模型配置 -> baseline 或 block-MS -> 一致的输入输出接口",
        "配对实验只允许受控变量不同，其余结构和训练口径由配置锁定。",
    ),
    "chapter3/engine.py": (
        "Chapter 3 单轮训练与评估引擎",
        "batch 搬运 -> 前向/损失 -> 反向更新或无梯度评估 -> 指标聚合",
        "不决定实验身份，只执行上层传入的模型、数据和优化器。",
    ),
    "chapter3/train.py": (
        "Chapter 3 单个 run 入口",
        "读取冻结配置 -> 建模/训练/验证 -> 最优权重 -> 测试与 run_report",
        "支持安全恢复；产物必须携带 release/data/config 身份。",
    ),
    "chapter3/run_pair.py": (
        "baseline 与 block-MS 配对编排",
        "同一 release lock 下顺序运行两个分支 -> 身份核验 -> pair_report",
        "配对是论文公平比较的最小单位，任一分支失败都不应生成正式结论。",
    ),
    "chapter3/preflight.py": (
        "服务器运行前置检查",
        "依赖/数据/锁文件/代码身份 -> 快速失败或放行",
        "只做验证，不修改训练数据；失败信息用于阻止错误实验消耗资源。",
    ),
    "chapter3/run_server.sh": (
        "Chapter 3 服务器一键入口",
        "预检 -> baseline/block-MS 配对运行 -> 汇总与产物核验",
        "smoke 只验证链路；正式论文证据必须来自非 smoke 运行。",
    ),
    "chapter3/collect_results.py": (
        "Chapter 3 结果收集器",
        "扫描合法 run/pair 报告 -> 身份过滤 -> 汇总表",
        "不会把 smoke 或身份不匹配结果自动提升为正式证据。",
    ),
}


REFERENCE_FILES = (
    "baseline/README.md",
    "baseline/requirements.txt",
    "twostage/README.md",
    "twostage/requirements.txt",
    "twostage/docs/CURRENT_BEST.md",
    "twostage/docs/MAINLINE_FREEZE.md",
    "chapter3/README.md",
    "chapter3/requirements.txt",
    "chapter3/source_lock.json",
    "chapter3/release_lock.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relpath(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def parse_index() -> dict[str, tuple[str, str]]:
    mapping: dict[str, tuple[str, str]] = {}
    row = re.compile(r"^\|\s*((?:baseline|twostage|chapter3)/[^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|$")
    for line in INDEX.read_text(encoding="utf-8").splitlines():
        match = row.match(line)
        if match:
            mapping[match.group(1).strip()] = (match.group(2).strip(), match.group(3).strip())
    return mapping


def discover_sources() -> list[Path]:
    files: list[Path] = []
    for area in SOURCE_AREAS:
        for path in (ROOT / area).rglob("*"):
            if path.is_file() and path.suffix.lower() in CODE_SUFFIXES:
                files.append(path)
    return sorted(files, key=relpath)


def one_line(text: str) -> str:
    return " ".join(text.strip().split())


def purpose_for_symbol(node: ast.AST) -> str:
    name = getattr(node, "name", "")
    doc = ast.get_docstring(node, clean=True)
    if doc:
        return one_line(doc.splitlines()[0])
    rules = (
        (r"^__init__$", "初始化对象状态并保存后续计算需要的配置或子模块"),
        (r"^(forward|call)$", "执行核心前向计算，张量形状以所在模块的数据契约为准"),
        (r"^(train|train_one_epoch)", "执行训练过程并返回本轮统计"),
        (r"^(eval|evaluate|test|validate)", "在无参数更新条件下计算评估指标"),
        (r"^(load|read|get)_", "读取或构造调用方需要的数据对象"),
        (r"^(save|write|dump)_", "将结果持久化到指定位置"),
        (r"^(build|make|create)_", "按配置构造并返回目标对象"),
        (r"^(plot|draw|visual)", "生成可视化结果并保存或返回图形对象"),
        (r"^(compute|calc|metric)", "计算派生量或评价指标"),
        (r"^(parse|resolve|normalize)", "解析、校验并规范化输入"),
        (r"^(main|run)$", "组织本脚本的端到端执行流程"),
    )
    for pattern, description in rules:
        if re.search(pattern, name, flags=re.IGNORECASE):
            return description
    kind = "类" if isinstance(node, ast.ClassDef) else "函数"
    return f"{kind} {name}：封装当前模块中的一个独立职责，具体计算见下方原始实现"


def signature_summary(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(base) for base in node.bases]
        return "继承：" + (", ".join(bases) if bases else "无显式父类")
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ""
    args = node.args
    names = [arg.arg for arg in args.posonlyargs + args.args]
    if args.vararg:
        names.append("*" + args.vararg.arg)
    names.extend(arg.arg for arg in args.kwonlyargs)
    if args.kwarg:
        names.append("**" + args.kwarg.arg)
    visible = [name for name in names if name not in {"self", "cls"}]
    return "参数：" + (", ".join(visible) if visible else "无显式业务参数")


def symbol_comment(node: ast.AST, indent: str) -> list[str]:
    name = getattr(node, "name", "")
    result = [
        indent + "# ------------------------------------------------------------------",
        indent + f"# 【{type(node).__name__}：{name}】{purpose_for_symbol(node)}。",
        indent + f"# {signature_summary(node)}。",
    ]
    if isinstance(node, ast.ClassDef):
        result.append(indent + "# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。")
    else:
        result.append(indent + "# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。")
    result.append(indent + "# ------------------------------------------------------------------")
    return result


PHASE_RULES = (
    (r"ArgumentParser\(|parse_args\(", "配置入口：解析命令行参数，参数值将进入实验身份与产物记录。"),
    (r"(np\.load|pd\.read|read_csv|read_txt|load_state_dict|torch\.load)\(", "数据/状态读取：确认路径、split 和检查点身份与当前运行一致。"),
    (r"DataLoader\(", "批处理装载：这里决定 batch、shuffle、worker 和样本顺序语义。"),
    (r"\b(model|net)\s*=", "模型构造：从此处开始，结构开关必须与后续检查点严格匹配。"),
    (r"(AdamW?|SGD|Optimizer|lr_scheduler)\(", "优化配置：学习率、权重衰减和调度策略会直接影响可复现性。"),
    (r"\bfor\s+epoch\b", "训练主循环：每轮训练、验证、选模和日志应保持同一评价口径。"),
    (r"\b(loss|criterion)\b.*=", "损失计算：注意标签形状、忽略位置和多分支权重。"),
    (r"\.backward\(", "反向传播：此前应已完成非有限值检查和必要的梯度缩放。"),
    (r"(torch\.save|json\.dump|savefig)\(", "产物写入：保存内容应能追溯到数据、配置、代码和随机种子。"),
)


def module_header(relative: str, status: str, role: str) -> list[str]:
    context = MODULE_CONTEXT.get(relative)
    title = context[0] if context else role.rstrip("。")
    route = context[1] if context else "由调用方输入 -> 本模块职责 -> 返回值或产物"
    io_note = context[2] if context else "输入输出和副作用请结合函数注释及原始实现确认。"
    origin = "上游 baseline 演化代码" if relative.startswith("baseline/") else "本项目新增实现"
    return [
        "# ============================================================================",
        f"# 注释副本：{relative}",
        f"# 模块定位：{title}",
        f"# 状态标记：{status}",
        f"# 核心职责：{role}",
        f"# 技术路径：{route}",
        f"# 输入/输出：{io_note}",
        f"# 来源说明：{origin}；原文件位于项目根目录同名路径。",
        "# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。",
        "# ============================================================================",
        "",
    ]


def annotate_python(source: Path, target: Path, info: dict[str, tuple[str, str]]) -> dict:
    relative = relpath(source)
    text = source.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    tree = ast.parse(text, filename=str(source))
    status, role = info.get(relative, ("未在索引中标记", "保留的代码模块"))
    insertions: dict[int, list[str]] = defaultdict(list)

    header_at = 0
    if lines and lines[0].startswith("#!"):
        header_at = 1
    if header_at < len(lines) and re.match(r"^#.*coding[:=]", lines[header_at]):
        header_at += 1
    insertions[header_at].extend(module_header(relative, status, role))

    symbol_count = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            symbol_count += 1
            start = min([decorator.lineno for decorator in node.decorator_list], default=node.lineno) - 1
            indent = re.match(r"^\s*", lines[start]).group(0)
            insertions[start].extend(symbol_comment(node, indent))

    phase_count = 0
    for number, line in enumerate(lines):
        if line.lstrip().startswith("#"):
            continue
        for pattern, note in PHASE_RULES:
            if phase_count < 24 and re.search(pattern, line):
                indent = re.match(r"^\s*", line).group(0)
                insertions[number].append(indent + "# 【关键步骤】" + note)
                phase_count += 1
                break

    output: list[str] = []
    for number, line in enumerate(lines):
        output.extend(insertions.get(number, []))
        output.append(line)
    output.extend(insertions.get(len(lines), []))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(output) + ("\n" if text.endswith(("\n", "\r")) else ""), encoding="utf-8")
    ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
    return {"symbols_annotated": symbol_count, "phase_notes": phase_count}


def annotate_shell(source: Path, target: Path, info: dict[str, tuple[str, str]]) -> dict:
    relative = relpath(source)
    text = source.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    status, role = info.get(relative, ("未在索引中标记", "Shell 编排脚本"))
    output: list[str] = []
    start = 0
    if lines and lines[0].startswith("#!"):
        output.append(lines[0])
        start = 1
    output.extend(module_header(relative, status, role))
    function_count = 0
    for line in lines[start:]:
        match = re.match(r"^(\s*)(?:function\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(\)\s*\{", line)
        if match:
            function_count += 1
            output.extend([
                match.group(1) + "# ------------------------------------------------------------------",
                match.group(1) + f"# 【Shell 函数：{match.group(2)}】封装一个可复用的编排或检查步骤。",
                match.group(1) + "# 输入主要来自参数和环境变量；失败应以非零退出码阻断后续流程。",
                match.group(1) + "# ------------------------------------------------------------------",
            ])
        if re.search(
            r"(?:\bpython(?:3)?\b|\$PYTHON_BIN).*"
            r"(?:build_priors|train|eval|preflight|run_pair|collect_results|chapter3\.)",
            line,
        ):
            indent = re.match(r"^\s*", line).group(0)
            output.append(indent + "# 【关键阶段】启动 Python 子流程；其参数共同构成实验配置。")
        output.append(line)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(output) + ("\n" if text.endswith(("\n", "\r")) else ""), encoding="utf-8")
    return {"symbols_annotated": function_count, "phase_notes": sum("【关键阶段】" in line for line in output)}


def notebook_export(source: Path, target: Path, info: dict[str, tuple[str, str]]) -> dict:
    relative = relpath(source)
    status, role = info.get(relative, ("分析", "交互式分析 Notebook"))
    notebook = json.loads(source.read_text(encoding="utf-8"))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    export = target.with_suffix(".annotated.py")
    lines = module_header(relative, status, role)
    code_cells = 0
    markdown_cells = 0
    for index, cell in enumerate(notebook.get("cells", []), start=1):
        raw = "".join(cell.get("source", []))
        if cell.get("cell_type") == "markdown":
            markdown_cells += 1
            lines.append(f"# ===== Markdown 单元 {index}：背景、结论或操作说明 =====")
            lines.extend("# " + item if item else "#" for item in raw.splitlines())
        elif cell.get("cell_type") == "code":
            code_cells += 1
            lines.append(f"# ===== Code 单元 {index}：按 Notebook 原顺序执行 =====")
            for item in raw.splitlines():
                if item.lstrip().startswith(("%", "!", "?")):
                    lines.append("# Notebook 专用命令，导出阅读版中不直接执行：" + item)
                else:
                    lines.append(item)
        lines.append("")
    export.write_text("\n".join(lines), encoding="utf-8")
    return {"symbols_annotated": 0, "phase_notes": code_cells, "markdown_cells": markdown_cells}


def is_subsequence(original: Path, annotated: Path) -> bool:
    source_lines = original.read_text(encoding="utf-8-sig").splitlines()
    target_lines = iter(annotated.read_text(encoding="utf-8-sig").splitlines())
    return all(any(candidate == wanted for candidate in target_lines) for wanted in source_lines)


def write_upstream_report() -> None:
    text = """# 上游 baseline 来源与本地演化

## 1. 锁定的上游身份

- 上游仓库：https://github.com/shuai-shuai1/2nd-EBDSC
- 默认分支：`main`
- 锁定提交：`49d38efea5201dcbd0950f86835f92a4935d9ad1`
- 提交时间：2025-07-04T13:49:48+08:00
- 本项目 `chapter3/source_lock.json` 的 archived_baseline 提交与该上游 HEAD 一致。

## 2. 对比结论

按完整相对路径和 SHA-256 比较，上游源码与本地 `baseline/` 的目录结构一致：

- 34 个文件字节级相同；
- 6 个源文件有本地修改；
- 本地额外内容主要是缓存、日志、权重和图片等运行产物，不属于上游源码。

## 3. 六个本地修改文件

| 文件 | 本地演化 | 理解重点 |
|---|---|---|
| `mix_data_pos_all.py` | 修正 DOA 字段误取 TOA 的错误 | 这是数据语义修复，会直接影响方位角特征 |
| `mix_data_pos_all_air.py` | 同上 | 空中数据变体同步修复 |
| `mix_data_pos_all_PRI.py` | 同上 | PRI 消融变体同步修复 |
| `ModernTCN.py` | 增加 9/21/51 多尺度深度卷积、softmax 分支融合与结构重参数化；改为设备/类型安全的 padding | 这是 Block-MS 方法的核心演化 |
| `my_tools.py` | 增加输出目录、紧凑布局、关闭图对象和有限值统计 | 改善批量实验稳定性与图表可读性 |
| `tcn_pos_all.py` | 增加路径/worker 配置、脚本指纹、有限值保护、安全 AMP/梯度、检查点有效性和服务器友好报告 | 将竞赛脚本加固为可审计实验入口 |

## 4. 阅读顺序

先读上游 README 和本地差异表，再读 `baseline/tcn_pos_all.py` 的注释副本。模型创新应沿
`tcn_pos_all.py -> ModernTCN.py` 追踪；数据修复应沿
`tcn_pos_all.py -> mix_data_pos_all.py` 追踪。
"""
    (OUT / "UPSTREAM_BASELINE_COMPARISON.md").write_text(text, encoding="utf-8")


def write_readme(totals: dict[str, int]) -> None:
    text = f"""# 全量中文注释源码镜像

本目录是项目代码的学习副本。原始代码仍位于项目根目录的 `baseline/`、`twostage/`、
`chapter3/`，没有被本生成器修改。

## 覆盖范围

- Python：{totals['py']} 个原脚本；
- Shell：{totals['sh']} 个原脚本；
- Notebook：{totals['ipynb']} 个原文件，并额外生成同名 `.annotated.py` 阅读版；
- 已注释类/函数/方法：{totals['symbols']} 个；
- 已插入关键阶段提示：{totals['phases']} 处。

数据集、权重、日志、图片、缓存和其他生成产物不复制，因为它们不是代码，也可能体积很大。

## 如何阅读

1. 先读 `UPSTREAM_BASELINE_COMPARISON.md`，理解官方上游与本地 baseline 的关系。
2. 再读 `baseline/tcn_pos_all.py`，建立最初训练主链。
3. 接着读 `twostage/build_priors.py`、`twostage/model.py`、`twostage/train.py`。
4. 最后读 `chapter3/run_server.sh`、`run_pair.py`、`train.py`，理解论文实验闭环。
5. 每个文件开头都有模块定位、技术路径、输入输出与状态；每个类/函数前有职责注释。

## 快速导航

- [完整技术手册](../project_technical_manual/README.md)
- [上游来源与六个本地改动](UPSTREAM_BASELINE_COMPARISON.md)
- [baseline 训练主入口](baseline/tcn_pos_all.py)
- [Stage 1 先验构建](twostage/build_priors.py)
- [Stage 2 融合模型](twostage/model.py)
- [Stage 2 训练入口](twostage/train.py)
- [Chapter 3 服务器入口](chapter3/run_server.sh)
- [Chapter 3 成对实验编排](chapter3/run_pair.py)
- [覆盖、哈希与保序清单](MANIFEST.json)

## 安全边界

- 本目录是阅读材料，不是正式运行入口；
- 注释脚本保留原始语句顺序，但路径相对关系已改变；
- 正式运行、测试和复现实验时仍使用项目根目录原脚本；
- `MANIFEST.json` 记录原文件与注释副本的哈希、注释数量和保序检查结果。
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"输出目录已存在，为避免覆盖请先人工确认：{OUT}")
    OUT.mkdir(parents=True)
    info = parse_index()
    sources = discover_sources()
    records: list[dict] = []
    totals = {"py": 0, "sh": 0, "ipynb": 0, "symbols": 0, "phases": 0}

    for source in sources:
        relative = relpath(source)
        target = OUT / relative
        if source.suffix == ".py":
            stats = annotate_python(source, target, info)
            totals["py"] += 1
        elif source.suffix == ".sh":
            stats = annotate_shell(source, target, info)
            totals["sh"] += 1
        else:
            stats = notebook_export(source, target, info)
            totals["ipynb"] += 1
        totals["symbols"] += stats.get("symbols_annotated", 0)
        totals["phases"] += stats.get("phase_notes", 0)
        records.append({
            "source": relative,
            "annotated": target.relative_to(OUT).as_posix(),
            "source_sha256": sha256(source),
            "annotated_sha256": sha256(target),
            "source_lines_preserved_in_order": is_subsequence(source, target) if source.suffix in {".py", ".sh"} else sha256(source) == sha256(target),
            **stats,
        })

    for relative in REFERENCE_FILES:
        source = ROOT / relative
        if source.exists():
            target = OUT / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    write_upstream_report()
    write_readme(totals)
    manifest = {
        "purpose": "学习用全量中文注释源码镜像",
        "project_root": str(ROOT),
        "source_areas": list(SOURCE_AREAS),
        "upstream_baseline": {
            "repository": "https://github.com/shuai-shuai1/2nd-EBDSC",
            "branch": "main",
            "commit": "49d38efea5201dcbd0950f86835f92a4935d9ad1",
        },
        "totals": totals,
        "all_source_lines_preserved_in_order": all(item["source_lines_preserved_in_order"] for item in records),
        "records": records,
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(OUT),
        "totals": totals,
        "records": len(records),
        "preserved": manifest["all_source_lines_preserved_in_order"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
