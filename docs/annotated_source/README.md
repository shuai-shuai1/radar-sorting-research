# 全量中文注释源码镜像

本目录是项目代码的学习副本。原始代码仍位于项目根目录的 `baseline/`、`twostage/`、
`chapter3/`，没有被本生成器修改。

## 覆盖范围

- Python：60 个原脚本；
- Shell：6 个原脚本；
- Notebook：2 个原文件，并额外生成同名 `.annotated.py` 阅读版；
- 已注释类/函数/方法：608 个；
- 已插入关键阶段提示：227 处。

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
