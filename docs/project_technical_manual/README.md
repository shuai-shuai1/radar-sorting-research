# 雷达脉冲分选项目技术文档

> 文档基于 2026-08-12 当前工作区快照编写。当前工作区包含未提交修改和未跟踪文件；本文描述的是“磁盘上实际存在的代码”，不是某个历史 Git 提交。

> baseline 的官方来源已核验为 [shuai-shuai1/2nd-EBDSC](https://github.com/shuai-shuai1/2nd-EBDSC)，当前上游 `main` 的 HEAD 为 `49d38efea5201dcbd0950f86835f92a4935d9ad1`，与本项目 `chapter3/source_lock.json` 记录的 archived_baseline 提交一致。

## 1. 先读结论

这个仓库不是一条单一训练路线，而是三个职责不同、相互有继承关系的子系统：

1. baseline：原始竞赛基线与历史实验代码。负责 TXT 雷达脉冲数据合成、Wide-Value-Embedding（WVEmb）、ModernTCN 及 Transformer/TimesNet 等备选模型。
2. twostage：当前两阶段工程主线。Stage 1 用 UMAP + HDBSCAN 产生可拒绝的类别先验；Stage 2 用 ModernTCN 主干、可靠性门控、可选注意力和晚期融合完成逐脉冲分类。
3. chapter3：论文第三章的隔离成对实验。它刻意不包含 Stage 1、RCVG、注意力和晚期融合，只公平比较单尺度 Baseline 与逐块多尺度 Block-MS，并增加发布锁、数据指纹、输入轨迹、断点恢复和成对报告。

此外，data2 保存 2025 金海豚 HDF5/XML 数据，但当前仓库中的 Python/Shell 代码没有引用 data2。它目前是“已放入项目的数据资产”，不是“已经接入的训练数据源”。

## 2. 文档范围

本手册覆盖：

- 60 个 Python 文件；
- 6 个 Shell 脚本；
- 2 个 Jupyter Notebook；
- baseline、twostage、chapter3 的 README、配置、锁文件和代表性结果报告；
- 训练数据集/验证数据集的 TXT 格式；
- data2 中 208 个 H5、20 个 XML 和 2 个数据说明文件的目录级结构；
- 模型输入输出形状、核心公式、训练/评估/检查点流程；
- 当前已保存结果、可复现边界、数据泄漏风险和论文可声明边界。
- `docs/annotated_source/` 中与 68 个代码文件一一对应的中文注释副本；原代码语句保序，另外提供清单和哈希。

生成物、二进制 H5 内容和大体积模型权重不逐字展开；它们按格式、用途和来源进行说明。

## 3. 推荐阅读顺序

| 顺序 | 文档 | 解决的问题 |
|---|---|---|
| 0 | [00_上游来源与本地演化.md](00_上游来源与本地演化.md) | 官方 baseline 从哪里来，本地六处源码演化是什么 |
| 1 | [01_项目总览与技术路线.md](01_项目总览与技术路线.md) | 整个项目在解决什么问题，三条路线如何分工 |
| 2 | [02_数据格式与数据工程.md](02_数据格式与数据工程.md) | 原始脉冲怎样变成 1024 长度训练窗口和 WVEmb |
| 3 | [03_Baseline历史基线详解.md](03_Baseline历史基线详解.md) | 原始竞赛代码、模型和历史实验逻辑 |
| 4 | [04_TwoStage阶段一先验构建.md](04_TwoStage阶段一先验构建.md) | UMAP/HDBSCAN 先验到底怎样构建 |
| 5 | [05_TwoStage阶段二融合模型.md](05_TwoStage阶段二融合模型.md) | 主干、RCVG、注意力、门控、训练选择规则 |
| 6 | [06_Chapter3论文实验管线.md](06_Chapter3论文实验管线.md) | 公平成对实验、发布锁、恢复和论文结论门槛 |
| 7 | [07_逐脚本职责索引.md](07_逐脚本职责索引.md) | 每个脚本是做什么的、是否在主路径上 |
| 8 | [08_关键代码注释与张量形状.md](08_关键代码注释与张量形状.md) | 关键实现的逐步解释和形状变化 |
| 9 | [09_运行复现测试与排错.md](09_运行复现测试与排错.md) | 怎样运行、验证、恢复和排错 |
| 10 | [10_风险限制与维护建议.md](10_风险限制与维护建议.md) | 哪些结果能用、哪些风险要优先解决 |

如果你的目标是“边看代码边理解”，可直接进入 [全量中文注释源码镜像](../annotated_source/README.md)。它保留 `baseline/`、`twostage/`、`chapter3/` 原目录结构，并在每个文件开头解释模块职责、技术路径、输入输出和上下游关系。

## 4. 术语速查

| 术语 | 含义 |
|---|---|
| Pulse / 脉冲 | 最小分类单位；模型对窗口内每个脉冲输出一个类别 |
| Window / 窗口 | 连续 1024 个脉冲构成的模型样本 |
| TOA | Time of Arrival，到达时间 |
| RF | Radio Frequency，载频/射频 |
| PW | Pulse Width，脉宽 |
| PA | Pulse Amplitude，脉冲幅度 |
| DOA | Direction of Arrival，到达角 |
| PRI | Pulse Repetition Interval，相邻 TOA 差 |
| WVEmb | Wide-Value-Embedding，把一个标量映射为 128 维周期值编码 |
| Anchor | 不使用 Stage 1 先验修正的主干输出 |
| Prior | Stage 1 输出的 12 类概率向量 |
| Fused | Anchor/注意力主路径与先验偏置融合后的输出 |
| RCVG | 依先验可靠性抑制 WVEmb 高维通道的门控 |
| Block-MS | 每个 ModernTCN Block 内使用 9/21/51 三个时间卷积分支 |
| Stage-MS | 三套完整深层 Stage 分别使用 9/21/51，再做全局融合 |
| Structural Reparameterization | 训练时多分支卷积在推理前合并为一个等价卷积 |

## 5. 当前事实边界

- twostage 已保存的当前最佳报告是 0419_04-09，报告给出 valid 99.04%、testing_loader 84.47%、targetmini 92.18%。
- 名为 run_current_best_mainline.sh 的脚本与 0419 报告并不完全一致：脚本使用 batch 24、重建 Stage 1 且未显式开启 RCVG；0419 说明/报告对应 batch 32、复用既有 prior、RCVG 开启。因此不能把该脚本当成 0419 的精确复现入口。
- 该结果按 testing_loader_mini 损失选择检查点，并且 Stage 1 的主线脚本允许使用 targetmini/testing_loader 信息调先验，因此它是工程最佳结果，不是严格独立测试协议。
- chapter3 的发布锁、恢复、服务器 Shell 流程和 smoke 成对运行已有产物。
- 现有 pair_report 全部标记为 smoke，均不允许论文声称 Block-MS 独立优于 Baseline。
- chapter3 的正式目标只有在非 smoke、100 轮、成对输入一致且 chapter3_claim_allowed=true 时才闭环。

## 6. 文档维护规则

代码发生下列变化时，应同步更新手册：

- 新增/删除入口脚本：更新 07；
- 修改输入特征、窗口长度或 WVEmb：更新 02 和 08；
- 修改 Stage 1 特征、聚类或回填：更新 04；
- 修改门控、融合、检查点选择：更新 05；
- 修改 chapter3 锁文件或正式协议：更新 06 和 09；
- 得到正式非 smoke 结果：更新 README、06 和 10 的状态结论。
- 原脚本发生变化：重新运行 `tools/generate_annotated_source.py`，检查 `MANIFEST.json` 的 68 项覆盖和原语句保序结果。
