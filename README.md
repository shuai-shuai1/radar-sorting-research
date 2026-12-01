# 雷达信号分选实验复现

这个仓库归档毕业论文《复杂电磁条件下基于深度学习的雷达信号智能分选方法研究》相关深度学习实验源码和协议。工位接手时，从 [工位复核任务](docs/workstation_review.md) 开始，再按 [实验沿革](docs/experiment_history.md) 核对各版本。当前正式对照的入口为 [run_ch4_pair.py](run_ch4_pair.py)。

| 路径 | 用途 |
|---|---|
| `baseline/` | 历史基线、Transformer、单尺度 ModernTCN、WVEmbs 和数据处理 |
| `twostage/` | 聚类先验生成、RCVG、后期融合、历史训练和评估入口 |
| `chapter3/` | 旧编号对应的独立主干对照实现。当前入口复用其中的数据、模型、训练与评估函数 |
| `run_ch4_pair.py` | 当前论文第四章的无先验单尺度／多尺度对照，按源域验证集选点 |
| `docs/project_technical_manual/` | 原始项目技术手册和脚本索引 |
| `docs/annotated_source/` | 历史注释副本，用于阅读。实际运行从根目录入口进入 |
| `docs/historical_review/` | 早期复现记录与论文—代码对应表，阅读时结合当前协议 |

原始公开基线为 [shuai-shuai1/2nd-EBDSC](https://github.com/shuai-shuai1/2nd-EBDSC)，上游提交为 `49d38efea5201dcbd0950f86835f92a4935d9ad1`。本仓库源码来自本机后续实验工程快照。Notebook 保留代码和文字，已清空输出。原始数据、模型权重及大体积运行产物在各机独立保存。

## 工位运行

按现稿使用单卡 RTX 4090、PyTorch 2.1.0 和 CUDA 12.1。运行环境还需要 einops、joblib、matplotlib、numpy、pandas 和 scikit-learn。旧 `chapter3/requirements.txt` 对应其历史环境，当前配对入口以现稿环境为准。

从仓库根目录启动，数据根直接包含 `训练数据集` 与 `验证数据集` 两个原始目录。将路径按工位实际情况替换。

```powershell
python .\run_ch4_pair.py --data-root 'D:\path\to\radar-data' --output 'D:\path\to\ch4_pair_3407'
```

同一次运行的恢复方式取决于原入口的代码哈希、配置和数据。已经在工位运行的实验沿用其原入口和输出目录。首次复核从读取运行快照与结果开始。
