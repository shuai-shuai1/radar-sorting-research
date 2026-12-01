# 第四章单尺度与多尺度对照

本分支从原始 [2nd-EBDSC](https://github.com/shuai-shuai1/2nd-EBDSC) 的 `49d38ef` 开始。论文实验的入口为 `run_ch4_pair.py`，直接使用这一分支的 `ModernTCN.py`。

- 单尺度组沿用原始 51 点卷积和 5 点重参数化支路。多尺度组在块内并联 9、21、51 点卷积，通过 softmax 权重融合，仅 51 点分支保留 5 点支路。
- 两组都使用真实 DOA。原始 `mix_data_pos_all.py` 把 TOA 赋给了 DOA 列，本分支单独修正该处以沿用论文实验的数据口径。
- 两组固定使用相同的 20,000 个训练窗口和 2,000 个源域验证窗口，窗长 1024，随机种子 3407，AdamW，初始学习率 0.00256，批量 32，MultiStepLR（45／75，γ=0.5），各跑 100 轮。聚类软先验、RCVG 和后期融合关闭。
- 两组的检查点均按源域验证交叉熵最小选取。Test-III 的 1,000 个窗口和 Test-I／II／III 的 5,214 个窗口在两组选点后评估。

## 工位启动多尺度单组

在仓库根目录使用单卡 RTX 4090、PyTorch 2.1.0 和 CUDA 12.1 的环境。外部数据根目录应直接包含 `训练数据集` 和 `验证数据集`。输出目录为本轮新目录。

```powershell
python .\run_ch4_pair.py --variant block_ms --data-root 'D:\替换为实际数据根目录' --output .\outputs\fenxuan4_block_ms_3407
```

中断后追加 `--resume`，保留同一代码、`--variant block_ms`、数据根和输出目录。省略 `--variant` 时按配对模式运行。

## 图表和结果

每 5 轮刷新 `block_ms/loss.png`，训练完成后再次保存。曲线绘制训练交叉熵、源域验证交叉熵与准确率。目标数据评价在源域验证选点完成后进行。

多尺度组导出三个评价集的混淆矩阵。真实标签在行，预测标签在列，色值按行归一化，格内显示脉冲计数。`block_ms/` 还保存 `history.json`、`final_report.json`、`best.pth` 和 `last.pth`。根目录保存 `protocol.json`，配对模式额外生成 `comparison.json`。复用已完成的 Baseline 做论文对照前，用其运行记录核对实际输入、数据划分、训练参数和选点规则。

当前入口复用已验证的训练、数据封装与度量逻辑，代码来源为研究仓库 `416eb4f`。AMP 溢出由 GradScaler 跳过该步并调整缩放。原始 `tcn_pos_all.py` 保留供追溯。
