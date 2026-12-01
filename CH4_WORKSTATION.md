# 第四章单尺度与多尺度对照

本分支从原始 [2nd-EBDSC](https://github.com/shuai-shuai1/2nd-EBDSC) 的 `49d38ef` 开始。论文实验的入口为 `run_ch4_pair.py`，直接使用这一分支的 `ModernTCN.py`。

- 单尺度组沿用原始 51 点卷积和 5 点重参数化支路。多尺度组在块内并联 9、21、51 点卷积，通过 softmax 权重融合，仅 51 点分支保留 5 点支路。
- 两组都使用真实 DOA。原始 `mix_data_pos_all.py` 把 TOA 赋给了 DOA 列，本分支单独修正该处以沿用论文实验的数据口径。
- 两组固定使用相同的 20,000 个训练窗口和 2,000 个源域验证窗口，窗长 1024，随机种子 3407，AdamW，初始学习率 0.00256，批量 32，MultiStepLR（45／75，γ=0.5），各跑 100 轮。聚类软先验、RCVG 和后期融合关闭。
- 每轮在从 Test-III 固定抽取的 1,000 个 `testing_loader_mini` 窗口上计算逐脉冲交叉熵。以 100 轮中的最低值保存各组最佳权重。源域验证指标用于监控训练。
- 选点窗口使用种子 3409。目标小样本评价集 `targetmini` 使用种子 3407 从 Test-III 另行抽样 1,000 个窗口。复杂测试集为 Test-I／II／III 的 5,214 个非重叠分片。这两项评价在选点后进行，均与选点集共享 Test-III 原始序列。

## 工位启动多尺度单组

在仓库根目录使用单卡 RTX 4090、PyTorch 2.1.0 和 CUDA 12.1 的环境。外部数据根目录应直接包含 `训练数据集` 和 `验证数据集`。输出目录为本轮新目录。

```powershell
python .\run_ch4_pair.py --variant block_ms --data-root 'D:\替换为实际数据根目录' --output .\outputs\fenxuan4_block_ms_mini_3407
```

中断后追加 `--resume`，保留同一代码、`--variant block_ms`、数据根和输出目录。省略 `--variant` 时按配对模式运行。

## 图表和结果

每 5 轮刷新 `block_ms/loss.png`，训练完成后再次保存。曲线绘制训练交叉熵、源域验证交叉熵、Test-III 选点交叉熵和选点集准确率。

多尺度组导出三个评价集的混淆矩阵。真实标签在行，预测标签在列，色值按行归一化，格内显示脉冲计数。`block_ms/` 还保存 `history.json`、`final_report.json`、`best.pth` 和 `last.pth`。根目录保存 `protocol.json`，其中有 `testing_loader_mini` 的抽样种子和窗口指纹。`final_report.json` 记录所选轮次与选点损失 `selection_loss`。配对模式额外生成 `comparison.json`。旧的源域选点任务保留其原输出目录，本轮用新目录启动。

当前入口复用已验证的训练、数据封装与度量逻辑，代码来源为研究仓库 `416eb4f`。AMP 溢出由 GradScaler 跳过该步并调整缩放。原始 `tcn_pos_all.py` 保留供追溯。
