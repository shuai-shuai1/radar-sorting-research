# 04 TwoStage 阶段一：先验构建

## 1. 目标与假设

Stage 1 不负责最终逐脉冲分类。它把一个 1024 脉冲窗口压缩成统计向量，通过无监督结构估计该窗口可能包含的类别分布。

核心假设：

> 即使单个脉冲难分，窗口级 TOA、RF、PW、PA、DOA、PRI 和占空比统计仍会形成可利用的局部流形和密度簇。

核心约束：

> 聚类先验必须可拒绝。如果聚类全噪声、熵高、置信度低或发生模式塌缩，Stage 2 应回到主干判断。

## 2. 入口与产物

入口：

- twostage/build_priors.py；
- 通常由 twostage/run.sh 调用。

主要产物：

- artifacts/windows/*.npy：主输入和标签缓存；
- artifacts/priors/*.npz：各 split 先验；
- artifacts/priors/meta.json：模型与配置摘要；
- artifacts/priors/prior_cache_meta.json：缓存身份；
- artifacts/windows/split_meta.json：split 统计；
- artifacts/windows/train_pool_manifest.json：训练池清单；
- logs/data_audit_latest.json：Stage 1 质量审计。

## 3. 窗口生成

build_priors.py 调用 baseline 数据生成器产生：

- train；
- valid；
- testing_loader_mini；
- targetmini；
- testing_loader；
- 可选多个 train_pool。

多训练池的目的不是扩大固定数据文件，而是用不同 seed 预生成不同动态混合窗，Stage 2 按周期切换，降低只记住一套窗口的风险。

## 4. 35 维统计特征

对 7 个一维序列分别计算 5 个统计量：

序列：

1. TOA；
2. RF；
3. PW；
4. PA；
5. DOA；
6. PRI；
7. log(PW/PRI)。

统计量：

1. mean；
2. std；
3. q10；
4. q50；
5. q90。

因此总维数：

7 × 5 = 35。

PRI 由相邻 TOA 差得到。小于等于阈值的 PRI 被替换为安全回退值；PW/PRI 先做带符号 log1p，再截断极端值。

另外计算但不并入 35 维主体的诊断字段：

- RF 中位数；
- DOA 中位数；
- PRI 中位数；
- 非正 PRI 比例；
- 极端 PW/PRI 比例；
- log ratio 截断比例；
- RF 标准差。

## 5. 标签摘要

虽然聚类是 Stage 1 的结构核心，训练源窗口仍有逐脉冲标签。代码为每个窗口计算：

- majority：窗口多数类；
- label_entropy：窗口类别混合程度。

majority 用于将聚类映射成 12 类概率、调参与审计，不替代 Stage 2 的逐脉冲标签。

## 6. 鲁棒缩放

对拟合集计算每个特征的：

- 低/高分位截断边界；
- median；
- IQR。

变换：

x_scaled = clip(x, low, high) - median，再除以 IQR。

IQR 过小时替换为 1，避免除零。这样比均值/标准差更不容易被异常窗口拉偏。

## 7. 复杂度和域分桶

代码建立多个辅助分桶：

- RF、DOA、PRI 分位数域桶；
- 窗口标签熵；
- 局部 KNN 稀疏度；
- RF 标准差；
- 综合 complexity bin；
- PRI 特殊弱区。

它们用于：

- 分层采样/重采样；
- 统计先验在不同域和难度下的质量；
- 触发专门的 pri_bin=1 模型；
- 定位需要 KNN 回填的弱区。

## 8. UMAP + HDBSCAN

### 8.1 UMAP

把 35 维鲁棒特征降至最多 10 维。目的：

- 保留局部邻域；
- 降低 HDBSCAN 在高维空间的密度估计难度；
- 让 KNN 弱区回填可在同一嵌入空间进行。

### 8.2 HDBSCAN

HDBSCAN 输出：

- cluster label；
- noise 标记；
- membership vector；
- largest cluster ratio。

对每个 cluster，根据拟合集窗口 majority 统计 cluster→12 类概率矩阵。

新样本先通过 UMAP transform，再通过 approximate_predict 或 membership vector 得到其聚类成员概率，最后乘 cluster→class 概率矩阵：

prior_vec = membership × cluster_class_prob

## 9. 先验清洗与拒绝

每行 prior_vec 先做非有限清理和归一化。然后计算：

- confidence = max(prior_vec)；
- entropy = normalized_entropy(prior_vec)；
- margin = top1 - top2。

如果出现：

- 全噪声；
- 熵极高；
- 置信度过低；
- 概率和无效；

就把该行退回 1/12 的均匀先验，并设置 fallback。

这一步非常关键：Stage 1 的失败不应产生一个“看似很自信”的错误类别偏置。

## 10. 自动调参与校准

代码可搜索 UMAP/HDBSCAN 候选，并用组合目标评价：

- majority NLL；
- majority accuracy；
- confidence；
- entropy；
- margin；
- fallback ratio；
- largest cluster ratio。

之后可对先验做 temperature/class-power 校准，并设 margin 安全条件，避免校准只提高置信度而损害判别。

### 方法学风险

主线脚本可设置：

- prior_tune_use_target=1；
- prior_tune_use_testing_loader=1；
- use_target_for_weakzone_ref=1。

这会把目标域信息用于 Stage 1 选择或回填。工程上可能提高效果，但正式论文必须将其写成半监督/转导式协议，或在严格对照中关闭。

## 11. pri_bin=1 专门模型

代码可为特定 PRI 弱区单独拟合 UMAP/HDBSCAN。专门先验不会无条件替换全局先验，而是只有在质量指标改善时按 alpha 混合：

p_final = (1-alpha) × p_global + alpha × p_special

alpha 由 margin、confidence、entropy 等改善量决定，并受上下限约束。

## 12. KNN 弱区回填

当样本位于指定 PRI/复杂度弱区，且全局先验满足高熵、低置信度或 fallback 条件时：

1. 在 UMAP 空间找参考邻居；
2. 按距离和参考质量加权类别概率；
3. 与旧先验按可靠度混合；
4. 重新计算 entropy/margin/confidence/fallback；
5. 仅在足够可分时清除 all_noise/fallback。

如果允许 targetmini 作为参考，这仍属于使用目标域标签/结构信息，必须单独披露。

## 13. 质量门

严格质量门主要检查：

- testing_loader_mini 的 margin、confidence、entropy；
- targetmini 的 margin、confidence、entropy；
- fallback/noise；
- 模式塌缩。

largest_cluster_ratio 更多作为 warning，因为先验只是辅助路径，不宜因单一聚类比例直接判死整个训练。

run_current_best_mainline.sh 和 run_stage13_plan.sh 会在 Stage 2 前读取 data_audit_latest.json，若质量门失败则停止。

## 14. 训练池与类别不平衡

当前 split_meta 显示多数类标签分布不均，部分窗口多数类几乎缺失，但一个窗口仍可能包含多个类别的脉冲。因此：

- Stage 1 的 majority 质量不能代表最终逐脉冲质量；
- 应同时看 prior NLL、entropy、fallback 和 Stage 2 per-class 指标；
- 不能只用窗口多数类 accuracy 宣称 12 类分选均衡。

## 15. build_priors.py 的逻辑分区

该文件约 2383 行，可按以下区块理解：

1. 窗口特征与标签摘要；
2. 鲁棒缩放、域桶、复杂度；
3. UMAP/HDBSCAN 拟合与预测；
4. 候选调参与校准；
5. 专门 PRI 模型；
6. 弱区 KNN 回填；
7. Stage 1 质量门和审计；
8. 多训练池/各 split 缓存写出；
9. 命令行参数和主流程。

不要从文件顶端逐行硬读。先按以上九段建立心智模型，再定位具体函数。
