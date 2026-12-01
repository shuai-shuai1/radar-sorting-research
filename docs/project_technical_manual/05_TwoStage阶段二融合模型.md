# 05 TwoStage 阶段二：融合模型、训练与评估

## 1. 输入输出

twostage/dataset.py 每个样本返回：

- x_main：[L,5,128]，或 learnable_emb 时 [L,5]；
- prior_vec：[12]，窗口级类别先验；
- prior_meta：[6]；
- y：[L]，逐脉冲标签。

批处理：

- x_main：[B,1024,5,128]；
- prior_vec：[B,12]；
- prior_meta：[B,6]；
- y：[B,1024]。

model.py 最终返回：

- logits_anchor：[B,1024,12]；
- logits_main_attn：[B,1024,12]；
- logits（fused）：[B,1024,12]；
- 门控和诊断字段。

## 2. 主干选择

### block_ms

导入 baseline/ModernTCN.py 的 ModernTCNnew。当前 baseline 文件启用逐 Block 多尺度 depthwise 卷积：

- 每个 Block 都有 9/21/51 三个分支；
- 各 Block 独立学习 softmax 权重；
- 其余 FFN、残差和分类头不变。

这是当前主线和 chapter3 论文方法对应的结构。

### stage_ms

twostage/ModernTCN_stage_ms.py 构造三套完整深层 Stage：

- 一套核 9；
- 一套核 21；
- 一套核 51；
- 三套 Stage 输出用全局 softmax 权重融合。

它的参数量和训练成本明显高于 block_ms。tests/smoke_stage_ms.py 只验证形状、有限值、反向梯度和分支权重，不证明其性能优于 block_ms。

## 3. Anchor 主路径

Anchor 是不受先验偏置影响的主干输出。流程：

1. 输入 WVEmb；
2. 可选 RCVG 抑制部分 embedding 维；
3. ModernTCN 提取 token features；
4. 分类头得到 logits_anchor。

Anchor 的存在有三个作用：

- 当 Stage 1 不可靠时提供回退；
- 单独计算 anchor loss，防止主干完全依赖先验；
- 在 no-harm 策略中与 fused 比较，决定推理使用哪个模式。

## 4. 先验清洗

进入融合前，prior_vec 会：

1. 把 NaN/Inf 变为有限值；
2. 截断负值；
3. 按行归一化；
4. 无效行回退均匀分布。

prior_meta 中的 confidence、entropy、noise、fallback、margin、largest-cluster-ratio 同样会做有限性处理。

## 5. 可靠性质量

模型组合先验质量：

quality ≈ w_conf × confidence × (1-entropy) + w_margin × margin

同时 hard_ok 要求：

- 不是 all_noise；
- 不是 fallback；
- entropy 不过高。

低于 quality_floor 或 hard_ok=false 时，先验影响被压低。quality、margin、anchor-prior 一致性共同进入后续门控。

## 6. RCVG

RCVG 根据窗口级先验质量决定 WVEmb 高维通道保留比例。

直觉：

- 先验可靠：保留更多细粒度高频 WVEmb 维度；
- 先验不可靠：轻度抑制高维，降低噪声值编码对主干的干扰；
- 抑制受 max_suppress 和 min_keep 限制，不能把主输入关掉。

关键参数：

| 参数 | 含义 |
|---|---|
| rcvg_cutoff | 质量阈值 |
| rcvg_temp | 平滑温度 |
| rcvg_max_suppress | 最大抑制 |
| rcvg_min_keep | 最小保留比例 |

run.sh 默认 enable_rcvg=0；必须看具体运行脚本或报告，不能只看模型中存在 RCVG 就认为某次结果使用了它。

## 7. 先验引导注意力

use_attention=true 时：

1. 从 prior_vec 和 prior_meta 生成先验 query/context；
2. 对 ModernTCN token features 做 cross-attention；
3. 用 g_attn 控制注意力残差；
4. 经过分类头得到 logits_main_attn。

门控受：

- quality；
- hard_ok；
- attn_suppress_floor；
- g_attn_floor；
- g_attn_cap；
- anchor 与 prior 是否冲突；

共同限制。

当前最佳冻结主线 use_attention=0，因此保存的最佳结果不是“注意力带来的提升”。

## 8. Anchor-Prior 冲突抑制

模型先把 anchor logits 转成概率，与 prior_vec 比较。如果主干和先验强烈冲突，尤其主干很自信而先验指向另一类，则压低：

- 注意力门；
- 先验晚期融合门。

这是 no-harm 思路的重要组成：先验不能因为自身 confidence 高就强行覆盖主干。

## 9. 晚期融合

先把 prior 变成相对均匀先验的 logit 偏置，可概括为：

delta_prior = transform(prior_vec) - neutral_bias

最终：

logits_fused = logits_main_attn + g_prior × delta_prior

g_prior 由质量、hard_ok、anchor-prior 一致性和上限共同决定。force_zero 或非有限保护可让偏置严格为零。

因此 prior 是残差修正，不是与主干 logits 固定比例平均。

## 10. 训练目标

twostage/train.py 的总损失可概括为：

L = L_fused + λ_anchor L_anchor + λ_attn L_attn

主线常见：

- λ_anchor=0.7；
- λ_attn=0.05 或历史代码中的其他值；
- label_smoothing=0.02。

即使 attention 关闭，代码仍保留三个逻辑输出以统一报告；实际权重和模式必须以 final_report.json 为准。

## 11. 优化、调度和稳定性

支持：

- AdamW；
- 自动/显式学习率；
- StepLR 或 MultiStepLR；
- AMP；
- gradient clipping；
- nonfinite_policy=skip/stop；
- early stopping；
- 多训练池切换；
- Pair-focused WeightedRandomSampler。

nonfinite=skip 能保持长训练继续，但会改变实际更新批次数。报告和日志应保留跳过计数，不能静默忽略。

## 12. No-Harm 推理模式

每轮评估 fused 和 anchor：

- 如果 fused 在 selection split 上更好，选择 fused；
- 如果先验造成退化，选择 anchor；
- fused_prefer 可在近似持平时偏向 fused；
- best_mode_policy 控制最终模式策略。

检查点内保存 best_infer_mode。eval.py 的 inference_mode=auto 会读取该字段。

## 13. 检查点选择

train.py 支持：

### mini_loss

按 testing_loader_mini loss。冻结的 current-best 脚本使用此模式。

### joint

对 valid 和 testing_loader_mini 做加权：

score = w_valid × valid_loss + w_mini × mini_loss

可再用 targetmini_soft_guard 约束 targetmini 的 loss/accuracy 退化。

### 风险

无论 mini_loss 还是 joint，目标域 mini 都参与选择；soft guard 还显式看 targetmini。它们适合工程迭代，不等价于严格盲测。

## 14. 多训练池

train_pool_count 个窗口池由 Stage 1 预先生成。训练按：

- pool_warmup_epochs；
- pool_cycle_epochs；

决定当前 epoch 使用哪个池。这样保持先验缓存与窗口对应，同时增加训练样本多样性。

## 15. 易混淆类对采样

pair sampler 面向：

- 无向类对 2-9、3-4、7-10；
- 有向类对 11→7、11→8。

它可根据：

- prior margin；
- 模型 margin；
- auto 选择；

识别难样本，再用 base_boost/hard_boost 提高采样权重，并由 weight_cap 限制。

run_e1_pair_sampler_guarded.sh 只改变该采样策略，随后要求：

- valid accuracy 不低于阈值；
- valid loss 不高于阈值；
- best_infer_mode 保持 fused；
- testing/target 的 active mode 保持 fused。

这是受保护的单因素实验，不是默认主线。

## 16. eval.py

独立评估流程：

1. 按命令行重建 TwoStageFusionModel；
2. 严格加载 model_state_dict；
3. auto/fused/anchor 决定活动模式；
4. 在 valid、testing_loader、targetmini 上同时计算 fused/anchor/attn；
5. 活动模式生成混淆矩阵；
6. 输出 *_eval_report.json。

风险：模型结构和门控参数来自命令行，不完全从 checkpoint 自描述恢复。评估时必须使用训练时相同参数，否则可能加载失败或语义不一致。

## 17. 自动训练后分析

postrun_auto_analysis.py：

- 找最新 final_report、best checkpoint 和最后 checkpoint；
- 重新评估三个 split；
- 生成原始/平滑损失曲线；
- 生成混淆矩阵、归一化矩阵和差分矩阵；
- 汇总 per-class precision/recall/F1；
- 提取 top-k 易混淆项与重点类对；
- 与 Baseline 参考和 0411 稳定参考比较；
- 执行 regression guard；
- 复制日志、审计、报告；
- 生成 summary.txt 和结构化 JSON。

run_postrun_auto.sh 可等待训练进程结束，再执行分析并打包 tar.gz。

## 18. 运行脚本的角色

| 脚本 | 角色 |
|---|---|
| run.sh | 通用 Stage1→Stage2→eval 入口，参数来自环境变量 |
| run_current_best_mainline.sh | 名义上的当前最佳编排脚本；构建 8 池、mini_loss、无 attention，但当前内容已与 0419 报告漂移 |
| run_e1_pair_sampler_guarded.sh | 以一组主线参数为底座启用 pair sampler，并做回归门；需另核对底座是否等同目标 best |
| run_stage13_plan.sh | 固定 Stage1 C 配置、数据行数指纹、Stage1 门和训练后回归门 |
| run_postrun_auto.sh | 等待并运行训练后分析 |

## 19. 当前保存的最佳结果

TSF_..._0419_04-09_final_report.json：

| Split | Accuracy | Loss |
|---|---:|---:|
| valid | 99.04% | 0.02477 |
| testing_loader | 84.47% | 1.09217 |
| targetmini | 92.18% | 0.22036 |

附带事实：

- best epoch：内部索引/显示逻辑需看报告字段，报告保存 best_epoch=98；
- best_infer_mode=fused；
- use_attention=false；
- 当前最佳说明文档和报告把它归为 Stage 1 prior + RCVG/no-harm + Block-MS 主线；
- gate_config 明确记录 enable_rcvg=true、cutoff=0.70、temp=0.12、max_suppress=0.08、min_keep=0.92；
- CURRENT_BEST.md 记录 batch_size=32、复用既有 priors、TRAIN_ROUNDS=1、VALID_ROUNDS=1、PRIOR_TUNE_USE_TESTING_LOADER=0。

### 19.1 同名脚本与最佳报告的漂移

run_current_best_mainline.sh 当前设置：

- BATCH_SIZE=24；
- FORCE_BUILD_PRIORS=1；
- TRAIN_ROUNDS=2；
- VALID_ROUNDS=2；
- PRIOR_TUNE_USE_TESTING_LOADER=1；
- 未设置 ENABLE_RCVG，因此继承 run.sh 默认 0。

所以它不是 0419_04-09 的精确复现脚本。要重现该结果，至少需要原始日志、0419 final_report、对应 Stage 1 prior/cache 身份和完整环境版本；不应依据脚本名称推断配置。

该结果是当前工程参考，不自动满足严格论文独立性。
