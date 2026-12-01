# 06 Chapter 3 论文实验管线

## 1. 研究问题

Chapter 3 只回答一个问题：

> 在其余条件完全相同的情况下，把单尺度大核卷积替换为逐 Block 的 9/21/51 多尺度卷积，是否能稳定提高雷达脉冲分选性能，并保持可接受的推理成本？

它不回答 Stage 1、先验融合、RCVG 或注意力是否有效。那些属于 twostage/论文后续章节。

## 2. 成对模型

### M0：baseline

- variant=baseline；
- 每个 Block 使用大核 51 + 小核 5；
- 无多尺度 branch_logits。

### M1：block_ms

- variant=block_ms；
- 每个 Block 使用 9、21、51 三个分支；
- 51 分支含小核 5；
- 每个 Block 独立 softmax 融合；
- 推理前合并为等价 51 depthwise 卷积。

允许差异只有：

- variant；
- model.variant；
- model.multiscale_kernels；
- model.fusion。

run_pair.py 会展开两份 experiment_config，发现其他字段不同就失败。

## 3. 隔离边界

chapter3/data.py 复用：

- baseline/mix_data_pos_all.py；
- baseline/my_datastes.py。

chapter3/model.py 独立实现并通过测试验证：

- baseline variant 与归档单尺度 ModernTCN 权重键、初始值和输出完全一致；
- block_ms 与冻结 twostage 主干完全一致。

明确不导入：

- twostage Stage 1 prior；
- RCVG；
- attention；
- late fusion；
- pair sampler。

## 4. 模型实现

Chapter3ModernTCN 输入 [B,1024,5,128]。

单个 Block：

1. [B,5,128,L] → [B,640,L]；
2. depthwise 时间卷积；
3. BatchNorm；
4. 变量内 FFN；
5. 跨变量 FFN；
6. 残差。

24 Block 后：

[B,5,128,L] → [B,L,640] → Linear(640,12) → [B,L,12]。

block_ms 的多尺度融合：

w = softmax(branch_logits)

y = w9 Conv9(x) + w21 Conv21(x) + w51 Conv51+5(x)

结构重参数化把所有 BN、小核和加权多尺度 kernel 合并为一个 51 核。

## 5. 固定正式配置

run_pair.py 固定：

- seed=3407；
- batch_size=32；
- learning_rate=0.00256；
- max_epochs=100；
- MultiStepLR milestones=45,75；
- gamma=0.5；
- generation_jobs=1；
- benchmark_repeats=50；
- 两个模型使用相同数据配置。

generation_jobs 固定为 1，是为了确保随机窗口生成顺序一致。DataLoader worker 可以增加，因为每个 worker 有显式 seed。

## 6. 数据与选择协议

每轮：

1. 用 seed+epoch 动态生成训练窗口；
2. WVEmb + hard=0.80 随机掩码；
3. 逐脉冲交叉熵训练；
4. 评估 valid；
5. 评估 testing_loader_mini；
6. 以 testing_loader_mini loss 选择 best.pth；
7. 训练结束后才评 targetmini 和 full testing_loader。

targetmini 不参与 Chapter 3 检查点选择，这是相对 twostage 更干净的边界。但 testing_loader_mini 仍来自目标域验证场景，所以论文中应准确称为“目标域开发/选择子集”，不要称为完全未见测试集。

## 7. 四层身份锁

### 7.1 source_lock.json

保护：

- baseline/ModernTCN.py；
- baseline/tcn_pos_all.py；
- baseline/my_datastes.py；
- baseline/mix_data_pos_all.py；
- twostage/model.py；
- twostage/train.py；
- twostage/eval.py；
- twostage/config.py；
- twostage/run.sh。

同时记录历史归档 Baseline 的 commit、路径和 Git blob。

### 7.2 release_lock.json

保护 chapter3 的 21 个发布文件，包括源码、README、Shell 和测试。哈希对 CRLF/LF 归一化，避免 Windows→Linux 只因换行变化误报。

### 7.3 数据身份

release lock 锁定 15 个 TXT 的：

- relative_path；
- size_bytes；
- full-content SHA256；
- 聚合 fingerprint。

### 7.4 运行身份

checkpoint/report 保存：

- experiment_config；
- experiment_config_hash；
- data_fingerprint；
- source_lock_sha256；
- release_lock_sha256；
- chapter3_code_fingerprint；
- project_git_commit。

恢复和重评估时逐项验证。

## 8. 输入一致性追踪

为了证明 M0/M1 不只是“同一个 seed”，系统记录：

- 每轮原始 inputs/targets 的全量 SHA256；
- WVEmb+mask 后每个批次所有样本首尾脉冲的哈希；
- 批次数；
- 顺序聚合哈希。

run_pair.py 比较 baseline 和 block_ms 的整个 training_data_fingerprints 列表。任何一轮不一致都拒绝生成有效成对结论。

## 9. 训练与检查点事务

### best.pth

只在 testing_loader_mini loss 改善时产生。先写 best.pending.pth，再原子替换为 best.pth。

### last.pth

每个完整 epoch 后原子替换，包含：

- 模型；
- optimizer；
- scheduler；
- AMP scaler；
- history；
- best loss/epoch；
- 全部身份指纹；
- 累积训练时间；
- GPU 峰值；
- resume_count。

### 恢复

resume 时要求：

- run id/variant 目录存在；
- final_report 尚不存在；
- experiment_config 完全一致；
- 模型配置一致；
- 数据、源锁、发布锁、代码指纹一致；
- history epoch 连续；
- best checkpoint 已提交或可从 pending 恢复。

中断发生在 epoch 中间时，该 epoch 重跑；已完成 epoch 不重跑。

## 10. 训练稳定性

engine.py 在每个 batch：

- 检查输入有限；
- 检查 logits 有限；
- 检查 loss 有限；
- 反向后检查所有梯度有限；
- AMP 仅在 CUDA 且启用时使用。

与 twostage 的 skip 策略不同，chapter3 遇到非有限值直接失败，更适合论文证据链。

## 11. 指标

每个 split 输出：

- loss；
- accuracy；
- macro-F1；
- weighted-F1；
- pulse_count；
- window_count；
- 12 类 precision/recall/F1/support；
- 归一化混淆矩阵。

复杂度输出：

- 训练时可训练参数量；
- checkpoint 大小；
- 训练耗时；
- GPU 峰值；
- 重参数化前/后参数量；
- 重参数化前/后 latency；
- 输出最大绝对误差。

## 12. 成对接受门槛

Block-MS 必须同时满足：

- targetmini accuracy 提升；
- full testing accuracy 提升；
- full testing accuracy 至少提升 1 个百分点；
- targetmini macro-F1 提升；
- full testing macro-F1 提升；
- valid accuracy 下降不超过 0.5 个百分点；
- 重参数化后 latency 增幅不超过 10%。

并且：

- 不是 smoke；
- 两模型输入指纹完全相同；
- 配置差异仅在允许字段；
- 所有锁通过。

最终才会：

chapter3_claim_allowed=true。

## 13. preflight.py

服务器正式运行前检查：

- release lock；
- source lock；
- 15 个数据完整哈希；
- Python 依赖版本；
- CUDA 可用性和设备；
- baseline/block_ms 完整 24 Block 模型；
- [1,1024,5,128] → [1,1024,12]；
- 输出有限；
- structural reparameterization 误差 ≤ 1e-5；
- 参数量与前向时间。

skip-full-forward 只适合快速诊断，不是正式开跑前推荐方式。

## 14. 测试套件

| 测试文件 | 验证内容 |
|---|---|
| test_isolation.py | 源锁、发布锁、15 文件数据身份、Chapter 4 不反向导入 Chapter 3、换行可移植 |
| test_model_contract.py | M0/M1 与受保护实现等价、多尺度梯度、非法 kernel 拒绝、重参数化、checkpoint round-trip |
| test_training_smoke.py | 完整文件哈希、WVEmb adapter、全量/采样哈希、每批轨迹、两个模型一步训练评估 |
| test_resume.py | 恢复身份、原子替换、pending best 恢复 |
| test_reporting.py | 训练曲线、分支权重、成对图可生成 |

## 15. 服务器流程

chapter3/run_server.sh：

1. 校验 RESUME/SMOKE；
2. 建立/追加服务器日志；
3. 运行 preflight；
4. 运行全部 unittest；
5. 运行 run_pair；
6. 输出 pair_report 路径。

正式运行：

~~~bash
DATA_ROOT="$PWD" DEVICE=cuda:0 NUM_WORKERS=4 \
  bash chapter3/run_server.sh
~~~

恢复：

~~~bash
RUN_ID=<原run-id> DATA_ROOT="$PWD" DEVICE=cuda:0 NUM_WORKERS=4 \
  RESUME=1 bash chapter3/run_server.sh
~~~

SMOKE 必须保持 0 才可能形成正式结论。

## 16. 结果收集

collect_results.py 打包轻量证据：

- pair_report.json；
- pair_comparison.png；
- 两模型 final_report/history/config/data manifest/source lock snapshot；
- 训练曲线、混淆矩阵；
- Block-MS 分支权重；
- release_lock；
- 可选 server log 和 preflight report；
- bundle_manifest.json 记录每个文件大小与 SHA256。

best.pth 不进入轻量 zip，需保留在服务器供后续重评。

## 17. 当前状态

当前 chapter3/artifacts/runs 下所有可见 pair_report 都是：

- smoke=true；
- official_claim_eligible=false；
- chapter3_claim_allowed=false；
- status=not_eligible_smoke。

因此已证明：

- 实现能运行；
- 完整 Shell 流程能运行；
- 锁、输入追踪、恢复和报告链能工作。

尚未证明：

- 正式 100 轮 Block-MS 达到预声明性能门槛；
- Chapter 3 可以声称独立优于 Baseline。
