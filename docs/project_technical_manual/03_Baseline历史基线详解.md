# 03 Baseline 历史基线详解

## 1. 定位

baseline 是项目的源头代码，保留了竞赛训练入口、数据增强、WVEmb、ModernTCN 主干、备选时序模型和若干通用工具。它的价值有两类：

- 算法继承：twostage 和 chapter3 都复用了它的数据生成与 WVEmb；
- 历史追溯：可以解释当前方法从哪里演化而来。

它不是结构干净的“产品包”。主训练脚本采用顶层执行方式，存在实验开关、通配导入和目标域 mini 选择，因此应按历史基线理解。

## 2. 主调用链

~~~mermaid
flowchart TD
    A["tcn_pos_all.py"] --> B["解析命令行与固定随机种子"]
    B --> C["读取 12 个训练 TXT + 3 个验证 TXT"]
    C --> D["mix_data_pos_all.py<br/>动态增强、混合、切窗"]
    D --> E["my_datastes.py<br/>WVEmb + 随机值掩码"]
    E --> F{"model 参数"}
    F -->|"ModernTCN"| G["ModernTCN.py"]
    F -->|"Transformer"| H["models/Transformer.py"]
    F -->|"iTransformer"| I["models/iTransformer.py"]
    F -->|"TimesNet"| J["models/TimesNet.py"]
    G --> K["逐脉冲交叉熵训练"]
    H --> K
    I --> K
    J --> K
    K --> L["my_tools.py<br/>检查点、曲线、混淆矩阵"]
~~~

## 3. tcn_pos_all.py

### 3.1 主要参数

| 参数 | 作用 |
|---|---|
| cuda | GPU 编号 |
| num_layers | ModernTCN Block 数，常用 24 |
| batch_size | 批大小 |
| num_workers | DataLoader worker |
| ratio | FFN 扩展比 |
| ls / ss | 大核/小核，常用 51/5 |
| dropout | 分类头 dropout |
| hard | WVEmb 随机掩码强度 |
| data_regen_epoch | 重新生成训练窗口的周期 |
| max_epoch | 最大训练轮数 |
| data_root | 数据根目录参数 |
| learnable_emb | 使用可学习 stem 而不是 WVEmb |
| model | ModernTCN/Transformer/iTransformer/TimesNet |
| manual / pri / fmask | 手工特征、PRI 特征、掩码方式消融 |

### 3.2 初始化

脚本固定 NumPy、Python、PyTorch 随机种子，选择 CUDA/CPU，构造数据集和模型。WVEmb 路径输入 [B,L,5,128]；learnable_emb 路径输入 [B,L,5]。

### 3.3 训练

主配置使用：

- AdamW；
- 初始学习率约 0.004；
- StepLR；
- 逐脉冲 CrossEntropyLoss；
- AMP GradScaler；
- 非有限 loss/梯度检查；
- 周期性生成新的动态混合训练窗。

输出不是窗口类别，而是 [B,L,12]。

### 3.4 验证与检查点

脚本同时评估：

- 源域随机 valid；
- 目标域 testing_loader_mini；
- targetmini；
- full testing_loader。

历史代码使用 testing_loader_mini loss 选择最好检查点。这个做法适合竞赛调优，但目标域已参与模型选择，不能当成严格独立测试。

### 3.5 data_root 注意点

tcn_pos_all.py 会解析 data_root，但导入的历史 mix_data 脚本仍包含相对路径习惯。运行前必须确认当前工作目录和实际读到的文件，不能只看到参数被解析就认为数据根已完全解耦。

## 4. ModernTCN.py

### 4.1 ReparamLargeKernelConv

训练时包含：

- 大核 depthwise Conv1d + BN；
- 可选小核 depthwise Conv1d + BN；
- 两分支相加。

merge_kernel 会：

1. 把 BN 的缩放和平移折进卷积 kernel/bias；
2. 将小核居中补零到大核长度；
3. 大小核相加；
4. 替换为带 bias 的单个 Conv1d。

这保证训练多分支、推理单分支。

### 4.2 MultiScaleReparamLargeKernelConv

当前 baseline/ModernTCN.py 还包含 Block-MS 实现：

- 三个核 9、21、51；
- 每个 Block 有一组 branch_logits；
- softmax 后加权三个分支；
- 51 分支可再带小核 5；
- merge 时把三个等价 kernel 补到 51 并加权合并。

全局常量 USE_MULTISCALE_DW 控制 Block 使用单尺度还是多尺度。twostage 的 block_ms 主干导入的就是这个当前文件。

### 4.3 Block

输入 [B,5,128,L]：

1. reshape 为 [B,640,L]；
2. 640 组 depthwise 时间卷积；
3. reshape 为 [B×5,128,L] 后 BatchNorm；
4. 第一 FFN 用 groups=5，在每个物理变量内混合 embedding 维；
5. 交换变量/embedding 轴；
6. 第二 FFN 用 groups=128，在相同 embedding 维上混合 5 个物理量；
7. 恢复 [B,5,128,L] 并加残差。

### 4.4 ModernTCNnew

- stem=False：期望 WVEmb 输入 [B,L,5,128]；
- stem=True：期望原始输入 [B,L,5]，用 1×1 Conv 映射到 128 维；
- 24 个 Block 后得到 [B,L,640]；
- Dropout + Linear(640,12)；
- 输出 [B,L,12]。

### 4.5 潜在历史问题

- 文件中有 nn.Layernorm 拼写，但该路径当前未被主线调用；
- 通过全局变量切单/多尺度不利于实验身份追踪；
- chapter3 因此复制出显式 variant 配置，并用测试验证与受保护实现等价。

## 5. my_datastes.py 与 my_datastes_old.py

my_datastes.py 是当前 WVEmb 数据集实现：

- D=128；
- step=8；
- mod_max=65536；
- 对五个特征分别生成多周期表示；
- 可按 RF/PW/PA/DOA 的值尺度决定掩码起点；
- 返回 [L,5,128] 与逐脉冲标签。

my_datastes_old.py 是旧版本，掩码和原始值缩放方式不同，保留用于历史对照，不是当前主线依赖。

## 6. 四个数据混合脚本

### mix_data_pos_all.py

当前标准数据生成器。负责读 TXT、物理增强、多类拼接、按 TOA 排序和 1024 窗口切分。

### mix_data_pos_all_air.py

较轻或面向空中场景的增强变体。只有显式选择时才进入实验。

### mix_data_pos_all_manual.py

将 TOA/PRI、RF、PW、DOA 等做手工尺度化或取模，用于验证“人工特征归一化能否代替 WVEmb”的消融。

### mix_data_pos_all_PRI.py

把 PRI 放进特征而不是绝对 TOA，用于验证相邻间隔是否比时间位置更有效。

## 7. 备选模型

### models/Transformer.py

标准全注意力编码器。WVEmb 时把 5×128 展开为 token 特征；非 WVEmb 时用 DataEmbedding。最终仍输出逐位置 12 类。

### models/iTransformer.py

采用 inverted embedding 思路，让变量/token 的组织方式发生变化。文件中带调试 print，更接近实验草稿，不是稳定入口。

### models/TimesNet.py

通过 FFT 找主要周期，把 1D 序列变为 2D 周期块，再用 Inception 卷积处理。当前分类主路径可用于逐脉冲输出；文件还保留通用预测分支和未使用拼写问题。

### model_test.py

快速在 GPU 上构造随机输入、实例化 iTransformer、打印参数量与前向耗时。它不读取真实数据，也不验证准确率。

## 8. layers 目录

| 文件 | 作用 | 主路径状态 |
|---|---|---|
| Conv_Blocks.py | TimesNet 的 Inception 多核卷积 | TimesNet 使用 |
| Embed.py | 位置、时间、值和 inverted embedding | Transformer 系列使用 |
| SelfAttention_Family.py | Full/Prob/Flow/Flash/Reformer 注意力 | FullAttention 被使用，其余多为模板能力 |
| Transformer_EncDec.py | Encoder/Decoder/AttentionLayer 组合 | Transformer/iTransformer 使用 |
| RevIN.py | 可逆实例归一化 | 当前雷达主入口未用 |

## 9. utils 目录

这部分主要来自通用时序预测模板：

- ADFtest.py：平稳性检验；
- augmentation.py：抖动、缩放、置换、时间扭曲、DTW 引导增强；
- dtw.py / dtw_metric.py：动态时间规整；
- losses.py：MAPE/SMAPE/MASE 等损失；
- m4_summary.py：M4 预测数据集评估，依赖当前仓库不存在的 data_provider.m4；
- masking.py：Transformer 因果/概率注意力 mask；
- metrics.py：预测回归指标；
- print_args.py：打印实验参数；
- timefeatures.py：日历时间编码；
- tools.py：学习率、EarlyStopping、缩放器、可视化等通用工具。

它们大多不在雷达 ModernTCN 主调用链中，不能因为文件存在就认为功能已被当前实验使用。

## 10. Notebook

### myeval.ipynb

- 加载训练检查点；
- 绘制损失曲线；
- 执行 structural reparameterization；
- 在目标场景上评估与画混淆矩阵。

### mynoise_test.ipynb

- 比较不同 WVEmb mask；
- 比较 learnable embedding；
- 对特征值偏移和不同 SNR 噪声做鲁棒性实验。

Notebook 的执行状态、内核路径和单元格顺序不如脚本可控，应作为分析记录，不作为正式自动化入口。

## 11. Baseline 可复用与不可直接复用部分

可复用：

- mix_data_pos_all.py 的数据协议；
- my_datastes.py 的 WVEmb；
- ModernTCN Block 结构；
- structural reparameterization 思路；
- 逐脉冲指标与混淆矩阵。

不应原样用于严格论文结论：

- 目标域参与模型选择；
- 顶层脚本状态较多；
- 全局开关切模型结构；
- 历史实验代码与通用模板混杂；
- 运行配置和结果身份没有像 chapter3 那样被完整锁定。
