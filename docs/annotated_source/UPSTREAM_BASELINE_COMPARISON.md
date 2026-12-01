# 上游 baseline 来源与本地演化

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
