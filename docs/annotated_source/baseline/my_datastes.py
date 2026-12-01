# ============================================================================
# 注释副本：baseline/my_datastes.py
# 模块定位：WVEmb 数据适配与随机掩码
# 状态标记：活跃依赖
# 核心职责：当前 WVEmb、随机值掩码、learnable embedding 数据集适配
# 技术路径：窗口特征 -> 离散索引/连续值嵌入表示 -> 模型输入与标签
# 输入/输出：Dataset 在取样阶段产生训练输入；随机增强只应在训练模式启用。
# 来源说明：上游 baseline 演化代码；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

import torch
import torch.utils.data as Data
import numpy as np


# ------------------------------------------------------------------
# 【ClassDef：MyDataSet】自定义数据集函数。
# 继承：Data.Dataset。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class MyDataSet(Data.Dataset):
    """自定义数据集函数"""

    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：inputs, targets, hard, pos_d, if_emb, f_mask。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, inputs, targets, hard=None, pos_d=128, if_emb=True, f_mask=lambda x: torch.rand_like(x) * 2 - 1):
        super(MyDataSet, self).__init__()
        self.inputs = inputs
        self.targets = targets
        
        if not if_emb:
            return
        
        self.d_model = pos_d
        self.d_step = 8
        # mod_max = 65536 = 2**N 因为满足 2 ** (N*d_step/d_model) == 2
        mod_max = 65536
        # div_term
        # self.div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)).to(device)
        # self.div_term = (1. / (65536 ** (torch.arange(0, d_model, 2) / d_model))).to(device)
        self.div_term = (
            1. / (mod_max ** (torch.arange(0, self.d_model, self.d_step) / self.d_model)))
        # mod_d = lambda d: mod_max ** (np.floor(d/d_step)*d_step / d_model)
        # 根据 mod 查维度，上界 <
        self.d_mod = lambda m: np.floor(
            self.d_step * np.log2(m)).astype(np.int64) + 1
        self.hard = hard

        # def f_mask(x): return torch.mean(x, axis=0)
        # f_mask = lambda x: torch.rand_like(x) * 2 - 1
        # f_mask = lambda x: torch.zeros_like(x)
        self.f_mask = f_mask
        
    # ------------------------------------------------------------------
    # 【FunctionDef：__len__】函数 __len__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __len__(self):
        return self.inputs.shape[0]

    # ------------------------------------------------------------------
    # 【FunctionDef：__getitem__】函数 __getitem__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：idx。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __getitem__(self, idx):
        
        if not hasattr(self, 'd_model'):
            inputs = self.inputs[idx]
            # 除第一个维度，每一个维度正则化
            inputs = (inputs - inputs.mean(axis=0)) / inputs.std(axis=0)
            inputs[:, 0] = ( self.inputs[idx][:, 0] / 5e5  - 0.0002) / 0.0005
            # inputs = self.inputs[idx] / 65536 # old use
            # inputs = self.inputs[idx]
            # # !!! input[:, 0] = label
            # inputs[:, 0] = self.targets[idx][:, 0]
            return inputs, self.targets[idx]

        # * POS [1024, 5] -> [1024, 5, 128]
        positions: torch.FloatTensor = self.inputs[idx]  # [1024, 5]
        win_size, input_channels = positions.size()
        pe = torch.zeros(win_size, input_channels, self.d_model)

        positions = positions.unsqueeze(-1)  # [1024, 5, 1]

        # pe[:, :, 0::2] = torch.sin(positions * self.div_term * torch.pi)
        # pe[:, :, 1::2] = torch.cos(positions * self.div_term * torch.pi)

        for i in range(self.d_step):
            pe[:, :, i::self.d_step] = (
                positions * self.div_term + 1 / self.d_step * i) % 1 * 2 - 1
            # # linearV
            # pe[:, :, i::self.d_step] = torch.absolute((positions * self.div_term + 1 / self.d_step * i) % 1 - 0.5) * 2 - 1

        if self.hard:

            if np.random.rand() < 1 * self.hard:
                # 1 RF mimax in 5 ~ 28
                mask_d_min = np.random.randint(self.d_mod(5), self.d_mod(60))
                pe[:, 1, mask_d_min:] = self.f_mask(pe[:, 1, mask_d_min:])

            if np.random.rand() < 1 * self.hard:
                # 2 PW * 10 mimax in 6 ~ 50
                mask_d_min = np.random.randint(self.d_mod(6), self.d_mod(100))
                pe[:, 2, mask_d_min:] = self.f_mask(pe[:, 2, mask_d_min:])

            if np.random.rand() < 0.1 * self.hard:
                # 3 RF ?
                pe[:, 3, :] = self.f_mask(pe[:, 3, :])

            if np.random.rand() < 0.5 * self.hard:
                # 4 DOA mimax in 6 ~ 7
                mask_d_min = np.random.randint(self.d_mod(6), self.d_mod(14))
                pe[:, 4, mask_d_min:] = self.f_mask(pe[:, 4, mask_d_min:])

        return pe, self.targets[idx]


# ------------------------------------------------------------------
# 【ClassDef：MyDataSet_woEmb】自定义数据集函数。
# 继承：MyDataSet。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class MyDataSet_woEmb(MyDataSet):
    """自定义数据集函数"""

    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：inputs, targets, hard, pos_d, f_mask。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, inputs, targets, hard=None, pos_d=128, f_mask=None):
        super(MyDataSet_woEmb, self).__init__(inputs, targets, hard, pos_d, False)