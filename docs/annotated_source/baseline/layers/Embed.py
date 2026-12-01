# ============================================================================
# 注释副本：baseline/layers/Embed.py
# 模块定位：Token/Position/Temporal/Data/Inverted embedding
# 状态标记：实验分支
# 核心职责：Token/Position/Temporal/Data/Inverted embedding
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：上游 baseline 演化代码；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

import torch
import torch.nn as nn
import math


# ------------------------------------------------------------------
# 【ClassDef：PositionalEmbedding】类 PositionalEmbedding：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class PositionalEmbedding(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：d_model, max_len。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x):
        return self.pe[:, :x.size(1)]


# ------------------------------------------------------------------
# 【ClassDef：TokenEmbedding】类 TokenEmbedding：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class TokenEmbedding(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：c_in, d_model。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        # self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
        #                            kernel_size=3, padding=padding, padding_mode='circular', bias=False)
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model, kernel_size=1)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu')

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


# ------------------------------------------------------------------
# 【ClassDef：FixedEmbedding】类 FixedEmbedding：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class FixedEmbedding(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：c_in, d_model。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x):
        return self.emb(x).detach()


# ------------------------------------------------------------------
# 【ClassDef：TemporalEmbedding】类 TemporalEmbedding：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class TemporalEmbedding(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：d_model, embed_type, freq。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        super(TemporalEmbedding, self).__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x):
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(
            self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


# ------------------------------------------------------------------
# 【ClassDef：TimeFeatureEmbedding】类 TimeFeatureEmbedding：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class TimeFeatureEmbedding(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：d_model, embed_type, freq。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        super(TimeFeatureEmbedding, self).__init__()

        freq_map = {'h': 4, 't': 5, 's': 6,
                    'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x):
        return self.embed(x)


# ------------------------------------------------------------------
# 【ClassDef：DataEmbedding】类 DataEmbedding：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class DataEmbedding(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：c_in, d_model, embed_type, freq, dropout。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type,
                                                    freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(
            d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x, x_mark。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x) + self.position_embedding(x)
        else:
            x = self.value_embedding(
                x) + self.temporal_embedding(x_mark) + self.position_embedding(x)
        return self.dropout(x)


# ------------------------------------------------------------------
# 【ClassDef：DataEmbedding_inverted】类 DataEmbedding_inverted：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class DataEmbedding_inverted(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：c_in, d_model, embed_type, freq, dropout。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x, x_mark。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        # x: [Batch Variate Time]
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            # the potential to take covariates (e.g. timestamps) as tokens
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1)) 
        # x: [Batch Variate d_model]
        return self.dropout(x)

