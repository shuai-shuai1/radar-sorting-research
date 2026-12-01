# ============================================================================
# 注释副本：baseline/layers/Transformer_EncDec.py
# 模块定位：Transformer Encoder/Decoder/ConvLayer
# 状态标记：实验分支
# 核心职责：Transformer Encoder/Decoder/ConvLayer
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：上游 baseline 演化代码；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------
# 【ClassDef：ConvLayer】类 ConvLayer：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class ConvLayer(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：c_in。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, c_in):
        super(ConvLayer, self).__init__()
        self.downConv = nn.Conv1d(in_channels=c_in,
                                  out_channels=c_in,
                                  kernel_size=3,
                                  padding=2,
                                  padding_mode='circular')
        self.norm = nn.BatchNorm1d(c_in)
        self.activation = nn.ELU()
        self.maxPool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x):
        x = self.downConv(x.permute(0, 2, 1))
        x = self.norm(x)
        x = self.activation(x)
        x = self.maxPool(x)
        x = x.transpose(1, 2)
        return x


# ------------------------------------------------------------------
# 【ClassDef：EncoderLayer】类 EncoderLayer：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class EncoderLayer(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：attention, d_model, d_ff, dropout, activation。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x, attn_mask, tau, delta。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x, attn_mask=None, tau=None, delta=None):
        new_x, attn = self.attention(
            x, x, x,
            attn_mask=attn_mask,
            tau=tau, delta=delta
        )
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y), attn


# ------------------------------------------------------------------
# 【ClassDef：Encoder】类 Encoder：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class Encoder(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：attn_layers, conv_layers, norm_layer。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x, attn_mask, tau, delta。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x, attn_mask=None, tau=None, delta=None):
        # x [B, L, D]
        attns = []
        if self.conv_layers is not None:
            for i, (attn_layer, conv_layer) in enumerate(zip(self.attn_layers, self.conv_layers)):
                delta = delta if i == 0 else None
                x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x, tau=tau, delta=None)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns


# ------------------------------------------------------------------
# 【ClassDef：DecoderLayer】类 DecoderLayer：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class DecoderLayer(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：self_attention, cross_attention, d_model, d_ff, dropout, activation。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, self_attention, cross_attention, d_model, d_ff=None,
                 dropout=0.1, activation="relu"):
        super(DecoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x, cross, x_mask, cross_mask, tau, delta。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        x = x + self.dropout(self.self_attention(
            x, x, x,
            attn_mask=x_mask,
            tau=tau, delta=None
        )[0])
        x = self.norm1(x)

        x = x + self.dropout(self.cross_attention(
            x, cross, cross,
            attn_mask=cross_mask,
            tau=tau, delta=delta
        )[0])

        y = x = self.norm2(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


# ------------------------------------------------------------------
# 【ClassDef：Decoder】类 Decoder：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class Decoder(nn.Module):
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：layers, norm_layer, projection。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, layers, norm_layer=None, projection=None):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x, cross, x_mask, cross_mask, tau, delta。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x, cross, x_mask=None, cross_mask=None, tau=None, delta=None):
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask, tau=tau, delta=delta)

        if self.norm is not None:
            x = self.norm(x)

        if self.projection is not None:
            x = self.projection(x)
        return x
