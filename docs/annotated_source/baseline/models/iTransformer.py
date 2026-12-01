# ============================================================================
# 注释副本：baseline/models/iTransformer.py
# 模块定位：inverted token/变量组织的 Transformer 实验模型
# 状态标记：实验分支
# 核心职责：inverted token/变量组织的 Transformer 实验模型
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：上游 baseline 演化代码；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
import numpy as np
from einops import rearrange

# ------------------------------------------------------------------
# 【ClassDef：Configs】类 Configs：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：无显式父类。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class Configs():
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self):
        self.task_name = "token_classification"
        self.pred_len = None
        self.seq_len = 1024
        self.output_attention = False
        self.enc_in = 5
        self.d_model = 2048
        self.embed = 'fixed' # 不用
        self.freq = 'h' # 不用
        # self.use_norm = False
        self.dropout = 0.
        self.n_heads = 4
        self.e_layers = 16
        self.d_ff = self.d_model
        self.activation = 'relu'
        self.num_class = 12
        
        
# ------------------------------------------------------------------
# 【ClassDef：Model】Paper link: https://arxiv.org/abs/2310.06625。
# 继承：nn.Module。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class Model(nn.Module):
    """
    Paper link: https://arxiv.org/abs/2310.06625
    """

    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：configs, wide_value_emb。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, configs=None, wide_value_emb = False):
        super(Model, self).__init__()
        if configs is None:
            configs = Configs()
        self.wide_value_emb = wide_value_emb
        
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        
        if not self.wide_value_emb:            
            # Embedding
            self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                        configs.dropout)
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        # Decoder
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)
        if self.task_name == 'imputation':
            self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)
        if self.task_name == 'anomaly_detection':
            self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)
        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(configs.d_model * configs.enc_in, configs.num_class)
        if self.task_name == 'token_classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)

    # ------------------------------------------------------------------
    # 【FunctionDef：forecast】函数 forecast：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：x_enc, x_mark_enc, x_dec, x_mark_dec。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, _, N = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    # ------------------------------------------------------------------
    # 【FunctionDef：imputation】函数 imputation：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：x_enc, x_mark_enc, x_dec, x_mark_dec, mask。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, L, N = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        return dec_out

    # ------------------------------------------------------------------
    # 【FunctionDef：anomaly_detection】函数 anomaly_detection：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：x_enc。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def anomaly_detection(self, x_enc):
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        _, L, N = x_enc.shape

        # Embedding
        enc_out = self.enc_embedding(x_enc, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :N]
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, L, 1))
        return dec_out

    # ------------------------------------------------------------------
    # 【FunctionDef：classification】函数 classification：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：x_enc, x_mark_enc。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def classification(self, x_enc, x_mark_enc):
        # Embedding
        enc_out = self.enc_embedding(x_enc, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        # Output
        output = self.act(enc_out)  # the output transformer encoder/decoder embeddings don't include non-linearity
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)  # (batch_size, c_in * d_model)
        output = self.projection(output)  # (batch_size, num_classes)
        return output

    # ------------------------------------------------------------------
    # 【FunctionDef：token_classification】函数 token_classification：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：x_enc。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def token_classification(self, x_enc):
        if self.wide_value_emb:
            # x: [B, L=1024, M=5, pos_D=128] ->
            enc_out = rearrange(x_enc, 'b l m d -> b l (m d)')
        else:
            # Embedding
            # print(x_enc.shape)
            
            enc_out = self.enc_embedding(x_enc, None)
            print(enc_out.shape)
            
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        # Output
        output = self.act(enc_out)
        output = self.dropout(output)
        output = self.projection(output).permute(0, 2, 1)  # (batch_size, seq_len, num_classes)
        print(output.shape)
        return output


    # ------------------------------------------------------------------
    # 【FunctionDef：forward】执行核心前向计算，张量形状以所在模块的数据契约为准。
    # 参数：x_enc, x_mark_enc, x_dec, x_mark_dec, mask。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        if self.task_name == 'imputation':
            dec_out = self.imputation(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
            return dec_out  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, x_mark_enc)
            return dec_out  # [B, N]
        if self.task_name == 'token_classification':
            dec_out = self.token_classification(x_enc)
            return dec_out  # [B, L, N]
        return None

if __name__ == '__main__':
    from time import time
    # from models.TimesNet import Model, Configs
    # from models.Transformer import Model, Configs
    

    # 对应的参数含义为 M, L, T, 4 个序列特征，96 原输入长度 96，预测输出长度为 192
    # input = torch.rand(10, 1024, 5, 128).cuda()
    # model = Model(wide_value_emb=True).cuda()
    
    input = torch.rand(10, 1024, 5).cuda()
    # 【关键步骤】模型构造：从此处开始，结构开关必须与后续检查点严格匹配。
    model = Model(wide_value_emb=False).cuda()
    
    print("模型参数量：", sum(p.numel() for p in model.parameters() if p.requires_grad))
    

    start = time()
    pred_series = model(input)
    end = time()
    print(pred_series.shape, f"time {end - start}")
    # print(model)
