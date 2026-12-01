# ============================================================================
# 注释副本：baseline/utils/tools.py
# 模块定位：EarlyStopping、学习率调整、StandardScaler、可视化
# 状态标记：通用模板
# 核心职责：EarlyStopping、学习率调整、StandardScaler、可视化
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：上游 baseline 演化代码；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

import os

import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
import math

plt.switch_backend('agg')


# ------------------------------------------------------------------
# 【FunctionDef：adjust_learning_rate】函数 adjust_learning_rate：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：optimizer, epoch, args。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def adjust_learning_rate(optimizer, epoch, args):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == "cosine":
        lr_adjust = {epoch: args.learning_rate /2 * (1 + math.cos(epoch / args.train_epochs * math.pi))}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))


# ------------------------------------------------------------------
# 【ClassDef：EarlyStopping】类 EarlyStopping：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：无显式父类。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class EarlyStopping:
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：patience, verbose, delta。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    # ------------------------------------------------------------------
    # 【FunctionDef：__call__】函数 __call__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：val_loss, model, path。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    # ------------------------------------------------------------------
    # 【FunctionDef：save_checkpoint】将结果持久化到指定位置。
    # 参数：val_loss, model, path。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss


# ------------------------------------------------------------------
# 【ClassDef：dotdict】dot.notation access to dictionary attributes。
# 继承：dict。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


# ------------------------------------------------------------------
# 【ClassDef：StandardScaler】类 StandardScaler：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：无显式父类。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class StandardScaler():
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：mean, std。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    # ------------------------------------------------------------------
    # 【FunctionDef：transform】函数 transform：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：data。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def transform(self, data):
        return (data - self.mean) / self.std

    # ------------------------------------------------------------------
    # 【FunctionDef：inverse_transform】函数 inverse_transform：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：data。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def inverse_transform(self, data):
        return (data * self.std) + self.mean


# ------------------------------------------------------------------
# 【FunctionDef：visual】Results visualization。
# 参数：true, preds, name。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def visual(true, preds=None, name='./pic/test.pdf'):
    """
    Results visualization
    """
    plt.figure()
    plt.plot(true, label='GroundTruth', linewidth=2)
    if preds is not None:
        plt.plot(preds, label='Prediction', linewidth=2)
    plt.legend()
    # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
    plt.savefig(name, bbox_inches='tight')


# ------------------------------------------------------------------
# 【FunctionDef：adjustment】函数 adjustment：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：gt, pred。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def adjustment(gt, pred):
    anomaly_state = False
    for i in range(len(gt)):
        if gt[i] == 1 and pred[i] == 1 and not anomaly_state:
            anomaly_state = True
            for j in range(i, 0, -1):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
            for j in range(i, len(gt)):
                if gt[j] == 0:
                    break
                else:
                    if pred[j] == 0:
                        pred[j] = 1
        elif gt[i] == 0:
            anomaly_state = False
        if anomaly_state:
            pred[i] = 1
    return gt, pred


# ------------------------------------------------------------------
# 【FunctionDef：cal_accuracy】函数 cal_accuracy：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：y_pred, y_true。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def cal_accuracy(y_pred, y_true):
    return np.mean(y_pred == y_true)