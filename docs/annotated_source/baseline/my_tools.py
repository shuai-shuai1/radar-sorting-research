# ============================================================================
# 注释副本：baseline/my_tools.py
# 模块定位：训练、评估和可视化工具
# 状态标记：活跃依赖
# 核心职责：固定随机种子、部分权重加载、训练曲线、混淆矩阵、准确率/F1、t-SNE 等
# 技术路径：随机性控制、部分权重加载、指标计算、曲线/混淆矩阵/t-SNE 输出
# 输入/输出：多数函数有文件写入副作用，调用方应显式提供保存目录。
# 来源说明：上游 baseline 演化代码；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple
import torch
# %matplotlib widget
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score


# ------------------------------------------------------------------
# 【FunctionDef：seed_everything】ref. torch.manual_seed(3407) is all you need。
# 参数：seed。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def seed_everything(seed: int = 3407):
    """ref. torch.manual_seed(3407) is all you need"""
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import os
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f'set all seed: {seed}')


# ------------------------------------------------------------------
# 【FunctionDef：TSNE_visualization】TSNE 可视化域间的分布。
# 参数：s_feature, s_labels, t_feature, t_labels, tag_len。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def TSNE_visualization(s_feature: np.ndarray, s_labels: np.ndarray, t_feature: np.ndarray, t_labels: np.ndarray, tag_len: int = 12):
    """TSNE 可视化域间的分布
    输入都是 2 维 numpy 数组，维度 1: 样本，维度 2: 特征
    s: 源域
    t: 目标域"""
    tsne = TSNE(n_components=2)

    # 拼接
    feature = np.concatenate((s_feature, t_feature), axis=0)

    # TSNE 降维
    feature = tsne.fit_transform(feature)
    cut = s_feature.shape[0]
    s_feature = feature[:cut, :]
    t_feature = feature[cut:, :]

    # 绘制 源域和目标域的散点图
    plt.figure()
    plt.scatter(feature[:cut, 0], feature[:cut, 1],
                c='r', label='源域', s=1, alpha=0.2)
    plt.scatter(feature[cut:, 0], feature[cut:, 1],
                c='b', label='目标域', s=1, alpha=0.2)
    plt.legend()
    plt.plot()

    # Plot the data points, 根据标签上色
    s_feature = feature[:cut, :]
    plt.figure()
    plt.scatter(feature[cut:, 0], feature[cut:, 1],
                c='gray', label='目标域', s=1, alpha=0.1)
    for i in range(0, tag_len):
        plt.scatter(s_feature[s_labels == i, 0],
                    s_feature[s_labels == i, 1], label=i+1, s=1, alpha=0.7)
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.title('源域 t-SNE Visualization')
    plt.legend()
    plt.show()

    # Plot the data points, 根据标签上色
    plt.figure()
    plt.scatter(feature[:cut, 0], feature[:cut, 1],
                c='gray', label='源域', s=1, alpha=0.1)
    for i in range(0, tag_len):
        plt.scatter(t_feature[t_labels == i, 0],
                    t_feature[t_labels == i, 1], label=i+1, s=1, alpha=0.7)
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.title('目标域 t-SNE Visualization')
    plt.legend()
    plt.show()


# ------------------------------------------------------------------
# 【FunctionDef：save_checkpoint】保存模型 checkpoint。
# 参数：epoch, loss_record, model, optimizer, path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def save_checkpoint(epoch, loss_record, model: torch.nn.Module, optimizer: torch.optim.Optimizer, path):
    """保存模型 checkpoint"""
    state = {
        'epoch': epoch,
        'loss_record': loss_record,
        'model': model,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }
    # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
    torch.save(state, path)


# ------------------------------------------------------------------
# 【FunctionDef：load_checkpoint】加载 checkpoint。
# 参数：model, path, optimizer, device。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def load_checkpoint(model, path, optimizer: torch.optim.Optimizer = None, device='cuda') -> Tuple[int, Dict[str, List[float]]]:
    """加载 checkpoint"""
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    state = torch.load(path, map_location=device)
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    model.load_state_dict(state['model_state_dict'])
    if optimizer is not None:
        # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
        optimizer.load_state_dict(state['optimizer_state_dict'])
    loss_record = state['loss_record']
    return state['epoch'], loss_record


# ------------------------------------------------------------------
# 【FunctionDef：accuracy】计算硬标签的准确率。
# 参数：predictions, targets。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def accuracy(predictions: np.ndarray, targets: np.ndarray):
    """计算硬标签的准确率"""
    return np.mean(predictions == targets)


# ------------------------------------------------------------------
# 【FunctionDef：acc_logit】计算 logits 的准确率。
# 参数：logits, targets。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def acc_logit(logits: torch.Tensor, targets: torch.Tensor):
    """计算 logits 的准确率"""
    predictions = np.argmax(
        logits.view(-1, 12).detach().cpu().numpy(), axis=1) + 1
    targets = np.argmax(
        targets.view(-1, 12).detach().cpu().numpy(), axis=1) + 1
    return accuracy(predictions, targets)


# ------------------------------------------------------------------
# 【FunctionDef：confusion_matrix】混淆矩阵。
# 参数：predictions, targets, plot_name, tag_len, average, if_save。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def confusion_matrix(predictions, targets, plot_name: str = None, tag_len: int = 12, average: str = 'weighted', if_save = True):
    """
    混淆矩阵
    """
    confusion_matrix = np.zeros((tag_len, tag_len))

    for target, prediction in zip(targets, predictions):
        confusion_matrix[target, prediction] += 1

    # 计算精确率、召回率、F1
    # 注：average='macro' 意味着每个类别的权重相同
    acc = accuracy_score(targets, predictions)
    precision = precision_score(targets, predictions, average=average)
    recall = recall_score(targets, predictions, average=average)
    f1 = f1_score(targets, predictions, average=average)
    log = f'Acc: {acc*100:.3f}, Pre: {precision*100:.3f}, Rec: {recall*100:.3f}, F1: {f1*100:.3f} [{average}]'
    print(plot_name)
    print(log)
    
    if plot_name:
        plt.figure()
        plt.imshow(confusion_matrix / np.maximum(1, np.sum(confusion_matrix, axis=1)[:, None]))
        # 同时在方格内显示数值
        for i in range(tag_len):
            for j in range(tag_len):
                plt.text(j, i, f'{confusion_matrix[i, j]:.0f}',
                         ha='center', va='center', color='blue')
        plt.title('confusion matrix')
        plt.xlabel('prediction')
        plt.ylabel('target')
        plt.colorbar()
        plt.title(f'{plot_name}\n{log}')
        if if_save:
            import os
            os.makedirs('saved_figs', exist_ok=True)
            plt.tight_layout()
            # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
            plt.savefig(f'saved_figs/{plot_name}.png')
        plt.close()

    return acc


# ------------------------------------------------------------------
# 【FunctionDef：plot_loss】生成可视化结果并保存或返回图形对象。
# 参数：loss_record, plot_name。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def plot_loss(loss_record: Dict[str, List[float]], plot_name: str):
    # ------------------------------------------------------------------
    # 【FunctionDef：finite_stat】函数 finite_stat：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：v, fn, default。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def finite_stat(v: List[float], fn, default=np.nan):
        arr = np.asarray(v, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size <= 0:
            return default
        return float(fn(arr))

    plt.figure()
    plt.plot(loss_record["train"], label="train", linestyle="-", marker=".", linewidth=1, alpha=0.6)
    plt.plot(loss_record["vaild"], label="vaild", linestyle="-", marker=".", linewidth=1, alpha=0.6)
    plt.plot(loss_record["test"], label="test", alpha=0.9)
    plt.plot(loss_record["acc"], label="acc", alpha=0.9)
    plt.grid()
    plt.ylim(0, 3)
    plt.legend()
    plt.xlabel('epoch')
    plt.ylabel('loss')
    max_acc = finite_stat(loss_record.get("acc", []), np.max)
    min_test = finite_stat(loss_record.get("test", []), np.min)
    max_acc_str = f'{max_acc:.3f}' if np.isfinite(max_acc) else 'nan'
    min_test_str = f'{min_test:.5f}' if np.isfinite(min_test) else 'nan'
    plt.title(f'{plot_name}\nmax acc: {max_acc_str} min loss:{min_test_str}')
    import os
    os.makedirs('saved_figs', exist_ok=True)
    plt.tight_layout()
    # 【关键步骤】产物写入：保存内容应能追溯到数据、配置、代码和随机种子。
    plt.savefig(f'saved_figs/{plot_name}_loss.png')
    plt.close()


# ------------------------------------------------------------------
# 【FunctionDef：load_pretrained_params】加载预训练参数，只加载同名的层。
# 参数：model, path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def load_pretrained_params(model: torch.nn.Module, path='./my_models/tf_s_2time5class_1000_minloss_cp-941.pth'):
    """加载预训练参数，只加载同名的层"""
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    pretrained_dict = torch.load(path)['model_state_dict']
    model_dict = model.state_dict()
    # 1. filter out unnecessary keys
    pretrained_dict = {k: v for k,
                       v in pretrained_dict.items() if k in model_dict}
    # 2. overwrite entries in the existing state dict
    model_dict.update(pretrained_dict)
    # 3. load the new state dict
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    model.load_state_dict(pretrained_dict, strict=False)
    return model
