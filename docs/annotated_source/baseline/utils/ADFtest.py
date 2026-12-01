# ============================================================================
# 注释副本：baseline/utils/ADFtest.py
# 模块定位：ADF 平稳性检验
# 状态标记：通用模板
# 核心职责：ADF 平稳性检验
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：上游 baseline 演化代码；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

import pandas as pd
import numpy as np
import os
from statsmodels.tsa.stattools import adfuller
from arch.unitroot import ADF

# ------------------------------------------------------------------
# 【FunctionDef：calculate_ADF】计算派生量或评价指标。
# 参数：root_path, data_path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def calculate_ADF(root_path,data_path):
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    df_raw = pd.read_csv(os.path.join(root_path,data_path))
    cols = list(df_raw.columns)
    cols.remove('date')
    df_raw = df_raw[cols]
    adf_list = []
    for i in cols:
        df_data = df_raw[i]
        adf = adfuller(df_data, maxlag = 1)
        print(adf)
        adf_list.append(adf)
    return np.array(adf_list)

# ------------------------------------------------------------------
# 【FunctionDef：calculate_target_ADF】计算派生量或评价指标。
# 参数：root_path, data_path, target。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def calculate_target_ADF(root_path,data_path,target='OT'):
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    df_raw = pd.read_csv(os.path.join(root_path,data_path))
    target_cols = target.split(',')
    # df_data = df_raw[target]
    df_raw = df_raw[target_cols]
    adf_list = []
    for i in target_cols:
        df_data = df_raw[i]
        adf = adfuller(df_data, maxlag = 1)
        # print(adf)
        adf_list.append(adf)
    return np.array(adf_list)

# ------------------------------------------------------------------
# 【FunctionDef：archADF】函数 archADF：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：root_path, data_path。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def archADF(root_path, data_path):
    # 【关键步骤】数据/状态读取：确认路径、split 和检查点身份与当前运行一致。
    df = pd.read_csv(os.path.join(root_path,data_path))
    cols = df.columns[1:]
    stats = 0
    for target_col in cols:
        series = df[target_col].values
        adf = ADF(series)
        stat = adf.stat
        stats += stat
    return stats/len(cols)

if __name__ == '__main__':

    # * Exchange - result: -1.902402344564288 | report: -1.889
    ADFmetric = archADF(root_path="./dataset/exchange_rate/",data_path="exchange_rate.csv")
    print("Exchange ADF metric", ADFmetric)

    # * Illness - result: -5.33416661870624 | report: -5.406
    ADFmetric = archADF(root_path="./dataset/illness/",data_path="national_illness.csv") 
    print("Illness ADF metric", ADFmetric)

    # * ETTm2 - result: -5.663628743471695 | report: -6.225
    ADFmetric = archADF(root_path="./dataset/ETT-small/",data_path="ETTm2.csv")
    print("ETTm2 ADF metric", ADFmetric)

    # * Electricity - result: -8.44485821939281 | report: -8.483
    ADFmetric = archADF(root_path="./dataset/electricity/",data_path="electricity.csv")
    print("Electricity ADF metric", ADFmetric)

    # * Traffic - result: -15.020978067839014 | report: -15.046
    ADFmetric = archADF(root_path="./dataset/traffic/",data_path="traffic.csv")
    print("Traffic ADF metric", ADFmetric)

    # * Weather - result: -26.681433085204866 | report: -26.661
    ADFmetric = archADF(root_path="./dataset/weather/",data_path="weather.csv")
    print("Weather ADF metric", ADFmetric)


    # print(ADFmetric)

    # mean_ADFmetric = ADFmetric[:,0].mean()
    # print(mean_ADFmetric)