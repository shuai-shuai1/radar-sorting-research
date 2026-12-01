# ============================================================================
# 注释副本：baseline/utils/timefeatures.py
# 模块定位：秒/分/时/日/周/月等时间编码
# 状态标记：通用模板
# 核心职责：秒/分/时/日/周/月等时间编码
# 技术路径：由调用方输入 -> 本模块职责 -> 返回值或产物
# 输入/输出：输入输出和副作用请结合函数注释及原始实现确认。
# 来源说明：上游 baseline 演化代码；原文件位于项目根目录同名路径。
# 阅读约定：下方代码保持原顺序与原语句，仅插入中文解释；本副本不作为正式运行入口。
# ============================================================================

# From: gluonts/src/gluonts/time_feature/_base.py
# Copyright 2018 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# A copy of the License is located at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# or in the "license" file accompanying this file. This file is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
# express or implied. See the License for the specific language governing
# permissions and limitations under the License.

from typing import List

import numpy as np
import pandas as pd
from pandas.tseries import offsets
from pandas.tseries.frequencies import to_offset


# ------------------------------------------------------------------
# 【ClassDef：TimeFeature】类 TimeFeature：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 继承：无显式父类。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class TimeFeature:
    # ------------------------------------------------------------------
    # 【FunctionDef：__init__】初始化对象状态并保存后续计算需要的配置或子模块。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __init__(self):
        pass

    # ------------------------------------------------------------------
    # 【FunctionDef：__call__】函数 __call__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：index。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        pass

    # ------------------------------------------------------------------
    # 【FunctionDef：__repr__】函数 __repr__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：无显式业务参数。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __repr__(self):
        return self.__class__.__name__ + "()"


# ------------------------------------------------------------------
# 【ClassDef：SecondOfMinute】Minute of hour encoded as value between [-0.5, 0.5]。
# 继承：TimeFeature。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class SecondOfMinute(TimeFeature):
    """Minute of hour encoded as value between [-0.5, 0.5]"""

    # ------------------------------------------------------------------
    # 【FunctionDef：__call__】函数 __call__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：index。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return index.second / 59.0 - 0.5


# ------------------------------------------------------------------
# 【ClassDef：MinuteOfHour】Minute of hour encoded as value between [-0.5, 0.5]。
# 继承：TimeFeature。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class MinuteOfHour(TimeFeature):
    """Minute of hour encoded as value between [-0.5, 0.5]"""

    # ------------------------------------------------------------------
    # 【FunctionDef：__call__】函数 __call__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：index。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return index.minute / 59.0 - 0.5


# ------------------------------------------------------------------
# 【ClassDef：HourOfDay】Hour of day encoded as value between [-0.5, 0.5]。
# 继承：TimeFeature。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class HourOfDay(TimeFeature):
    """Hour of day encoded as value between [-0.5, 0.5]"""

    # ------------------------------------------------------------------
    # 【FunctionDef：__call__】函数 __call__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：index。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return index.hour / 23.0 - 0.5


# ------------------------------------------------------------------
# 【ClassDef：DayOfWeek】Hour of day encoded as value between [-0.5, 0.5]。
# 继承：TimeFeature。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class DayOfWeek(TimeFeature):
    """Hour of day encoded as value between [-0.5, 0.5]"""

    # ------------------------------------------------------------------
    # 【FunctionDef：__call__】函数 __call__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：index。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return index.dayofweek / 6.0 - 0.5


# ------------------------------------------------------------------
# 【ClassDef：DayOfMonth】Day of month encoded as value between [-0.5, 0.5]。
# 继承：TimeFeature。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class DayOfMonth(TimeFeature):
    """Day of month encoded as value between [-0.5, 0.5]"""

    # ------------------------------------------------------------------
    # 【FunctionDef：__call__】函数 __call__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：index。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index.day - 1) / 30.0 - 0.5


# ------------------------------------------------------------------
# 【ClassDef：DayOfYear】Day of year encoded as value between [-0.5, 0.5]。
# 继承：TimeFeature。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class DayOfYear(TimeFeature):
    """Day of year encoded as value between [-0.5, 0.5]"""

    # ------------------------------------------------------------------
    # 【FunctionDef：__call__】函数 __call__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：index。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index.dayofyear - 1) / 365.0 - 0.5


# ------------------------------------------------------------------
# 【ClassDef：MonthOfYear】Month of year encoded as value between [-0.5, 0.5]。
# 继承：TimeFeature。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class MonthOfYear(TimeFeature):
    """Month of year encoded as value between [-0.5, 0.5]"""

    # ------------------------------------------------------------------
    # 【FunctionDef：__call__】函数 __call__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：index。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index.month - 1) / 11.0 - 0.5


# ------------------------------------------------------------------
# 【ClassDef：WeekOfYear】Week of year encoded as value between [-0.5, 0.5]。
# 继承：TimeFeature。
# 输出/副作用：创建可复用对象；状态变化由初始化和方法调用共同决定。
# ------------------------------------------------------------------
class WeekOfYear(TimeFeature):
    """Week of year encoded as value between [-0.5, 0.5]"""

    # ------------------------------------------------------------------
    # 【FunctionDef：__call__】函数 __call__：封装当前模块中的一个独立职责，具体计算见下方原始实现。
    # 参数：index。
    # 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
    # ------------------------------------------------------------------
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index.isocalendar().week - 1) / 52.0 - 0.5


# ------------------------------------------------------------------
# 【FunctionDef：time_features_from_frequency_str】Returns a list of time features that will be appropriate for the given frequency string.。
# 参数：freq_str。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def time_features_from_frequency_str(freq_str: str) -> List[TimeFeature]:
    """
    Returns a list of time features that will be appropriate for the given frequency string.
    Parameters
    ----------
    freq_str
        Frequency string of the form [multiple][granularity] such as "12H", "5min", "1D" etc.
    """

    features_by_offsets = {
        offsets.YearEnd: [],
        offsets.QuarterEnd: [MonthOfYear],
        offsets.MonthEnd: [MonthOfYear],
        offsets.Week: [DayOfMonth, WeekOfYear],
        offsets.Day: [DayOfWeek, DayOfMonth, DayOfYear],
        offsets.BusinessDay: [DayOfWeek, DayOfMonth, DayOfYear],
        offsets.Hour: [HourOfDay, DayOfWeek, DayOfMonth, DayOfYear],
        offsets.Minute: [
            MinuteOfHour,
            HourOfDay,
            DayOfWeek,
            DayOfMonth,
            DayOfYear,
        ],
        offsets.Second: [
            SecondOfMinute,
            MinuteOfHour,
            HourOfDay,
            DayOfWeek,
            DayOfMonth,
            DayOfYear,
        ],
    }

    offset = to_offset(freq_str)

    for offset_type, feature_classes in features_by_offsets.items():
        if isinstance(offset, offset_type):
            return [cls() for cls in feature_classes]

    supported_freq_msg = f"""
    Unsupported frequency {freq_str}
    The following frequencies are supported:
        Y   - yearly
            alias: A
        M   - monthly
        W   - weekly
        D   - daily
        B   - business days
        H   - hourly
        T   - minutely
            alias: min
        S   - secondly
    """
    raise RuntimeError(supported_freq_msg)


# ------------------------------------------------------------------
# 【FunctionDef：time_features】函数 time_features：封装当前模块中的一个独立职责，具体计算见下方原始实现。
# 参数：dates, freq。
# 返回/副作用：以函数 return 和文件/模型状态写入语句为准；调用前应核对输入契约。
# ------------------------------------------------------------------
def time_features(dates, freq='h'):
    return np.vstack([feat(dates) for feat in time_features_from_frequency_str(freq)])
