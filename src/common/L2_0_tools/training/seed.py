# -*- coding: utf-8 -*-
"""训练种子工具 — 从 ABot-World utils/misc.py 提取

提供跨 random/numpy/torch 的统一种子设置和字典列表合并工具。

来源: ABot-World-main/utils/misc.py (Apache 2.0)
"""
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False):
    """设置 random、numpy、torch 的统一随机种子。

    Args:
        seed: 种子值
        deterministic: 是否启用确定性算法（可能降低训练速度）
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True)


def merge_dict_list(dict_list: list[dict]) -> dict:
    """合并字典列表中的 Tensor 值。

    标量 Tensor (ndim==0) → torch.stack
    非标量 Tensor → torch.cat
    非 Tensor 值 → 保留第一个元素的值

    Args:
        dict_list: 字典列表，所有字典的 key 必须一致

    Returns:
        合并后的字典
    """
    if len(dict_list) == 1:
        return dict_list[0]

    merged_dict = {}
    for k, v in dict_list[0].items():
        if isinstance(v, torch.Tensor):
            if v.ndim == 0:
                merged_dict[k] = torch.stack([d[k] for d in dict_list], dim=0)
            else:
                merged_dict[k] = torch.cat([d[k] for d in dict_list], dim=0)
        else:
            merged_dict[k] = v
    return merged_dict
