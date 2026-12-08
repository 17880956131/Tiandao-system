# -*- coding: utf-8 -*-
"""说话人去泄漏：按组（说话人）质心去除的确定性机械模块。

来源：tmp/phone_pull/verify_speaker_leak.py 中 cv_with_centroid_removal 的
工程化沉淀。该操作是规则 Y 判定下的"机械"——确定性、错不起、低频变，
故从临时脚本下沉为可被推理链路消费、可被单元测试硬验证的纯函数。

数学定义：对每个标签 g，令质心 c_g = mean(X[labels == g], axis=0)，
则 Z[i] = X[i] - c_{labels[i]}。组内均值被精确归零，从而压制可被
线性分类器利用的说话人（音色）方向，不改变样本归属与维度。

溯源（规则 U）：
  - 作者：AI 助手（Doubao）生成，用户确认执行
  - 日期：2026-11-26
  - 工具/来源：基于 tmp/phone_pull/verify_speaker_leak.py 实测逻辑重构
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def remove_group_centroid(
    embeddings: np.ndarray,
    labels: Sequence,
) -> np.ndarray:
    """对每个样本减去其所属组的质心（组内均值）。

    Args:
        embeddings: 形状 (N, D) 的浮点数组，N 个样本、D 维嵌入。
        labels: 长度 N 的组标签，可为 int 或 str；每个标签对应一组。

    Returns:
        np.ndarray: 形状、dtype 与 embeddings 相同的新数组；组内均值为 0。
        不修改输入（无 in-place 副作用）。

    Raises:
        ValueError: embeddings 非二维、为空，或与 labels 长度不一致。
    """
    if not isinstance(embeddings, np.ndarray):
        embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2:
        raise ValueError(f"embeddings 必须是二维 (N, D)，实际 ndim={embeddings.ndim}")
    if embeddings.size == 0:
        raise ValueError("embeddings 为空，至少需要一个样本")

    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
        raise ValueError(
            f"labels 长度必须等于样本数 N={embeddings.shape[0]}，"
            f"实际 labels.shape={labels.shape}"
        )

    result = np.empty_like(embeddings, dtype=embeddings.dtype)
    for group in np.unique(labels):
        mask = labels == group
        centroid = embeddings[mask].mean(axis=0)
        result[mask] = embeddings[mask] - centroid
    return result


def group_means(embeddings: np.ndarray, labels: Sequence) -> dict:
    """返回各组质心 {label: mean_vector}，供校验与诊断使用。"""
    embeddings = np.asarray(embeddings)
    labels = np.asarray(labels)
    return {
        group: embeddings[labels == group].mean(axis=0)
        for group in np.unique(labels)
    }
