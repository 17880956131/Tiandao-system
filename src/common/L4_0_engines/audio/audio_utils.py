# -*- coding: utf-8 -*-
"""
统一音频语音引擎 - 工具函数

包含文本相似度计算、文本分段、STT设备检测等辅助函数。
从 unified_audio_engine.py 中分离，遵循单文件不超过1000行的规则。

[2026-09-03 创建] P167 统一音频语音引擎专项
"""
from __future__ import annotations

import logging
import re
from typing import List, Tuple

logger = logging.getLogger(__name__)


def compute_text_similarity(text1: str, text2: str) -> float:
    """
    计算两个文本的相似度（基于字符级别的编辑距离）

    Args:
        text1: 文本1
        text2: 文本2

    Returns:
        相似度（0.0 ~ 1.0）
    """
    if not text1 or not text2:
        return 0.0

    # 去除标点和空格，只比较有效字符
    def clean_text(t):
        return re.sub(r'[^\w\u4e00-\u9fff]', '', t.lower())

    t1 = clean_text(text1)
    t2 = clean_text(text2)

    if not t1 or not t2:
        return 0.0

    # 计算编辑距离
    m, n = len(t1), len(t2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if t1[i-1] == t2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])

    edit_distance = dp[m][n]
    max_len = max(m, n)
    similarity = 1.0 - (edit_distance / max_len) if max_len > 0 else 0.0

    return max(0.0, min(1.0, similarity))


def split_text_for_tts(text: str, chunk_size: int = 50,
                        overlap: int = 5) -> List[str]:
    """
    将长文本分成小段，用于流式播放

    分段策略：
    1. 优先按句子结束符（。！？；）分段
    2. 如果一段太长，按逗号（，,）分段
    3. 如果还是太长，按固定字符数分段

    Args:
        text: 要分段的文本
        chunk_size: 每段的最大字符数
        overlap: 分段时的重叠字符数

    Returns:
        分段后的文本列表
    """
    if not text or len(text) <= chunk_size:
        return [text] if text else []

    chunks = []
    # 按句子结束符分段
    sentences = re.split(r'([。！？；!?;])', text)

    current_chunk = ""
    for i in range(0, len(sentences), 2):
        sentence = sentences[i]
        punctuation = sentences[i + 1] if i + 1 < len(sentences) else ""
        segment = sentence + punctuation

        if not segment.strip():
            continue

        if len(current_chunk) + len(segment) <= chunk_size:
            current_chunk += segment
        else:
            if current_chunk:
                chunks.append(current_chunk)
            # 如果当前段本身就超过chunk_size，进一步按逗号分段
            if len(segment) > chunk_size:
                sub_parts = re.split(r'([，,])', segment)
                sub_chunk = ""
                for j in range(0, len(sub_parts), 2):
                    part = sub_parts[j]
                    sub_punct = sub_parts[j + 1] if j + 1 < len(sub_parts) else ""
                    sub_segment = part + sub_punct
                    if len(sub_chunk) + len(sub_segment) <= chunk_size:
                        sub_chunk += sub_segment
                    else:
                        if sub_chunk:
                            chunks.append(sub_chunk)
                        # 如果还是太长，按固定字符数切分
                        while len(sub_segment) > chunk_size:
                            chunks.append(sub_segment[:chunk_size])
                            sub_segment = sub_segment[chunk_size:]
                        sub_chunk = sub_segment
                if sub_chunk:
                    chunks.append(sub_chunk)
            else:
                current_chunk = segment

    if current_chunk:
        chunks.append(current_chunk)

    # 过滤空段
    chunks = [c.strip() for c in chunks if c.strip()]
    return chunks


def detect_stt_device() -> str:
    """
    自动检测STT可用的最佳设备

    Returns:
        设备类型: "cuda" / "cpu"
    """
    # 1. 检查NVIDIA CUDA
    try:
        import torch
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            logger.info("STT检测到NVIDIA GPU: %s，使用CUDA加速", device_name)
            return "cuda"
    except Exception as e:
        logger.debug("detect_stt_device 执行失败: %s", e)

    # 2. 检查Intel Arc GPU（通过IPEX）
    try:
        import torch
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            logger.info("STT检测到Intel Arc GPU (XPU)，但faster-whisper不直接支持XPU，回退到CPU")
            return "cpu"
    except Exception as e:
        logger.debug("detect_stt_device 执行失败: %s", e)

    # 3. 回退到CPU
    logger.info("STT未检测到可用GPU，使用CPU")
    return "cpu"


def get_stt_compute_type(device: str, config_compute_type: str = "auto") -> str:
    """
    根据设备选择最佳计算类型

    Args:
        device: 设备类型
        config_compute_type: 配置中的计算类型

    Returns:
        计算类型
    """
    if config_compute_type != "auto":
        return config_compute_type

    if device == "cuda":
        return "float16"  # GPU上使用float16更快
    else:
        return "int8"  # CPU上使用int8更快
