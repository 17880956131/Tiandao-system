# -*- coding: utf-8 -*-
"""
统一注意力机制 - 性能分析工具

从 unified_attention.py 拆分，处理性能分析和比较功能
"""

import time
from typing import Dict, Any
import logging
_logger = logging.getLogger(__name__)

try:
    import torch
    import numpy as np
    TORCH_AVAILABLE = True
except Exception as e:
    _logger.debug("performance 执行失败: %s", e)
    TORCH_AVAILABLE = False


def analyze_attention_performance(model, input_tensor, iterations: int = 10) -> Dict[str, float]:
    """分析注意力模型性能"""
    if model is None or not TORCH_AVAILABLE:
        return {
            'avg_inference_time_ms': 0.0,
            'std_inference_time_ms': 0.0,
            'iterations': iterations
        }

    if TORCH_AVAILABLE:
        with torch.no_grad():
            for _ in range(3):
                model(input_tensor)

    times = []
    for _ in range(iterations):
        start_time = time.time()
        if TORCH_AVAILABLE:
            with torch.no_grad():
                model(input_tensor)
        else:
            model(input_tensor)
        times.append(time.time() - start_time)

    avg_time = sum(times) / iterations
    if TORCH_AVAILABLE:
        std_time = torch.tensor(times).std().item()
    else:
        std_time = np.std(times)

    return {
        'avg_inference_time_ms': avg_time * 1000,
        'std_inference_time_ms': std_time * 1000,
        'iterations': iterations
    }


def compare_with_baseline(baseline_model, optimized_model,
                          input_tensor, iterations: int = 10) -> Dict[str, Any]:
    """比较优化模型与基线模型的性能"""
    baseline_perf = analyze_attention_performance(
        baseline_model, input_tensor, iterations)
    optimized_perf = analyze_attention_performance(
        optimized_model, input_tensor, iterations)

    if optimized_perf['avg_inference_time_ms'] > 0:
        speedup = baseline_perf['avg_inference_time_ms'] / \
            optimized_perf['avg_inference_time_ms']
    else:
        speedup = 1.0

    return {
        'baseline': baseline_perf,
        'optimized': optimized_perf,
        'speedup': speedup
    }
