# -*- coding: utf-8 -*-
"""光流注意力整合器 - Attention Flow Integrator

整合光流场模型和色块编码系统：
1. 光流场模型 → 底层运动估计（拆分像素级运动）
2. 色块编码系统 → 注意力机制（提取分类关键区域）

核心思想：
- 光流场是基础，提供稠密的运动信息
- 色块编码是上层，作为"注意力机制"筛选重要区域
- 两者结合实现智能视觉理解

架构：
┌─────────────────────────────────────────────────────────────┐
│                    视觉输入                                │
└──────────────────────────┬────────────────────────────────┘
                           │
        ┌──────────────────▼──────────────────┐
        │        光流场模型 (底层)             │
        │    - 稠密光流计算                    │
        │    - 运动向量场                       │
        │    - 速度/方向/幅度                   │
        └──────────────────┬──────────────────┘
                           │
        ┌──────────────────▼──────────────────┐
        │      色块注意力机制 (上层)            │
        │    - 运动显著性检测                  │
        │    - 关键区域提取                    │
        │    - 运动模式分类                    │
        └──────────────────┬──────────────────┘
                           │
        ┌──────────────────▼──────────────────┐
        │          整合输出                      │
        │    - 聚焦的运动向量                    │
        │    - 分类的运动模式                    │
        │    - 注意力加权的特征                  │
        └──────────────────────────────────────┘
"""

import time
import cv2
import numpy as np
from collections import deque
from typing import Dict, Any

from common.L4_0_engines.vision.attention.models import AttentionLevel, AttentionFlowResult
from common.L4_0_engines.vision.attention.block.extractor import AttentionBlockExtractor
from common.L3_0_base import BaseModule


class OpticalFlowAttentionIntegrator(BaseModule):
    """光流注意力整合器"""

    def __init__(self, grid_size: int = 16, attention_threshold: float = 0.5):
        self.grid_size = grid_size
        self.attention_threshold = attention_threshold

        self.flow_history = deque(maxlen=10)
        self.attention_history = deque(maxlen=10)

        self.extractor = AttentionBlockExtractor(grid_size)

        self.stats = {
            'total_frames': 0,
            'avg_processing_time': 0.0
        }

    def compute_optical_flow(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """计算稠密光流场"""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2GRAY)

        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2, None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )

        return flow

    def extract_attention_blocks(self, frame: np.ndarray, flow: np.ndarray):
        """从光流场中提取注意力色块"""
        return self.extractor.extract(frame, flow)

    def compute_focused_flow(self, flow: np.ndarray, attention_blocks):
        """计算注意力加权的聚焦光流"""
        return self.extractor.compute_focused_flow(flow, attention_blocks)

    def generate_motion_summary(self, attention_blocks):
        """生成运动总结"""
        return self.extractor.generate_summary(attention_blocks)

    def process(self, frame1: np.ndarray, frame2: np.ndarray) -> AttentionFlowResult:
        """处理帧对，输出整合结果"""
        start_time = time.time()

        flow_field = self.compute_optical_flow(frame1, frame2)
        attention_blocks = self.extract_attention_blocks(frame1, flow_field)
        focused_flow = self.compute_focused_flow(flow_field, attention_blocks)
        motion_summary = self.generate_motion_summary(attention_blocks)

        self.flow_history.append(flow_field)
        self.attention_history.append(attention_blocks)

        self.stats['total_frames'] += 1
        processing_time = (time.time() - start_time) * 1000
        self.stats['avg_processing_time'] = (
            0.1 * processing_time + 0.9 * self.stats['avg_processing_time']
        )

        return AttentionFlowResult(
            flow_field=flow_field,
            attention_blocks=attention_blocks,
            focused_flow=focused_flow,
            motion_summary=motion_summary,
            processing_time=processing_time
        )

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'total_frames': self.stats['total_frames'],
            'avg_processing_time_ms': round(self.stats['avg_processing_time'], 2)
        }


def demo_attention_integration():
    """演示光流注意力整合"""
    print("=" * 70)
    print("光流注意力整合器演示")
    print("=" * 70)
    print("\n架构说明:")
    print("  光流场模型(底层) → 色块注意力机制(上层) → 整合输出")
    print("  光流场负责'拆分'像素级运动")
    print("  色块编码负责'提取分类'关键区域")
    print("=" * 70)

    integrator = OpticalFlowAttentionIntegrator(
        grid_size=32, attention_threshold=0.5)

    height, width = 240, 320

    frame1 = np.zeros((height, width, 3), dtype=np.uint8)
    frame1[80:160, 40:120] = (255, 255, 255)

    frame2 = np.zeros((height, width, 3), dtype=np.uint8)
    frame2[80:160, 200:280] = (255, 255, 255)
    frame2[180:220, 60:100] = (0, 0, 255)

    print("\n输入帧:")
    print(f"  帧1: {frame1.shape}, 包含一个白色方块(左侧)")
    print(f"  帧2: {frame2.shape}, 白色方块移动到右侧")

    result = integrator.process(frame1, frame2)

    print(f"\n处理时间: {result.processing_time:.2f}ms")
    print("\n运动总结:")
    summary = result.motion_summary
    print(f"  总色块数: {summary['total_blocks']}")
    print(f"  高关注度色块: {summary['high_attention_blocks']}")
    print(f"  主导运动模式: {summary['dominant_motion_pattern']}")
    print(f"  平均运动向量: {summary['average_motion_vector']}")

    print("\n运动模式分布:")
    for pattern, count in summary['pattern_distribution'].items():
        percentage = (count / summary['total_blocks']) * 100
        print(f"  {pattern}: {count}个 ({percentage:.1f}%)")

    print("\n注意力级别分布:")
    for level, count in summary['attention_distribution'].items():
        percentage = (count / summary['total_blocks']) * 100
        print(f"  {level}: {count}个 ({percentage:.1f}%)")

    critical_blocks = [b for b in result.attention_blocks
                       if b.attention_level == AttentionLevel.CRITICAL]
    print(f"\n关键区域 ({len(critical_blocks)}个):")
    for block in critical_blocks[:3]:
        print(f"  - {block.block_id}: 运动={block.motion_pattern.value}, "
              f"权重={block.weight:.2f}, 位置={block.get_center()}")

    print("\n" + "=" * 70)
    print("整合效果说明:")
    print("=" * 70)
    print("✓ 光流场提供稠密运动信息作为基础")
    print("✓ 色块注意力机制筛选出高关注度区域")
    print("✓ 聚焦光流只保留重要的运动信息")
    print("✓ 运动总结提供高层次的语义理解")
    print("\n应用场景:")
    print("  1. 目标跟踪 - 只关注高关注度色块")
    print("  2. 视频压缩 - 对低关注度区域降采样")
    print("  3. 运动分析 - 自动分类运动模式")
    print("  4. 视觉注意力 - 模拟人类视觉聚焦机制")


if __name__ == "__main__":
    demo_attention_integration()
