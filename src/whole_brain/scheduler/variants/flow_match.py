"""FlowMatch 调度器 — 从 ABot-World 提取并适配天道系统

提供流匹配（Flow Matching）和扩散模型的噪声调度能力：
  - SchedulerInterface: 通用调度器接口（含噪声预测、x0预测、速度预测转换）
  - FlowMatchScheduler: 流匹配调度器（支持 shift 调度、训练权重计算等）

来源: ABot-World-main/utils/scheduler.py (Apache 2.0)
适配: 移除 ABot-World 特定引用，增加类型注解，通用化接口
"""

from abc import ABC, abstractmethod
import torch


from common.L2_0_tools.training.scheduler import SchedulerInterface


from common.L2_0_tools.training.scheduler import FlowMatchScheduler
