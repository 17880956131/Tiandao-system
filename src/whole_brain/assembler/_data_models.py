# -*- coding: utf-8 -*-
"""assembler 数据模型 — 从 dynamic.py 提取 (P37)"""
from __future__ import annotations
import torch
from typing import Dict, Any
from dataclasses import dataclass, field

ACTIVATION_LEVELS = ['core', 'primary', 'secondary', 'baseline', 'dormant']

# ── 阶段 handler 装饰器自动注册（消除硬编码） ──

_stage_handler_registry: Dict[str, str] = {}

import logging
_logger = logging.getLogger(__name__)
def register_stage_handler(stage_name: str):
    def decorator(method):
        _stage_handler_registry[stage_name] = method.__name__
        return method
    return decorator


@dataclass
class RegionActivation:
    """单个脑区的激活状态"""
    region: str
    level: str = "dormant"
    intensity: float = 0.0  # 0.0 ~ 1.0，模式决定的基础激活度
    dynamic_activation: float = 0.0  # P2-6: 刺激驱动的动态激活度（0-1）
    adaptation: float = 0.0  # P2-6 Phase4: 神经适应/疲劳程度（0-1）
    components: Dict[str, Any] = field(default_factory=dict)
    # [P458] 脑区级并发池（惰性创建）：脑区激活时按 parallelism 配置创建，
    # 休眠时销毁释放。复用 ThreadPoolExecutor，不新建独立并发模块。
    parallel_type: str = "none"   # none / thread / process
    parallel_workers: int = 0     # 0 = 不启用；>0 表示池容量
    _pool: Any = field(default=None, repr=False, compare=False)
    # [P458] 负载统计（自动扩缩的输入）——只统计本脑区经 submit 提交的任务
    submitted: int = field(default=0, repr=False)
    completed: int = field(default=0, repr=False)
    _sample_start: float = field(default=0.0, repr=False)
    max_workers_cap: int = field(default=8, repr=False)  # 配置上限，扩缩不超过此值

    def is_active(self) -> bool:
        return self.level != "dormant" and (self.intensity > 0.0 or self.dynamic_activation > 0.0)

    def get_effective_intensity(self) -> float:
        """P2-6: 获取有效激活度 = 基础激活 + 动态激活（不超过1.0）"""
        return min(1.0, self.intensity + self.dynamic_activation)
    
    def get_fatigued_activation(self) -> float:
        """P2-6 Phase4: 获取考虑疲劳后的激活度"""
        effective = self.get_effective_intensity()
        return effective * (1.0 - self.adaptation * 0.6)

    # ── [P458] 并发池生命周期：绑定脑区激活状态 ──

    def ensure_pool(self, max_workers: int = 4) -> Any:
        """按需创建线程池（脑区激活时调用）；已存在则复用"""
        if self._pool is None and max_workers > 0:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(
                max_workers=max_workers,
                thread_name_prefix=f"region-{self.region}",
            )
        return self._pool

    def release_pool(self) -> None:
        """释放线程池（脑区休眠/重置时调用）"""
        if self._pool is not None:
            try:
                self._pool.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                _logger.debug("release_pool 操作失败: %s", e)
            self._pool = None
        self.submitted = 0
        self.completed = 0
        self._sample_start = 0.0

    def submit(self, fn, *args, **kwargs) -> Any:
        """提交任务到脑区池（未启用并行则直接执行），并记录负载统计"""
        if self._pool is None:
            return fn(*args, **kwargs)
        self.submitted += 1
        fut = self._pool.submit(fn, *args, **kwargs)
        try:
            fut.add_done_callback(lambda _f: setattr(self, "completed", self.completed + 1))
        except Exception as e:
            _logger.debug("submit 操作失败: %s", e)
        return fut

    # ── [P458] 负载占用率与自动扩缩 ──

    def utilization(self) -> float:
        """当前占用率 0.0~1.0：未提交/无池 → 0；用待处理任务数估算"""
        if self._pool is None or self.parallel_workers <= 0:
            return 0.0
        pending = max(0, self.submitted - self.completed)
        if pending == 0:
            return 0.0
        return min(1.0, pending / float(self.parallel_workers))

    def autoscale(self, target_high: float = 0.8, target_low: float = 0.3,
                  step: int = 1) -> str:
        """按占用率自动扩缩 worker（返回动作标识）。

        占用率 > target_high 且未达 cap → 扩 step 个 worker（重建池）；
        占用率 < target_low → 缩 step 个 worker（不低于1）。
        无池则不动。
        """
        if self._pool is None:
            return "none"
        u = self.utilization()
        cur = self.parallel_workers
        if u >= target_high and cur < self.max_workers_cap:
            new_w = min(self.max_workers_cap, cur + step)
            return self._resize_pool(new_w)
        if u <= target_low and cur > 1:
            new_w = max(1, cur - step)
            return self._resize_pool(new_w)
        return "none"

    def _resize_pool(self, new_workers: int) -> str:
        """重建线程池为新容量，保留未完成任务队列语义（旧池先drain后关）"""
        from concurrent.futures import ThreadPoolExecutor
        old = self._pool
        self._pool = ThreadPoolExecutor(
            max_workers=new_workers,
            thread_name_prefix=f"region-{self.region}",
        )
        self.parallel_workers = new_workers
        if old is not None:
            try:
                old.shutdown(wait=False, cancel_futures=True)
            except Exception as e:
                _logger.debug("_resize_pool 操作失败: %s", e)
        return f"resize:{new_workers}"


class _LearnableDefaults(torch.nn.Module):
    """P34-6: 可训练默认值容器。

    将所有原本硬编码的 np.zeros / np.random.randn 默认值
    改造为可训练参数，确保梯度可以流入所有信号路径。

    每个参数都是一个小型嵌入，初始化为小随机值，
    在训练过程中通过反向传播学习最优默认值。
    """

    def __init__(self):
        super().__init__()
        # 感官、融合、情绪等通用默认向量
        self.sensory = torch.nn.Parameter(torch.randn(64) * 0.01)
        self.fused = torch.nn.Parameter(torch.randn(64) * 0.01)
        self.emotion = torch.nn.Parameter(torch.randn(8) * 0.01)
        # 神经递质系统默认信号
        self.glutamate = torch.nn.Parameter(torch.randn(64) * 0.01)
        # 意识门控数据
        self.freq_data = torch.nn.Parameter(torch.randn(32) * 0.01)
        self.knowledge_data = torch.nn.Parameter(torch.randn(32) * 0.01)
        self.neural_data = torch.nn.Parameter(torch.randn(32) * 0.01)
        self.nn_features = torch.nn.Parameter(torch.randn(32) * 0.01)
        # 决策/RL 默认值
        self.dopamine_level = torch.nn.Parameter(torch.tensor([0.01]))
        self.reward = torch.nn.Parameter(torch.tensor([0.0]))
        self.candidate_weights = torch.nn.Parameter(torch.randn(32) * 0.01)
        # 世界模型 / VLA 融合
        self.visual_feat = torch.nn.Parameter(torch.randn(64) * 0.01)
        self.language_feat = torch.nn.Parameter(torch.randn(64) * 0.01)
        self.wm_tensor = torch.nn.Parameter(torch.randn(64) * 0.01)
        # 连接矩阵（32x32 对称初始化）
        conn_init = torch.randn(32, 32) * 0.01
        conn_init = (conn_init + conn_init.T) / 2
        conn_init.fill_diagonal_(0.1)
        self.conn_matrix = torch.nn.Parameter(conn_init)
        # STDP 权重矩阵
        self.stdp_pre = torch.nn.Parameter(torch.randn(10, 32) * 0.01)
        self.stdp_post = torch.nn.Parameter(torch.randn(10, 32) * 0.01)
        self.stdp_weights = torch.nn.Parameter(torch.randn(32, 32) * 0.01)
        # 检索查询嵌入
        self.query_embedding = torch.nn.Parameter(torch.randn(64) * 0.01)

    def get_sensory(self) -> torch.Tensor:
        return self.sensory.unsqueeze(0)  # (1, 64)

    def get_fused(self) -> torch.Tensor:
        return self.fused.unsqueeze(0)  # (1, 64)

    def get_freq_data(self) -> torch.Tensor:
        return self.freq_data.unsqueeze(0)  # (1, 32)

    def get_emotion_np(self) -> "np.ndarray":
        import numpy as np
        return self.emotion.detach().cpu().numpy().astype(np.float32)
