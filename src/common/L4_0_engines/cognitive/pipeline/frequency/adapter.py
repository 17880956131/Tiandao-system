# -*- coding: utf-8 -*-
"""
管道频率自适应调度器 — 按声明频率执行 + 认知负载自适应
=========================================================

问题:
  _meta.yaml 声明了 30/10/5/100/5 Hz 的管道频率
  但 PipelineScheduler 始终每 5s 统一执行所有管道
  → SNN 管道声明 100Hz 实际仅 0.2Hz (500倍差距)

方案:
  - 每个管道独立定时器，按声明频率执行
  - ThreadPoolExecutor 并行执行管道 (max_parallel=4)
  - 认知负载自适应: 高负载 → 降频, 低负载 → 升频
  - 管道间通过共享 context 字典通信 (线程安全)

用法:
  adapter = PipelineFrequencyAdapter.get_instance()
  # meta_config 由智能配置路由（config_router.get_config_path）解析 _meta.yaml 后传入，禁止硬编码路径
  adapter.load_from_meta(meta_config)
  adapter.start()
  # 各管道按各自频率并发执行
  adapter.stop()
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from common.L1_0_definitions.types.cognitive.pipeline_slot_types import PipelineSlot

logger = logging.getLogger(__name__)


class PipelineFrequencyAdapter(BaseModule):
    """管道频率自适应调度器

    每个管道独立线程，按声明频率执行。
    认知负载全局监控 → 自动调节频率。
    """

    _instance: Optional["PipelineFrequencyAdapter"] = None
    _lock = None

    def __init__(self):
        self._slots: Dict[str, PipelineSlot] = {}
        self._running = False
        self._threads: Dict[str, threading.Thread] = {}
        self._context: Dict[str, Any] = {}
        self._context_lock = threading.Lock()

        # 频率自适应
        self._cognitive_load = 0.5
        self._load_window: List[float] = []
        self._load_window_size = 32
        self._adapt_interval = 5.0

        # 全局限制
        self._max_parallel = 4
        self._semaphore = threading.BoundedSemaphore(self._max_parallel)
        self._global_hz_cap = 60.0

    @classmethod
    def get_instance(cls) -> "PipelineFrequencyAdapter":
        if cls._lock is None:
            cls._lock = threading.Lock()
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ── 配置 ──

    def register(self, name: str, declared_hz: float,
                 steps: List[Dict], min_hz: float = 0.1,
                 max_hz: float = 100.0):
        """注册一条管道"""
        self._slots[name] = PipelineSlot(
            name=name,
            declared_hz=declared_hz,
            current_hz=declared_hz,
            min_hz=min_hz,
            max_hz=max_hz,
            steps=steps,
        )

    def load_from_meta(self, meta_config: Dict):
        """从 _meta.yaml 加载管道配置"""
        frequencies = meta_config.get("pipeline_frequencies", {})
        pipelines = meta_config.get("pipelines", {})
        schedule = meta_config.get("schedule", {})
        self._max_parallel = schedule.get("max_parallel_pipelines", 4)

        for name, steps in pipelines.items():
            hz = frequencies.get(name, 5.0)
            self.register(name, declared_hz=hz, steps=steps)
            logger.info("PipelineFreq: %s = %.1f Hz (steps=%d)", name, hz, len(steps))

    # ── 生命周期 ──

    def start(self, runner_fn: Callable[[str, List[Dict], Dict], None]):
        """启动所有管道调度

        Args:
            runner_fn: fn(name, steps, context) 执行一条管道
        """
        if self._running:
            return
        self._running = True

        for name, slot in self._slots.items():
            if not slot.enabled:
                continue
            t = threading.Thread(
                target=self._pipe_loop,
                args=(slot, runner_fn),
                name=f"pipe-{name}",
                daemon=True,
            )
            t.start()
            self._threads[name] = t

        logger.info("PipelineFreqAdapter: %d 管道已启动", len(self._threads))

    def stop(self):
        self._running = False
        for t in self._threads.values():
            t.join(timeout=3)
        self._threads.clear()

    def _pipe_loop(self, slot: PipelineSlot,
                   runner_fn: Callable):
        """单管道执行循环"""
        while self._running:
            interval = 1.0 / max(slot.current_hz, 0.01)

            # 信号量控制最大并行数
            acquired = self._semaphore.acquire(blocking=False)
            if not acquired:
                time.sleep(0.05)
                continue

            try:
                t0 = time.time()
                runner_fn(slot.name, slot.steps, self._context)
                elapsed = (time.time() - t0) * 1000

                slot.run_count += 1
                slot.total_ms += elapsed

                # 运行时间超过间隔 → 降低频率
                if elapsed > interval * 1000 * 0.8:
                    new_hz = max(slot.min_hz, slot.current_hz * 0.9)
                    slot.current_hz = new_hz

            except Exception as e:
                logger.debug("管道 %s 执行异常: %s", slot.name, e)
            finally:
                self._semaphore.release()

            # 睡眠到下个周期
            sleep_time = max(0.001, interval - (time.time() - slot.last_run) - 0.001)
            time.sleep(sleep_time)

    # ── 认知负载自适应 ──

    def update_cognitive_load(self, energy: float, entropy: float,
                              coherence: float):
        """从认知状态更新负载估计"""
        # 负载 = 高熵 + 低相干性 = 需要更多计算资源
        load = entropy * 0.6 + (1 - coherence) * 0.4
        self._load_window.append(load)
        if len(self._load_window) > self._load_window_size:
            self._load_window = self._load_window[-self._load_window_size:]

        self._cognitive_load = float(np.mean(self._load_window[-16:]))

        # 每 adapt_interval 秒调整一次
        if time.time() - getattr(self, '_last_adapt', 0) > self._adapt_interval:
            self._last_adapt = time.time()
            self._adapt_frequencies()

    def _adapt_frequencies(self):
        """根据认知负载自适应调整频率"""
        load = self._cognitive_load

        for name, slot in self._slots.items():
            base = slot.declared_hz

            if load > 0.8:
                # 高负载: 非关键管道降频
                if "snn" not in name and "verification" not in name:
                    target = base * 0.5
                else:
                    target = base * 0.8
            elif load < 0.3:
                # 低负载: 探索性升频
                target = min(base * 1.5, slot.max_hz, self._global_hz_cap)
            else:
                target = base

            # EMA 平滑过渡
            alpha = 0.2
            slot.current_hz = alpha * target + (1 - alpha) * slot.current_hz
            slot.current_hz = max(slot.min_hz, min(slot.max_hz, slot.current_hz))

    # ── 上下文共享 ──

    def get_context(self, key: str, default=None):
        with self._context_lock:
            return self._context.get(key, default)

    def set_context(self, key: str, value: Any):
        with self._context_lock:
            self._context[key] = value

    # ── 统计 ──

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "running": self._running,
            "cognitive_load": round(self._cognitive_load, 4),
            "pipes": {
                name: {
                    "declared_hz": slot.declared_hz,
                    "current_hz": round(slot.current_hz, 2),
                    "runs": slot.run_count,
                    "avg_ms": round(slot.total_ms / max(slot.run_count, 1), 1),
                }
                for name, slot in self._slots.items()
            },
        }


__all__ = ["PipelineFrequencyAdapter", "PipelineSlot"]
