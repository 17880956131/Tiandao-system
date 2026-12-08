# -*- coding: utf-8 -*-
r"""UnifiedTrainingSystem — 统一训练系统主控 v3.0 (已整合到 SelfEvolvingOrchestrator)

[2026-06-21 重写] 之前存在两套"统一训练":
  1) UnifiedTrainingSystem + UnifiedTrainingOrchestrator (旧版)
  2) SelfEvolvingOrchestrator (新版, 更完整的自演化架构)

为消除重复, 现在 UnifiedTrainingSystem 只是一个**外观/入口包装器**:
  - 所有实际训练工作交给 SelfEvolvingOrchestrator
  - SelfEvolvingOrchestrator 会读取 configs/services/training/unified_training.yaml 的 phases/components
  - 训练循环由 SelfEvolvingOrchestrator.train_step() 驱动

这样保留了旧的 API (`uts.unified_train_step()` / `uts.start_auto_train()`)
供 tiandao_system.py 等已有调用方继续使用, 同时让整个系统只有
一套真实的训练循环在运行。
"""

from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase

import logging
from common.L1_0_definitions.brand import get_logger
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from common.L1_0_definitions.constants.path_constants import config_get as configuration_get

_logger = get_logger("unified_training")
_log = logging.getLogger(__name__)

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class UnifiedTrainingSystem(ToolBase):
    """统一训练系统的外观/单例入口。

    注意: 实际的训练实现在 SelfEvolvingOrchestrator 中, 这里只是一个薄包装。
    """

    _instance: Optional["UnifiedTrainingSystem"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._seorch: Any = None       # 指向一个 SelfEvolvingOrchestrator 实例
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._step_count = 0
        self._epoch = 0
        self._losses: List[Dict[str, float]] = []
        self._best_total_loss = float('inf')
        self._last_text_seed = 0

    @classmethod
    def get_instance(cls) -> "UnifiedTrainingSystem":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ------------------------------------------------------------------
    # 初始化: 连接到主系统的自演化编排器
    # ------------------------------------------------------------------
    def boot(self, existing_modules: Optional[Dict[str, Any]] = None) -> int:
        """初始化 UTS。

        优先级:
          1) 如果 tiandao_system.py 里已经有一个实例化好的自演化编排器,
             直接复用它 (从而与主模型、Hilbert 意识空间等共享状态)。
          2) 否则新建一个。
        """
        existing = existing_modules or {}

        # 1) 尝试复用已有的 SelfEvolvingOrchestrator
        if isinstance(existing, dict):
            candidate = (
                existing.get("self_evolving_orchestrator") or
                existing.get("self_evolving_orch") or
                existing.get("orch") or
                existing.get("orchestrator")
            )
            if candidate is not None and hasattr(candidate, "train_step"):
                self._seorch = candidate
                _logger.info("[UTS] 已复用 SelfEvolvingOrchestrator")
                return self._count_components()

        # 2) 否则新建 (需要 import, 避免循环依赖)
        try:
            from common.L5_2_services.orchestrators.self.evolving.orchestrator import (
                SelfEvolvingOrchestrator,
            )
            self._seorch = SelfEvolvingOrchestrator(load_existing=True)
            # bootstrap() 会从 checkpoint 恢复, 或冷启动
            self._seorch.bootstrap(from_seed=None)
            _logger.info("[UTS] 已新建并初始化 SelfEvolvingOrchestrator")
            return self._count_components()
        except Exception as exc:
            _logger.warning("[UTS] 无法构建自演化编排器: %s", exc)
            return 0

    def _count_components(self) -> int:
        n = getattr(self._seorch, '_trainable_parts', None) or []
        return len(n)

    # ------------------------------------------------------------------
    # 训练接口
    # ------------------------------------------------------------------
    def start_auto_train(self, interval_s: float = None):
        if interval_s is None:
            interval_s = float(config_get('training', 'unified_interval_s', default=5.0))
        if self._running:
            return
        if self._seorch is None:
            self.boot()
        self._running = True
        self._thread = threading.Thread(
            target=self._auto_loop, args=(interval_s,), daemon=True,
            name="unified-training")
        self._thread.start()
        _logger.info("[UTS] 统一自动训练启动 interval=%.1fs", interval_s)

    def stop(self):
        self._running = False

    def _auto_loop(self, interval_s: float):
        while self._running:
            try:
                # [B1 闭环] 不再喂随机噪声（假 sensory 注入会污染感知编码器梯度）。
                # 真实感知由 learner 路径 _get_real_sensory() → unified_train_step(sensory)
                # 提供；此处仅做文本自主训练步，sensory=None 走原语料路径零回归。
                self.unified_train_step(
                    sensory=None,
                    text=f"[UTS] 系统自主训练步骤 {self._step_count}"
                )
            except Exception as e:
                _logger.warning("_auto_loop 操作失败: %s", e)
            time.sleep(interval_s)

    def unified_train_step(self, sensory: np.ndarray = None,
                          text: str = "") -> Dict[str, Any]:
        """一步统一训练。内部调用 seorch.train_step()。

        参数:
          sensory - 感知信号向量 (可选, 若未提供则仅用文本)
          text - 语言建模输入 (可选)
        """
        if self._seorch is None:
            self.boot()
        if self._seorch is None:
            return {"step": self._step_count, "error": "no_orchestrator"}

        self._step_count += 1

        # 选择输入: 如果调用方提供文本, 优先使用; 否则用内部自增索引
        if not text:
            self._last_text_seed += 1
            text = f"系统自主学习 概念{self._last_text_seed}"

        # [B1 闭环] sensory 不再丢弃：注入 RealtimeTrainingData 作为外部真实感知帧，
        # 使感知→认知→梯度下降闭环真正打通（修复原"接收但从未使用"的断点）。
        _injected = False
        if sensory is not None:
            try:
                from common.L4_0_engines.cognitive.realtime_training_data import (
                    RealtimeTrainingData)
                _rtd = RealtimeTrainingData.get_instance()
                if _rtd is not None and getattr(_rtd, "ok", False):
                    _rtd.set_external_sensory(sensory)
                    _injected = True
            except Exception as _e:
                _log.debug("[UTS] 外部感官注入失败: %s", _e)
        try:
            result = self._seorch.train_step(text)
        except Exception as exc:
            _log.debug("[UTS] train_step 失败: %s", exc)
            return {"step": self._step_count, "error": str(exc)}
        finally:
            # 训练完成清除外部感官，防跨周期残留导致批次持续携带同一帧（真实优先不受扰）
            if _injected:
                try:
                    from common.L4_0_engines.cognitive.realtime_training_data import (
                        RealtimeTrainingData)
                    _rtd = RealtimeTrainingData.get_instance()
                    if _rtd is not None:
                        _rtd.clear_external_sensory()
                except Exception as e:
                    _logger.warning("unified_train_step 操作失败: %s", e)

        total_loss = float(result.get('loss', 0.0))
        self._losses.append({"step": self._step_count, "total_loss": total_loss})
        if len(self._losses) > 500:
            self._losses = self._losses[-500:]

        if total_loss and total_loss < self._best_total_loss:
            self._best_total_loss = total_loss

        # 周期性 checkpoint (每 100 步)
        if self._step_count % 100 == 0:
            try:
                self._seorch.save_checkpoint()
            except Exception as e:
                _logger.warning("unified_train_step 操作失败: %s", e)

        return {
            "step": self._step_count,
            "total_loss": round(total_loss, 6),
            "phase": result.get('phase', 'core_language'),
            "sub_losses": result.get('sub_losses', {}),
            "hilbert_coherence": result.get('coherence', 0.0),
            "hilbert_entropy": result.get('entropy', 0.0),
        }

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------
    def get_state(self) -> Dict[str, Any]:
        avg_loss = 0.0
        if self._losses:
            recent = [r.get('total_loss', 0) for r in self._losses[-20:]]
            avg_loss = sum(recent) / len(recent)
        return {
            "step": self._step_count,
            "epoch": self._epoch,
            "avg_loss_20": round(avg_loss, 6),
            "best_loss": round(self._best_total_loss, 6),
            "running": self._running,
        }

    def is_learning(self) -> bool:
        if len(self._losses) < 20:
            return False
        first_10 = [r.get('total_loss', 1) for r in self._losses[:10]]
        last_10 = [r.get('total_loss', 1) for r in self._losses[-10:]]
        return (sum(last_10) / len(last_10)) < (sum(first_10) / len(first_10)) * 0.95


UNIFIED_TRAINING: Optional[UnifiedTrainingSystem] = None


def get_unified_training() -> UnifiedTrainingSystem:
    """主入口: 外部通过此函数获取统一训练系统的单例。"""
    global UNIFIED_TRAINING
    if UNIFIED_TRAINING is None:
        UNIFIED_TRAINING = UnifiedTrainingSystem.get_instance()
    return UNIFIED_TRAINING
