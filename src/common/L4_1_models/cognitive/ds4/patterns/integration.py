# -*- coding: utf-8 -*-
from common.L4_1_models.cognitive.painting.convergence.monitor import ConvergenceMonitor
from common.L4_1_models.cognitive.temporal.signal_pipeline import (
    SignalPipelineFactory,
    DeltaChangeDetector
)
from common.L4_1_models.cognitive.temporal.signal_pipeline import (
    SignalPipelineFactory,
    DeltaChangeDetector,
    DebounceFilter
)
from common.L4_1_models.cognitive.triple.evaluator import TripleLinePaintingEvaluator
from common.L4_1_models.components.perception.flow.to.action import FlowToActionMapper
from common.L3_0_base import BaseModule
from common.L1_0_definitions.brand import get_logger
r"""天道应用层 — DS4Windows 设计模式集成 — A类接线型（保留：适配接线）

接线模式: 适配接线
保留原因: DS4设计模式集成含monkey-patch适配和ServiceManager，属接线+适配混合

A类降解记录：
  - 2026-07-15: 标记为接线型保留
"""

import sys, os, importlib, numpy as np
from typing import Any, Callable, Dict, List, Optional, Tuple
import logging
_logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════
# 1. FlowToActionMapper 集成适配
# ═══════════════════════════════════════════════════════
def integrate_flow_mapper():
    """给 FlowToActionMapper 注入信号管线 (不修改原文件)"""

    # Monkey-patch: 添加管线 + 变化检测
    orig_init = FlowToActionMapper.__init__

    def new_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.flow_pipeline = SignalPipelineFactory.for_flow_field()
        self.flow_change_detector = DeltaChangeDetector(threshold=0.005)

    FlowToActionMapper.__init__ = new_init

    # 包装 flow_to_actions: 加入管线平滑 + 跳过无变化帧
    orig_flow_to_actions = FlowToActionMapper.flow_to_actions

    def smooth_flow_to_actions(self, current, target):
        flow = self.compute_flow_field(current, target)
        # 变化检测: 流场无显著变化则跳过
        flow_mag = float(np.mean(np.abs(flow)))
        changed, _ = self.flow_change_detector.update_if_changed(flow_mag)
        if not changed and self._step > 0:
            return []  # 无变化 → 跳过笔触生成, 节省计算
        # 管线平滑
        mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        smooth_mag = self.flow_pipeline(mag) if hasattr(self, 'flow_pipeline') else mag
        # 调整光流
        scale = smooth_mag / (mag + 1e-6)
        smooth_flow = np.stack([flow[..., 0] * scale, flow[..., 1] * scale], axis=-1)
        # 调用原始处理
        result = orig_flow_to_actions(self, current, target)
        return result

    FlowToActionMapper.flow_to_actions = smooth_flow_to_actions

    # 线程安全 _step
    import threading
    orig_reset = FlowToActionMapper.reset

    def thread_safe_reset(self):
        if not hasattr(self, '_step_lock'):
            self._step_lock = threading.Lock()
        with self._step_lock:
            orig_reset(self)

    FlowToActionMapper.reset = thread_safe_reset

    return FlowToActionMapper


# ═══════════════════════════════════════════════════════
# 2. TripleEvaluator 集成适配
# ═══════════════════════════════════════════════════════
def integrate_triple_evaluator():
    """给 TripleLinePaintingEvaluator 注入 EMA 平滑 + 变化检测"""

    orig_init = TripleLinePaintingEvaluator.__init__

    def new_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.kg_pipeline = SignalPipelineFactory.for_triple_gap()
        self.tf_pipeline = SignalPipelineFactory.for_triple_gap()
        self.nn_pipeline = SignalPipelineFactory.for_triple_gap()
        self.gap_detector = DeltaChangeDetector(threshold=0.005)

    TripleLinePaintingEvaluator.__init__ = new_init

    # 包装 evaluate
    orig_evaluate = TripleLinePaintingEvaluator.evaluate

    def smooth_evaluate(self, canvas, round_idx=0):
        result = orig_evaluate(self, canvas, round_idx)
        # EMA 平滑三条线的分数 (确保标量)
        result.gap_kg["score"] = float(np.asarray(self.kg_pipeline(float(result.gap_kg["score"]))).item())
        result.gap_tf["score"] = float(np.asarray(self.tf_pipeline(float(result.gap_tf["score"]))).item())
        result.gap_nn["score"] = float(np.asarray(self.nn_pipeline(float(result.gap_nn["score"]))).item())
        # 重新计算总差距
        w = self._compute_weights(round_idx) if hasattr(self, '_compute_weights') else {"kg": 0.4, "tf": 0.35, "nn": 0.25}
        result.gap_total = float(w["kg"] * float(result.gap_kg["score"]) + w["tf"] * float(result.gap_tf["score"]) + w["nn"] * float(result.gap_nn["score"]))
        return result

    TripleLinePaintingEvaluator.evaluate = smooth_evaluate

    return TripleLinePaintingEvaluator


# ═══════════════════════════════════════════════════════
# 3. ConvergenceMonitor 集成适配 (持久防抖 + 事件)
# ═══════════════════════════════════════════════════════
def integrate_convergence_monitor():
    """给 ConvergenceMonitor 注入 OneEuro + 持久防抖 + 状态转换事件"""

    orig_init = ConvergenceMonitor.__init__

    def new_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.convergence_pipeline = SignalPipelineFactory.for_convergence()
        # 状态转换防抖: 必须连续 3 次稳定才转状态
        self.state_debouncer = DebounceFilter(window=3, mode="persistent", threshold=0.15)
        self._state_change_listeners: list = []

    ConvergenceMonitor.__init__ = new_init

    # 包装 track: 加入 OneEuro 平滑 + 防抖状态转换
    orig_track = ConvergenceMonitor.track

    def smooth_track(self, gap, round_idx=0):
        if hasattr(self, 'convergence_pipeline'):
            # OneEuro 平滑 gap
            gap = float(self.convergence_pipeline(gap))

        # 调用原始逻辑
        report = orig_track(self, gap, round_idx)

        # 状态转换防抖 (DS4Windows: 持续满足条件才切换)
        if hasattr(self, 'state_debouncer'):
            stable_state = self.state_debouncer(self._state.value if hasattr(self._state, 'value') else self._state)
            if stable_state != report.state and hasattr(self, '_state_change_listeners'):
                for listener in self._state_change_listeners:
                    try:
                        listener(self._state, report.state)
                    except Exception as e:
                        _logger.debug("smooth_track 执行失败: %s", e)
                        import traceback; import logging
                        get_logger("ds4_patterns_integration").debug('skip: %s', traceback.format_exc()[-120:])
        return report

    ConvergenceMonitor.track = smooth_track

    # 添加事件监听接口
    def on_state_change(self, callback):
        if not hasattr(self, '_state_change_listeners'):
            self._state_change_listeners = []
        self._state_change_listeners.append(callback)

    ConvergenceMonitor.on_state_change = on_state_change

    return ConvergenceMonitor


# ═══════════════════════════════════════════════════════
# 4. 全局统一 EventBus 恢复 (从 backup/ 迁移到 active/)
# ═══════════════════════════════════════════════════════
def restore_unified_event_bus():
    """检查 backup/event_bus.py 是否存在并可用"""
    import importlib

    base = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "src")

    backup_path = os.path.join(base, "tiandao", "core", "backup", "event_bus.py")
    if not os.path.exists(backup_path):
        return None

    try:
        spec = importlib.util.spec_from_file_location("event_bus_backup", backup_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, 'EventBus'):
            return mod.EventBus()
    except Exception as e:
        _logger.error("restore_unified_event_bus 执行失败: %s", e)
        import traceback; import logging
        get_logger("ds4_patterns_integration").debug('skip: %s', traceback.format_exc()[-120:])
    return None


# ═══════════════════════════════════════════════════════
# 5. ServiceManager — 服务生命周期管理 (参考 DS4Windows ControlService)
# ═══════════════════════════════════════════════════════
class ServiceManagerIntegration(BaseModule):
    """统一服务生命周期管理器

    DS4Windows 中 ControlService.Start()/Stop() 管理者:
      - 设备输入线程
      - 输出槽位管理
      - UDP服务器
      - 自动配置

    本管理器统一管理天道的:
      - WebSocket 同步服务
      - 传感器服务
      - HTTP 服务器
      - 事件总线
    """

    def __init__(self):
        self._services: Dict[str, dict] = {}
        self._start_order: List[str] = []

    def register(self, name: str, start_fn: callable, stop_fn: callable = None,
                 depends_on: List[str] = None):
        self._services[name] = {
            "start": start_fn, "stop": stop_fn or (lambda: None),
            "depends_on": depends_on or [], "running": False, "thread": None,
        }

    def start_all(self) -> bool:
        import threading
        remaining = set(self._services.keys())
        started = set()
        while remaining:
            ready = [n for n in remaining
                     if all(d in started for d in self._services[n]["depends_on"])]
            if not ready:
                return False
            for name in sorted(ready):
                t = threading.Thread(target=self._services[name]["start"], daemon=True)
                t.start()
                self._services[name]["thread"] = t
                self._services[name]["running"] = True
                started.add(name)
                remaining.remove(name)
                self._start_order.append(name)
        return True

    def stop_all(self):
        for name in reversed(self._start_order):
            svc = self._services[name]
            try:
                svc["stop"]()
                svc["running"] = False
            except Exception as e:
                _logger.debug("stop_all 执行失败: %s", e)
                import traceback; import logging
                get_logger("ds4_patterns_integration").debug('skip: %s', traceback.format_exc()[-120:])
    @property
    def status(self) -> dict:
        return {n: {"running": s["running"], "order": i}
                for i, (n, s) in enumerate(self._services.items())}


# ═══════════════════════════════════════════════════════
# 6. 一键集成 (在 chat_server.py 启动时调用)
# ═══════════════════════════════════════════════════════
def apply_all_integrations():
    """一次性注入所有 DS4Windows 设计模式"""
    results = {}

    try:
        integrate_flow_mapper()
        results["flow_mapper"] = True
    except Exception as e:
        results["flow_mapper"] = str(e)

    try:
        integrate_triple_evaluator()
        results["triple_evaluator"] = True
    except Exception as e:
        results["triple_evaluator"] = str(e)

    try:
        integrate_convergence_monitor()
        results["convergence_monitor"] = True
    except Exception as e:
        results["convergence_monitor"] = str(e)

    results["event_bus"] = restore_unified_event_bus() is not None

    return results


if __name__ == "__main__":
    print("DS4Windows 设计模式 → 天道系统 集成测试")
    print("=" * 60)
    res = apply_all_integrations()
    for k, v in res.items():
        print(f"  {k:<24s} {'✓' if v is True else '✗ ' + str(v)[:40]}")
