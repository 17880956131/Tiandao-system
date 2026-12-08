# -*- coding: utf-8 -*-
"""
[P986 6.2] 意识态 → 自我模型改写 最小载体（原型级 / 非全脑训练组件）

功能：把 ConsciousnessDecisionGateway 的意识态量（coherence / stability，
与 P0 loop_quota_gate._consc_quota_factor、P1 crisis_bridge 同源口径，
均经宿主 _metrics() 读取）经 EMA 低通改写为一个极小的自表征向量
self_state（两轴）：
  - clarity    自我清晰度：全局 coherence 越高 → 自我越清晰
  - stability  自我稳定度：态矢漂移 stability 越小 → 自我越稳定

这是"意识态→自我模型改写"的最小可测载体：仅证明通路在配置开启后
可被确定性地测量（单调可测），不是全脑训练组件、不进训练引擎、
无可学习参数（EMA 系数 alpha 与边界全部配置化）。诚实标注 prototype=True。

依赖（Mixin 扩展模式 P168）：被 ConsciousnessDecisionGateway 多重继承。
  - _self_model_init(cfg) 由网关 _on_init 调用（位置与 crisis_bridge 相同，
    在 enabled 早返回之前——网关整体停用也可独立读写）。
  - update_self_model(metrics=None)：生产路径 metrics=None 时读宿主
    self._metrics()；探针/测试可直接注入 metrics dict（意识态注入接缝）。
  - get_self_model()：消费点读取口（返回拷贝，外部不可改内部状态）。

配置：configs/model/cognitive/consciousness_decision.yaml
      → consciousness_decision.self_model（默认 enabled=false 零回归）
创建时间：2026-11-01
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Dict, Optional

logger = logging.getLogger("ConsciousnessDecision.SelfModel")


def _clip01(x: float) -> float:
    """截断到 [0,1]（确定性，无依赖）。"""
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return float(x)


class SelfModelMixin:
    """意识态 → 自我模型 EMA 改写 Mixin（原型级，非训练组件）。

    宿主须在 _on_init 调一次 self._self_model_init(cfg)。
    全部属性以 _self_ 前缀隔离，避免污染 ConsciousnessDecisionGateway。
    """

    def _self_model_init(self, cfg: Dict[str, Any]) -> None:
        """从配置初始化自我模型载体（默认 enabled=False 零回归）。"""
        sm = (cfg or {}).get("self_model", {}) or {}
        self._self_model_enabled = bool(sm.get("enabled", False))
        alpha = float(sm.get("alpha", 0.3))
        self._self_model_alpha = _clip01(alpha)
        self._self_bounds = {
            "coh_lo": float(sm.get("coh_lo", 0.1)),
            "coh_hi": float(sm.get("coh_hi", 0.6)),
            "stab_ref": float(sm.get("stab_ref", 1.0)),
        }
        self._self_state = {
            "clarity": float(sm.get("init_clarity", 0.5)),
            "stability": float(sm.get("init_stability", 0.5)),
        }
        self._self_model_lock = threading.RLock()
        self._self_steps = 0
        logger.info("自我模型最小载体初始化: enabled=%s alpha=%.2f",
                    self._self_model_enabled, self._self_model_alpha)

    def _self_model_observe(self, m: Dict[str, float]) -> Dict[str, float]:
        """意识态量 → 两轴观测值（确定性映射，输出 [0,1]）。

        obs_clarity   = clip((coherence - coh_lo)/(coh_hi - coh_lo), 0, 1)
        obs_stability = clip(1 - stability/stab_ref, 0, 1)
        """
        coh = float(m.get("coherence", -1.0))
        stab = float(m.get("stability", 0.0))
        lo = self._self_bounds["coh_lo"]
        hi = self._self_bounds["coh_hi"]
        span = (hi - lo) if hi > lo else 1.0
        obs_c = _clip01((coh - lo) / span)
        obs_s = _clip01(1.0 - stab / max(1e-6, self._self_bounds["stab_ref"]))
        return {"clarity": obs_c, "stability": obs_s}

    def update_self_model(
        self, metrics: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        """意识态 → EMA 改写自表征。

        生产路径不传 metrics（内部读宿主 self._metrics()，与 P0/P1 同源）；
        探针可直接注入 metrics dict（须含 ok=True）。
        关闭 / metrics 异常 / ok=False → 不改状态，返回当前状态拷贝（零回归）。
        """
        if not getattr(self, "_self_model_enabled", False):
            return dict(self._self_state)
        if metrics is None:
            try:
                metrics = self._metrics()  # type: ignore[attr-defined]
            except Exception as e:  # noqa: BLE001 — L8 宿主不可用不改状态
                logger.warning("update_self_model 执行失败: %s", e)
                return dict(self._self_state)
        if not isinstance(metrics, dict) or not metrics.get("ok", False):
            return dict(self._self_state)
        obs = self._self_model_observe(metrics)
        a = self._self_model_alpha
        with self._self_model_lock:
            self._self_state["clarity"] = (
                (1.0 - a) * self._self_state["clarity"] + a * obs["clarity"]
            )
            self._self_state["stability"] = (
                (1.0 - a) * self._self_state["stability"] + a * obs["stability"]
            )
            self._self_steps += 1
            return dict(self._self_state)

    def get_self_model(self) -> Dict[str, Any]:
        """消费点读取口：自表征快照 + 元信息（返回拷贝，外部不可改内部状态）。"""
        with self._self_model_lock:
            return {
                "state": dict(self._self_state),
                "enabled": bool(self._self_model_enabled),
                "steps": int(self._self_steps),
                "prototype": True,  # 诚实标注：最小原型级，非全脑训练组件
            }


__all__ = ["SelfModelMixin"]
