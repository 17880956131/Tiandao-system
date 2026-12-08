# -*- coding: utf-8 -*-
"""
世界模型运行时桥（Phase 10-补丁10 P0-1）

把世界模型统一预测入口（WorldModelGateway，补丁9）接入系统运行时：
- observe(state)：运行时推理主循环调用，每 5Hz（对齐 world_model_simulation 管道频率）
  从运行时状态采集 8 维状态向量 → 决定动作 → WorldModelGateway.predict_next
  → 预测下一状态写入 state["_world_prediction"] 供后续阶段消费
- 状态采集全部来自运行时真实上下文（感知帧存在性/输入文本活跃度/全局意识态相干性），
  非硬编码；8 维 = [x, y, vx, vy, energy, attention, coherence, intent]

审计背景：补丁9 的 WorldModelGateway 唯一调用方是想象力（imagination/gateway.py），
dynamic.py 零接线——预测基座"注册但不在岗"；本桥将其接入运行时推理链。
L8：网关不可用/状态不可采集 → 降级返回 None，不 crash；L13：激活报告。
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

import numpy as np

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("tiandao.world_model_runtime")


def _load_config() -> Dict[str, Any]:
    try:
        from common.L1_0_definitions.config.manager import get_config
        cfg = get_config("world_model_runtime")
        if isinstance(cfg, dict):
            return cfg.get("world_model_runtime", {}) or cfg
    except Exception as e:
        logger.warning("_load_config 执行失败: %s", e)
    return {}


class WorldModelRuntimeBridge(BaseSingleton):
    """世界模型运行时桥：运行时状态 → 统一预测入口 → 下一状态（魂侧"看到→预测"接线层）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or _load_config()
        self.ok = bool(cfg.get("enabled", True))
        # 5Hz 节流（对齐 world_model_simulation 管道频率）
        self.interval_s = float(cfg.get("interval_s", 0.2))
        self.state_dim = int(cfg.get("state_dim", 8))
        self._gateway = None
        self._last_ts = 0.0
        self._stats: Dict[str, int] = {"observe": 0, "predicted": 0,
                                       "throttled": 0, "degraded": 0}
        # [补丁34-卡尔曼落点1.1] 运行时观测源接线：采集到的真实状态作卡尔曼观测
        self._kalman_hits = 0
        self._kalman_uncertainty: float = 0.0
        logger.info("世界模型运行时桥激活: state_dim=%d interval=%.2fs",
                    self.state_dim, self.interval_s)

    # ── 内部：懒加载统一预测入口（L8） ──

    def _ensure_gateway(self) -> Optional[Any]:
        if self._gateway is None:
            try:
                from common.L4_0_engines.cognitive.world_model_gateway import (
                    WorldModelGateway,
                )
                self._gateway = WorldModelGateway.get_instance()
            except Exception as e:  # noqa: BLE001 — L8
                logger.debug("世界模型运行时桥: 网关不可用: %s", e)
                self._gateway = False
        return self._gateway or None

    # ── 状态采集：8 维来自运行时真实上下文 ──

    def _extract_state(self, state: Dict[str, Any]) -> Dict[str, float]:
        """从运行时状态派生 8 维世界模型状态向量。

        [x, y, vx, vy, energy, attention, coherence, intent]
        - x/y：视觉/听觉模态活跃度（感知帧存在性）
        - vx/vy：模态活动度/触觉活跃度
        - energy：感知总能量（四模态归一）
        - attention：输入文本活跃度（_input_text 非空）
        - coherence：全局意识态相干性（L8 不可读→0.5 中性）
        - intent：意图强度（输入/上次预测置信派生）
        """
        percep = state.get("_perception") or {}
        vision = percep.get("vision") is not None
        audio = percep.get("audio") is not None
        touch = percep.get("touch") is not None
        text = bool(state.get("_input_text"))

        x = 0.5 if vision else 0.0
        y = 0.5 if audio else 0.0
        vx = min(1.0, sum(1 for k in ("vision", "audio", "touch")
                          if percep.get(k) is not None) / 3.0)
        vy = 0.5 if touch else 0.0
        energy = min(1.0, (x + y + vx + vy) / 2.0)

        # 全局意识态相干性（L8 不可读→0.5 中性）
        coherence = 0.5
        try:
            cons = state.get("cons_metrics") or state.get("consciousness_metrics")
            if cons and isinstance(cons, dict) and cons.get("coherence") is not None:
                coherence = min(1.0, max(0.0, float(cons["coherence"]) / 4.0))
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_extract_state 执行失败: %s", e)

        # 意图强度（输入文本优先，其次上次预测置信）
        prev = state.get("_world_prediction") or {}
        intent = 0.6 if text else 0.4 if prev.get("confidence") else 0.1

        return {"x": x, "y": y, "vx": vx, "vy": vy, "energy": energy,
                "attention": 0.7 if text else 0.3,
                "coherence": coherence, "intent": intent}

    # ── 动作决定：意图/感知上下文 → 动作类型 ──

    def _decide_action(self, state: Dict[str, Any]) -> str:
        if state.get("_input_text"):
            return "think"
        percep = state.get("_perception") or {}
        if percep.get("vision") is not None:
            return "look"
        return "wait"

    # ── 主接口：运行时推理主循环调用 ──

    def observe(self, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """运行时预测：状态采集 → 动作决定 → 统一预测入口 → world_prediction。

        每 interval_s（5Hz）执行一次；节流窗口内返回 None 不重复预测。
        L8：网关不可用/预测失败 → 降级返回 None，不 crash。
        """
        if not self.ok:
            return None
        now = time.time()
        if now - self._last_ts < self.interval_s:
            self._stats["throttled"] += 1
            return None
        self._last_ts = now
        self._stats["observe"] += 1
        try:
            gw = self._ensure_gateway()
            if gw is None or not getattr(gw, "ok", False):
                self._stats["degraded"] += 1
                return None
            svec = self._extract_state(state)
            act = self._decide_action(state)
            # [补丁34-卡尔曼落点1.1] 运行时观测源接线：采集到的运行时真实状态作
            # 卡尔曼观测，世界模型预测作先验 → 预测-校正闭环（协方差=不确定度量）
            kalman = None
            if bool(getattr(gw, "_kalman_ok", False)) \
                    and hasattr(gw, "predict_correct"):
                kc = gw.predict_correct(svec, act, observation=svec)
                if kc is not None and kc.get("covariance") is not None:
                    nxt = np.asarray(kc["next_state"], dtype=np.float64)
                    kalman = {
                        "uncertainty": kc.get("uncertainty"),
                        "prior_state": kc.get("prior_state"),
                        "gain_used": kc.get("gain_used", False),
                    }
                    self._kalman_hits += 1
                    self._kalman_uncertainty = float(kc.get("uncertainty") or 0.0)
                else:
                    nxt = None
            else:
                nxt = gw.predict_next(svec, act)
            if nxt is None:
                self._stats["degraded"] += 1
                return None
            pred = {
                "next_state": [float(v) for v in nxt],
                "action": act,
                "source": "matrix" if gw._matrix_ok else "rule",
                "confidence": float(0.6 if act in gw._wm.ACTION_EFFECTS else 0.3),
                "ts": now,
            }
            if kalman:
                pred["kalman"] = kalman
            state["_world_prediction"] = pred
            self._stats["predicted"] += 1
            return pred
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("世界模型运行时预测降级: %s", e)
            self._stats["degraded"] += 1
            return None

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        gw_ok = False
        kalman_ok = False
        gw = self._ensure_gateway()
        if gw is not None:
            gw_ok = bool(getattr(gw, "ok", False))
            kalman_ok = bool(getattr(gw, "_kalman_ok", False))
        return {
            "module": "WorldModelRuntimeBridge (Phase 10-补丁10 P0-1)",
            "ok": self.ok,
            "active": self.ok,
            "gateway_ok": gw_ok,
            "kalman_ok": kalman_ok,
            "kalman_hits": self._kalman_hits,
            "kalman_uncertainty": self._kalman_uncertainty,
            "state_dim": self.state_dim,
            "interval_s": self.interval_s,
            "stats": dict(self._stats),
            "detail": ("网关可用，运行时预测在岗"
                       + ("（卡尔曼闭环）" if kalman_ok else "（纯预测）")
                       if gw_ok else "网关不可用→降级(不预测)"),
        }
