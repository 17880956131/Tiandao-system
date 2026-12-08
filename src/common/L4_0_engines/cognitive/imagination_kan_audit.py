# -*- coding: utf-8 -*-
"""
想象力 KAN 可审计验证闭环 — Phase 10-补丁24-落点3（KAN 方案转正）

KAN 方案落点3：想象→预测→验证闭环可审计——把落点1 的 KAN 可解释预测函数挂到
想象力验证环节，实现"想象产物是否被可解释预测函数接受/拒绝"全程可审计。

设计（复用不重造）：
  - KanWorldModelBackend（落点1）作可解释预测内核：predict_next 预测产物声称的
    下一状态；explain 样条曲线=可审计输出
  - audit_transition(current_state, action, claimed_next)：KAN 预测 vs 产物声称
    转移的一致性距离 → accept/reject 判定（可解释：距离+曲线）
  - imagine_and_audit(prompt)：想象力闭环（ImaginationGateway.imagine）→ 宽容
    状态提取（探测 result 中的状态字段）→ audit_transition → 审计报告
  - fit_from_transitions：用转移对拟合 KAN（可解释预测函数随数据演化）

L8：想象力不可用/无状态字段/KAN 关闭 → 逐级降级不 crash。
L13：get_activation_report 报告审计统计/判定/样条曲线。
补丁方法论：本文件为新补丁模块；无原文件改动（独立闭环入口）。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("ImaginationKanAudit")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "cognitive",
                                    "imagination_kan_audit.yaml")


def _load_config() -> Dict[str, Any]:
    config_path = _DEFAULT_CONFIG_PATH
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("imagination_kan_audit", required=False)
        if routed:
            config_path = routed
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_config 执行失败: %s", e)
    try:
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("imagination_kan_audit", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("想象力 KAN 审计配置加载失败（用缺省）: %s", e)
    return {}


# 状态提取候选键（宽容探测想象产物中的 8 维状态/声称下一状态）
_STATE_KEYS = ("current_state", "state", "observation")
_NEXT_KEYS = ("next_state", "predicted_state", "simulated_state",
              "prediction", "outcome")
_ACTION_KEYS = ("action", "intended_action", "operation")


class ImaginationKanAudit(BaseSingleton):
    """想象→预测→验证 可审计闭环（KAN 可解释预测验证）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        if not self.enabled:
            self.failed_reason = "imagination_kan_audit.enabled=false（L8 降级）"
            logger.warning("想象力 KAN 审计未启用（配置关闭）")
            return
        try:
            self.audit_threshold = float(cfg.get("audit_threshold", 0.25))
            self._kan: Optional[Any] = None
            kan_cfg = cfg.get("kan", {}) or {}
            if bool(kan_cfg.get("enabled", True)):
                from common.L4_0_engines.cognitive.world_model_kan import (
                    KanWorldModelBackend,
                )
                self._kan = KanWorldModelBackend(
                    state_dim=int(kan_cfg.get("state_dim", 8)),
                    n_grid=int(kan_cfg.get("grid", 8)),
                    seed=int(kan_cfg.get("seed", 42)))
        except Exception as e:  # noqa: BLE001 — L8
            self.failed_reason = f"配置解析失败: {e}"
            logger.warning("想象力 KAN 审计配置解析失败: %s", e)
            return
        self._stats: Dict[str, int] = {"audit": 0, "accept": 0, "reject": 0,
                                       "fit": 0, "degraded": 0}
        self._last_audit: Optional[Dict[str, Any]] = None
        self.ok = True
        logger.info("想象力 KAN 审计激活: threshold=%.2f kan=%s",
                    self.audit_threshold, "可用" if self._kan else "关闭")

    # ── 核心审计：KAN 预测 vs 产物声称转移 ────────────────────────────

    def audit_transition(self, current_state: Any, action: Any,
                         claimed_next: Any) -> Dict[str, Any]:
        """可解释审计：KAN 预测下一状态 vs 产物声称下一状态的一致性

        KAN 不可用/enabled=false → L8 降级（verdict=not_evaluable，不 crash）。
        """
        if not self.ok:
            return {"action": action, "verdict": "not_evaluable",
                    "auditable": False, "reason": self.failed_reason}
        self._stats["audit"] += 1
        base = {"action": action,
                "verdict": "not_evaluable",
                "auditable": False}
        if self._kan is None:
            self._stats["degraded"] += 1
            return {**base, "reason": "kan_disabled"}
        try:
            s = np.asarray(current_state, dtype=np.float64).reshape(-1)
            n = np.asarray(claimed_next, dtype=np.float64).reshape(-1)
            if s.size < 2 or n.size < 2:
                self._stats["degraded"] += 1
                return {**base, "reason": "state_shape_invalid"}
            pred = self._kan.predict_next(s, action)
            if pred is None:
                self._stats["degraded"] += 1
                return {**base, "reason": "predict_failed"}
            pred = pred[: min(len(pred), len(n))]
            n = n[: len(pred)]
            dist = float(np.linalg.norm(pred - n))
            verdict = "accept" if dist <= self.audit_threshold else "reject"
            self._stats[verdict] += 1
            result = {
                "action": action,
                "verdict": verdict,
                "auditable": True,
                "distance": round(dist, 4),
                "threshold": self.audit_threshold,
                "predicted_next": [round(float(v), 4) for v in pred],
                "claimed_next": [round(float(v), 4) for v in n],
                "curve": self._kan.explain(),
            }
            self._last_audit = result
            return result
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.debug("想象力 KAN 审计降级: %s", e)
            return {**base, "reason": str(e)[:80]}

    # ── KAN 可解释预测函数训练 ───────────────────────────────────────

    def fit_from_transitions(self, states: Any, actions: Any,
                             nexts: Any, lr: float = 0.1,
                             iters: int = 300) -> Dict[str, Any]:
        """用转移对拟合 KAN（可解释预测函数随数据演化）"""
        if not self.ok or self._kan is None:
            return {"ok": False, "reason": "kan_disabled" if self.ok
                    else self.failed_reason}
        rep = self._kan.fit(states, actions, nexts, lr=lr, iters=iters)
        self._stats["fit"] += 1
        return {"ok": True, **rep}

    # ── 想象→预测→验证 闭环 ──────────────────────────────────────────

    def _find_state(self, obj: Any, depth: int = 0) -> Tuple[
            Optional[np.ndarray], Optional[Any], Optional[np.ndarray]]:
        """宽容探测：递归找 (state, action, claimed_next) 数值字段（L8 无则 None）"""
        if depth > 4 or not isinstance(obj, dict):
            return None, None, None
        state = action = nxt = None
        for k, v in obj.items():
            if state is None and any(kk in str(k).lower() for kk in _STATE_KEYS) \
                    and _is_numeric_vec(v):
                state = np.asarray(v, dtype=np.float64).reshape(-1)
            if nxt is None and any(kk in str(k).lower() for kk in _NEXT_KEYS) \
                    and _is_numeric_vec(v):
                nxt = np.asarray(v, dtype=np.float64).reshape(-1)
            if action is None and any(kk in str(k).lower() for kk in _ACTION_KEYS):
                action = v
        if state is not None and nxt is not None:
            return state, action, nxt
        for v in obj.values():
            s, a, n = self._find_state(v, depth + 1)
            if s is not None and n is not None:
                return s, a or action, n
        return None, None, None

    def imagine_and_audit(self, prompt: str,
                          mode: Optional[str] = None) -> Dict[str, Any]:
        """想象闭环：imagine → 状态提取 → KAN 可解释审计

        L8：想象力不可用 → ok=False；无状态字段 → only_imagine 降级。
        """
        if not self.ok:
            return {"ok": False, "audited": False, "reason": self.failed_reason}
        try:
            from common.L4_0_engines.cognitive.imagination.gateway import (
                ImaginationGateway,
            )
            result = ImaginationGateway().imagine(prompt, mode=mode)
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.debug("想象力 KAN 审计: 想象不可用(降级): %s", e)
            return {"ok": False, "audited": False, "reason": "imagination_failed"}
        if not result.get("ok"):
            self._stats["degraded"] += 1
            return {"ok": False, "audited": False,
                    "reason": result.get("error", "imagination_unavailable")}
        s, a, n = self._find_state(result.get("result"))
        if s is None or n is None:
            self._stats["degraded"] += 1
            return {"ok": True, "audited": False, "reason": "no_state_fields",
                    "imagine": result.get("mode")}
        audit = self.audit_transition(s, a, n)
        return {"ok": True, "audited": True,
                "imagine": result.get("mode"), "audit": audit}

    # ── L13 激活报告 ──────────────────────────────────────────────────

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "ImaginationKanAudit (Phase 10-补丁24-落点3)",
            "ok": self.ok,
            "enabled": self.enabled,
            "audit_threshold": getattr(self, "audit_threshold", 0.25),
            "kan": "可用" if self._kan is not None else "关闭",
            "call_stats": dict(getattr(self, "_stats", {})),
            "last_audit": self._last_audit,
            "failed_reason": self.failed_reason,
        }


def _is_numeric_vec(v: Any) -> bool:
    """值是否为数值序列（状态向量候选）"""
    if isinstance(v, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(v, dtype=np.float64)
            return arr.ndim == 1 and 2 <= arr.size <= 64
        except Exception as e:  # noqa: BLE001
            logger.warning("_is_numeric_vec 执行失败: %s", e)
            return False
    return False


__all__ = ["ImaginationKanAudit"]
