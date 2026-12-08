# -*- coding: utf-8 -*-
"""
BrainActivityMixin — 全脑神经活动流采集与可观察性（[P449] B1/B2/B5/B6）
=====================================================================
[P449] 大脑实时神经活动渲染 → 全脑可观察性落地。纯 Mixin 扩展
WholeBrainTrainingEngine（P145 规则 A：不建独立模块；P363：配置驱动）。

  B1 神经活动流采集器：训练步末聚合各组件归一化激活 + 认知协调报告
     + 安全哨兵状态 → 写入环形缓冲（供 dashboard 神经活动视图）。
  B2 脑区激活归一化/平滑层：各组件 loss 量纲不同 → 统一 0-1 尺度
     （min-max + EWMA 平滑，呼应 P430 weight_safety 量纲误判教训）。
  B5 认知负载仪表：归一化激活均值 + 涌现度 + 置信度 → 负载数据。
  B6 训练动态监视：weight_safety / behavior_safety / 回放 → 监视信号。

依赖主类持有：_load_yaml_config(), _trainable_components,
WeightSafetyMixin（get_weight_safety_status, _bs_state）。

配置段（unified_training.yaml: neural_activity）：
  enabled: false      # 默认关 = 零回归
  history_len: 200    # 活动流环形缓冲长度
  smooth_alpha: 0.3   # 激活 EWMA 平滑系数（0-1，越大越跟手）

创建时间：2026-10-02
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

_logger = logging.getLogger("BrainActivity")


class BrainActivityMixin:
    """全脑神经活动流 Mixin：采集 + 归一化 + 负载/监视查询。"""

    # ── 初始化（load_config 后调用）────────────────────

    def _init_neural_activity(self, cfg: Optional[Dict[str, Any]] = None):
        """读取 neural_activity 配置段，初始化活动流缓冲。"""
        if cfg is None:
            try:
                cfg = self._load_yaml_config() or {}
            except Exception as e:  # noqa: BLE001
                _logger.warning("_init_neural_activity 执行失败: %s", e)
                cfg = {}
        na = cfg.get("neural_activity", {}) or {}
        self._na_enabled: bool = bool(na.get("enabled", False))
        self._na_history_len: int = max(10, int(na.get("history_len", 200) or 200))
        self._na_smooth_alpha: float = float(na.get("smooth_alpha", 0.3) or 0.3)

        self._activity_history: List[Dict[str, Any]] = []
        self._na_activation_smooth: Dict[str, float] = {}
        self._na_anomalies: List[Dict[str, Any]] = []

        if self._na_enabled:
            _logger.info(
                "[P449] 神经活动流采集已启用: history_len=%d, smooth_alpha=%.2f",
                self._na_history_len, self._na_smooth_alpha,
            )

    # ── B2 归一化/平滑层 ──────────────────────────────

    def _normalize_activation(self, component_losses: Dict[str, Any]) -> Dict[str, float]:
        """把各组件 loss 归一到统一 0-1 尺度（EWMA 平滑）。

        语义：相对当前批次，loss 最高（最吃力/活跃）的脑区激活=1，最低=0。
        min-max 按组件独立运行 EMA 计算，避免跨组件量纲污染（P430 教训）。
        """
        out: Dict[str, float] = {}
        if not component_losses:
            return out
        smooth = dict(getattr(self, "_na_activation_smooth", {}))
        emas: Dict[str, float] = {}
        for name, loss in component_losses.items():
            if loss is None:
                continue
            try:
                loss = float(loss)
            except Exception as e:  # noqa: BLE001
                _logger.warning("_normalize_activation 执行失败: %s", e)
                continue
            alpha = self._na_smooth_alpha
            prev = smooth.get(name)
            ema = (alpha * loss + (1 - alpha) * prev) if prev is not None else loss
            smooth[name] = ema
            emas[name] = abs(ema)
        self._na_activation_smooth = smooth
        if not emas:
            return out
        lo, hi = min(emas.values()), max(emas.values())
        span = (hi - lo) or 1.0
        for name, e in emas.items():
            out[name] = round((e - lo) / span, 4)
        return out

    # ── B1 采集器 ─────────────────────────────────────

    def collect_neural_activity(
        self,
        component_losses: Dict[str, Any],
        coordination: Optional[Dict[str, Any]] = None,
        global_step: int = 0,
    ) -> Optional[Dict[str, Any]]:
        """训练步末采集神经活动快照，写入环形缓冲。

        Args:
            component_losses: {组件名: loss}（来自 unified_train_step）
            coordination: 认知协调报告（coordinate_p430_step 输出）
            global_step: 当前训练步

        Returns: 本步快照；未启用时返回 None（零回归，L8）。
        """
        if not getattr(self, "_na_enabled", False):
            return None
        act = self._normalize_activation(component_losses)
        safety = self._na_safety_snapshot()
        self._track_anomalies(safety)
        snap: Dict[str, Any] = {
            "step": int(global_step),
            "activations": act,
            "coordination": coordination or {},
            "safety": safety,
        }
        self._activity_history.append(snap)
        if len(self._activity_history) > self._na_history_len:
            self._activity_history = self._activity_history[-self._na_history_len:]
        return snap

    # ── B6 安全哨兵快照 ──────────────────────────────

    def _na_safety_snapshot(self) -> Dict[str, Any]:
        snap: Dict[str, Any] = {}
        if hasattr(self, "get_weight_safety_status"):
            try:
                snap["weight"] = self.get_weight_safety_status()
            except Exception as e:  # noqa: BLE001
                _logger.warning("_na_safety_snapshot 执行失败: %s", e)
                snap["weight"] = {}
        bs = getattr(self, "_bs_state", None)
        if bs is not None:
            bad = bs.get("bad", {}) or {}
            snap["anomalies"] = [k for k, v in bad.items() if v > 0]
        return snap

    def _track_anomalies(self, safety: Dict[str, Any]):
        anoms = safety.get("anomalies", [])
        if anoms:
            self._na_anomalies.append({"step": len(self._activity_history), "items": list(anoms)})
            if len(self._na_anomalies) > 20:
                self._na_anomalies = self._na_anomalies[-20:]

    # ── 查询接口（供 dashboard / HUD）──────────────────

    def get_neural_activity(self, limit: Optional[int] = None) -> Dict[str, Any]:
        """[P449 B1] 神经活动流（各组件归一化激活历史）。"""
        if not getattr(self, "_na_enabled", False):
            return {"enabled": False, "has_data": False, "steps": []}
        steps = self._activity_history
        if not steps:
            return {"enabled": True, "has_data": False, "steps": []}
        if limit:
            steps = steps[-int(limit):]
        return {"enabled": True, "has_data": True,
                "count": len(steps), "steps": steps}

    def get_neural_load(self) -> Dict[str, Any]:
        """[P449 B5] 认知负载仪表：激活均值 + 涌现度 + 置信度。"""
        if (not getattr(self, "_na_enabled", False)
                or not getattr(self, "_activity_history", None)):
            return {"cognitive_load": 0.0, "has_data": False}
        last = self._activity_history[-1]
        act = last.get("activations", {}) or {}
        coord = last.get("coordination", {}) or {}
        load = (sum(act.values()) / len(act)) if act else 0.0
        return {
            "cognitive_load": round(load, 4),
            "emergence": coord.get("emergence"),
            "confidence": coord.get("confidence"),
            "active_regions": list(act.keys()),
            "has_data": True,
        }

    def get_neural_topology(self) -> Dict[str, Any]:
        """[P449 B3] 全脑拓扑：脑区/组件激活节点 + 协同连接（激活乘积）。

        连接语义：两组件激活值乘积超过协同阈值 → 视为「协同活跃」边。
        """
        if (not getattr(self, "_na_enabled", False)
                or not getattr(self, "_activity_history", None)):
            return {"has_data": False, "nodes": [], "links": []}
        last = self._activity_history[-1]
        act = last.get("activations", {}) or {}
        nodes = [{"id": k, "activation": v, "group": self._na_region_group(k)}
                 for k, v in act.items()]
        links = []
        items = list(act.items())
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                na, va = items[i]
                nb, vb = items[j]
                w = round(va * vb, 4)
                if w > 0.0:  # 协同阈值（同向高激活 → 边）
                    links.append({"source": na, "target": nb, "weight": w})
        return {"has_data": True, "nodes": nodes, "links": links,
                "step": last.get("step")}

    def get_training_monitor(self) -> Dict[str, Any]:
        """[P449 B6] 训练动态监视：weight_safety + 异常 + 回放。"""
        out: Dict[str, Any] = {}
        if hasattr(self, "get_weight_safety_status"):
            try:
                out["weight_safety"] = self.get_weight_safety_status()
            except Exception as e:  # noqa: BLE001
                _logger.warning("get_training_monitor 执行失败: %s", e)
        out["anomalies"] = list(self._na_anomalies)
        out["replay_count"] = int(getattr(self, "_bb_replay_count", 0))
        out["rollback_count"] = int(getattr(self, "_ws_rollback_count", 0))
        return out

    # ── 辅助 ─────────────────────────────────────────

    def _na_region_group(self, comp_name: str) -> str:
        """组件名 → 粗略脑区分组（可视化用）。"""
        name = comp_name.lower()
        for region in ("vision", "audio", "language", "memory", "world",
                       "emotion", "motor", "touch", "reason", "knowledge"):
            if region in name:
                return region
        return "cognitive"
