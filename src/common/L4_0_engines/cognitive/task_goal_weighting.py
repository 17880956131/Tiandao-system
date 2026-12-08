# -*- coding: utf-8 -*-
"""系统级任务目标加权器（TaskGoalWeighting）— 系统论诊断②落地

问题（实锤）：run_unified_step 主链 4 路 loss 人为固定加权（wm+1.0 / ma+1.0 /
wb×0.5 / reflection×0.05）——无系统级任务判据决定"哪个能力当前是短板、
该给多少训练强度"，部分都对整体不整合（P91 教训）。

方案（复用不重造，衔接自然选择哲学）：
  - 复用 UtilitySignal（环境效用=唯一外部判据，已有 5 路效用源）
  - 映射：loss 源 ↔ 效用源（world_model→action_outcome / modality_align→
    hallucination / whole_brain→task_success / reflection→consistency）
  - 动态权重：w = 1 + strength*(1-u)，u=映射效用源均值
    → 效用低（短板）→ 权重高（补强）；效用高（稳定）→ 权重低（降噪）
  - 钳制 [weight_min, weight_max] 防训练震荡；e2e_language 恒 1.0 不映射
    （P80-R3 纪律：主任务恒走真实语料，不被其他任务稀释）
  - 配置驱动（unified_training.yaml task_goal 段，enabled=false 默认零回归）
  - L8：效用源缺失/异常 → 权重回退 1.0（原行为）

接线：WholeBrainTrainingEngine.run_unified_step 各 loss 并入处乘 weight_for(source)。
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger("task_goal")

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))

# 默认映射：loss 源 → 效用源（可被 yaml task_goal.mapping 覆盖）
_DEFAULT_MAPPING: Dict[str, str] = {
    "world_model": "action_outcome",   # 物理预测 ↔ 行动后果
    "modality_align": "hallucination", # 模态对齐 ↔ 幻觉率
    "whole_brain": "task_success",     # 全脑整合 ↔ 任务成功
    "reflection": "consistency",       # 反思监督 ↔ 自听一致
}


class TaskGoalWeighting:
    """任务效用驱动动态加权（单例，懒加载）。

    与 UtilitySignal 同层（认知引擎），复用其效用池；不新建效用源。
    只加"loss 源 ↔ 效用源 映射 + 动态权重调制"层（L16 复用不重造）。
    """

    _instance: Optional["TaskGoalWeighting"] = None

    @classmethod
    def get_instance(cls) -> "TaskGoalWeighting":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """测试隔离：重置单例（下次 get_instance 重新加载配置）"""
        cls._instance = None

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._stats: Dict[str, Any] = {
            "calls": 0, "degraded": 0, "last_weights": None}
        self._cfg: Dict[str, Any] = (config if config is not None
                                     else self._load_config())
        raw_map = self._cfg.get("mapping") or {}
        self._mapping: Dict[str, str] = dict(_DEFAULT_MAPPING)
        if isinstance(raw_map, dict):
            for k, v in raw_map.items():
                if isinstance(v, str) and v:
                    self._mapping[str(k)] = v

    def _load_config(self) -> Dict[str, Any]:
        """task_goal 配置段（unified_training.yaml，L8 缺失→空默认关）"""
        try:
            import yaml
            with open(os.path.join(_ROOT, "configs", "unified_training.yaml"),
                      "r", encoding="utf-8") as f:
                c = yaml.safe_load(f) or {}
            return c.get("task_goal") or {}
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("task_goal 配置加载失败(默认关): %s", str(e)[:80])
            return {}

    # ── 配置访问 ──

    @property
    def enabled(self) -> bool:
        return bool(self._cfg.get("enabled", False))

    def _strength(self) -> float:
        return max(0.0, float(self._cfg.get("strength", 0.5)))

    def _bounds(self) -> tuple:
        wmin = max(0.1, float(self._cfg.get("weight_min", 0.5)))
        wmax = max(wmin, float(self._cfg.get("weight_max", 2.0)))
        return (wmin, wmax)

    # ── 核心：动态权重 ──

    def weight_for(self, loss_source: str) -> float:
        """返回该 loss 源的动态权重（1.0 = 原行为零回归）。

        未启用 / 未映射 / 效用源无信号 / 异常 → 1.0（L8 回退原行为）。
        启用且映射：u = 映射效用源均值 → w = 1 + strength*(1-u)，
        钳制 [weight_min, weight_max]——效用低（短板）→ 权重高（补强）。
        """
        self._stats["calls"] += 1
        if not self.enabled:
            return 1.0
        mapped = self._mapping.get(loss_source)
        if not mapped:
            return 1.0
        try:
            from common.L4_0_engines.cognitive.utility_signal import UtilitySignal
            u = UtilitySignal.get_instance().source_mean(mapped)
            if u is None:
                return 1.0  # 效用源无信号 → 原行为
            w = 1.0 + self._strength() * (1.0 - u)
            wmin, wmax = self._bounds()
            return float(max(wmin, min(wmax, w)))
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.debug("task_goal 权重计算降级(回退 1.0): %s", str(e)[:80])
            return 1.0

    def all_weights(self) -> Dict[str, Any]:
        """全部映射源的当前权重 + 依据（供验证/健康面板）"""
        result: Dict[str, Dict[str, Any]] = {}
        for src, u_src in self._mapping.items():
            w = self.weight_for(src)
            u = None
            if self.enabled:
                try:
                    from common.L4_0_engines.cognitive.utility_signal import (
                        UtilitySignal)
                    u = UtilitySignal.get_instance().source_mean(u_src)
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("all_weights 执行失败: %s", e)
                    u = None
            result[src] = {"weight": w, "utility_source": u_src,
                           "utility": u}
        self._stats["last_weights"] = {k: round(v["weight"], 4)
                                       for k, v in result.items()}
        return result

    # ── 状态 ──

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告：配置 + 映射 + 统计（供健康面板/审计消费）"""
        return {
            "enabled": self.enabled,
            "config": dict(self._cfg),
            "mapping": dict(self._mapping),
            "stats": dict(self._stats),
        }
