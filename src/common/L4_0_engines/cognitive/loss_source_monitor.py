# -*- coding: utf-8 -*-
"""loss 源数值健康监控（LossSourceMonitor）— 系统论诊断③落地

问题（实锤）：run_unified_step 主链并 6-7 个 loss 源（e2e 语言/世界模型/
模态对齐/全脑前向/反思），各源只有最终合并值可观测——单源 NaN/持续 None/
降级异常静默混入总 loss，主 loss 含义漂移无法定位是哪个源（P80-R3 教训）。

方案（复用不重造）：
  - 复用 run_unified_step 既有 loss 并入点（不重造训练逻辑）
  - 各源并入处记录数值：值 / 窗口均值 / 贡献占比 / NaN·Inf 异常检测
  - 接入 runtime_health_report（⑦ 面板扩展）→ loss 源健康可观测可定位
  - 配置驱动（unified_training.yaml loss_source_monitor 段，默认关零回归）
  - L8：记录失败/异常值 → 计数不 crash 不阻塞训练
  - 诚实边界：只读监控不干预训练（不含任务加权——那是 ② TaskGoalWeighting）

接线：WholeBrainTrainingEngine.run_unified_step 各 loss 并入处调用 record()。
"""

from __future__ import annotations

import logging
import math
import os
from collections import deque
from typing import Any, Dict, Optional

logger = logging.getLogger("loss_source_monitor")

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))


class LossSourceMonitor:
    """loss 源数值健康监控（单例，懒加载）。

    与 TaskGoalWeighting 同层（认知引擎），复用 run_unified_step 并入点；
    只读监控不干预训练（L16 复用不重造 + 诚实边界）。
    """

    _instance: Optional["LossSourceMonitor"] = None

    @classmethod
    def get_instance(cls) -> "LossSourceMonitor":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """测试隔离：重置单例（下次 get_instance 重新加载配置）"""
        cls._instance = None

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._cfg: Dict[str, Any] = (config if config is not None
                                     else self._load_config())
        self._window = max(10, int(self._cfg.get("window", 50)))
        self._nan_check = bool(self._cfg.get("nan_check", True))
        self._sources: Dict[str, Dict[str, Any]] = {}

    def _load_config(self) -> Dict[str, Any]:
        """loss_source_monitor 配置段（unified_training.yaml，L8 缺失→空默认关）"""
        try:
            import yaml
            with open(os.path.join(_ROOT, "configs", "unified_training.yaml"),
                      "r", encoding="utf-8") as f:
                c = yaml.safe_load(f) or {}
            return c.get("loss_source_monitor") or {}
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("loss_source_monitor 配置加载失败(默认关): %s", str(e)[:80])
            return {}

    # ── 配置访问 ──

    @property
    def enabled(self) -> bool:
        return bool(self._cfg.get("enabled", False))

    # ── 核心：记录 ──

    def record(self, source: str, value: Any, ok: bool = True) -> None:
        """记录该源本次 loss 值。

        - 异常值（NaN/Inf）→ 标记 anomaly（nan_check 开启时）
        - 只保留最近 window 条（滑动窗口）
        - L8：任何异常只计数，不影响调用方（训练链路）
        """
        if not self.enabled:
            return
        try:
            entry = self._sources.setdefault(source, {
                "calls": 0, "ok": 0, "fail": 0, "anomaly": 0,
                "last_value": None, "history": deque(maxlen=self._window),
            })
            entry["calls"] += 1
            if not ok or value is None:
                entry["fail"] += 1
                return
            v = float(value)
            if self._nan_check and (math.isnan(v) or math.isinf(v)):
                entry["anomaly"] += 1
                entry["last_value"] = v
                return
            entry["ok"] += 1
            entry["last_value"] = v
            entry["history"].append(v)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("loss 源监控记录降级(忽略): %s", str(e)[:80])

    # ── 聚合报告 ──

    def report(self) -> Dict[str, Any]:
        """聚合各源健康：值 / 窗口均值 / 贡献占比 / 异常计数。

        贡献占比 = 该源窗口均值 / 全部源窗口均值之和（最近窗口）。
        L8：任一源不可读 → 该源跳过不阻断。
        """
        if not self.enabled:
            return {"enabled": False, "sources": {}}
        means = {}
        for src, e in self._sources.items():
            h = e.get("history") or []
            means[src] = float(sum(h) / len(h)) if h else None
        total = sum(v for v in means.values() if v is not None) or 0.0
        sources = {}
        for src, e in self._sources.items():
            m = means.get(src)
            sources[src] = {
                "calls": e["calls"],
                "ok": e["ok"],
                "fail": e["fail"],
                "anomaly": e["anomaly"],
                "last_value": e["last_value"],
                "window_mean": (round(m, 6) if m is not None else None),
                "contribution": (round(m / total, 4)
                                 if m is not None and total > 0 else 0.0),
            }
        return {"enabled": True, "sources": sources}

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告：配置 + 聚合（供健康面板/审计消费）"""
        r = self.report()
        r["config"] = dict(self._cfg)
        return r
