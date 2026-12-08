# -*- coding: utf-8 -*-
"""训练配额（TrainingQuota）— 步数/时长上限 + 阶梯告警 + 超限阻断

背景（2026-08-21 电脑端预做机制）：全脑训练此前无任何配额
（run_unified_step 步数完全由调度方驱动，无上限/时长/资源约束/早停）。
本组件提供"训练预算闸门"——配置驱动，默认 enabled=false 零回归。

配置（configs/services/training/unified_training.yaml training_quota 段）：
  enabled: false          # 默认关零回归
  max_steps: 100000       # 步数上限（0=不限）
  max_hours: 24.0         # 时长上限（0=不限）
  warn_ratios: [0.6, 0.8, 0.95]  # 阶梯告警阈值
  block_on_exceed: true   # 超限是否阻断后续训练步

用法（接线在调度方，如 serve_train_coordinator._tick 训练循环前）：
  q = TrainingQuota.get_instance()
  r = q.check(step, elapsed_h)   # {ok, ratio, warn_level, blocked, reason}
  blocked=True → 调度方停止训练循环（L8：配额不可用 → 放行零回归）

硬约束：配置驱动 / L8 优雅降级 / 不硬编码 / 复用单例模式。
"""

import logging
import time
import threading
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)


def _load_quota_config() -> Dict[str, Any]:
    """加载 unified_training.yaml 的 training_quota 段（L8：缺失/异常回退默认关）"""
    try:
        import yaml
        import os
        path = os.path.join("configs", "unified_training.yaml")
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg.get("training_quota") or {}
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_quota_config 执行失败: %s", e)
        return {}


class TrainingQuota:
    """训练预算闸门：步数/时长双维度上限 + 阶梯告警 + 超限阻断（默认关零回归）"""

    _instance: Optional['TrainingQuota'] = None
    _lock = threading.Lock()

    def __init__(self):
        cfg = _load_quota_config()
        self.enabled: bool = bool(cfg.get("enabled", False))
        self.max_steps: int = int(cfg.get("max_steps", 0) or 0)
        self.max_hours: float = float(cfg.get("max_hours", 0) or 0)
        self.warn_ratios: List[float] = [float(x) for x in cfg.get("warn_ratios", [0.6, 0.8, 0.95])]
        self.block_on_exceed: bool = bool(cfg.get("block_on_exceed", True))

        self._start_time: float = time.time()
        self._checks = 0
        self._blocked_count = 0
        self._last_warn_level = 0.0
        self._call_stats: Dict[str, int] = {"check": 0, "blocked": 0, "warn": 0}

    @classmethod
    def get_instance(cls) -> 'TrainingQuota':
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ── 配额判定 ──────────────────────────────────────────────

    def check(self, step: int, elapsed_h: Optional[float] = None) -> Dict[str, Any]:
        """步数/时长双维度判定：返回 {ok, ratio, warn_level, blocked, reason}

        ratio = max(步数比, 时长比)；超过 warn_ratios 阈值 → warn_level 升级；
        超过 1.0 → blocked（仅当 block_on_exceed 且 enabled）。
        L8：未启用 → 恒 ok（零回归）。
        """
        if not self.enabled:
            return {"ok": True, "ratio": 0.0, "warn_level": 0.0,
                    "blocked": False, "reason": "quota_disabled"}
        self._checks += 1
        self._call_stats["check"] += 1

        if elapsed_h is None:
            elapsed_h = (time.time() - self._start_time) / 3600.0

        ratios = []
        reasons = []
        if self.max_steps > 0:
            ratios.append(step / float(self.max_steps))
            reasons.append(f"steps {step}/{self.max_steps}")
        if self.max_hours > 0:
            ratios.append(elapsed_h / float(self.max_hours))
            reasons.append(f"hours {elapsed_h:.2f}/{self.max_hours}")

        ratio = max(ratios) if ratios else 0.0
        # 阶梯告警：取已超过的最高档
        warn_level = 0.0
        for w in sorted(self.warn_ratios):
            if ratio >= w:
                warn_level = w
        if warn_level > self._last_warn_level:
            self._last_warn_level = warn_level
            self._call_stats["warn"] += 1
            logger.warning("训练配额告警 %d%%: %s",
                           int(warn_level * 100), "; ".join(reasons))

        blocked = bool(self.block_on_exceed and ratio >= 1.0)
        if blocked:
            self._blocked_count += 1
            self._call_stats["blocked"] += 1
            logger.warning("训练配额超限，停止后续训练: %s", "; ".join(reasons))

        return {
            "ok": not blocked,
            "ratio": round(ratio, 4),
            "warn_level": warn_level,
            "blocked": blocked,
            "reason": "; ".join(reasons) if reasons else "no_limit",
        }

    # ── 报告 ──────────────────────────────────────────────────

    def get_activation_report(self) -> Dict[str, Any]:
        """L13 激活报告（配额状态 + 统计）"""
        return {
            "enabled": self.enabled,
            "max_steps": self.max_steps,
            "max_hours": self.max_hours,
            "warn_ratios": list(self.warn_ratios),
            "block_on_exceed": self.block_on_exceed,
            "checks": self._checks,
            "blocked_count": self._blocked_count,
            "last_warn_level": self._last_warn_level,
            "elapsed_h": round((time.time() - self._start_time) / 3600.0, 3),
            "call_stats": dict(self._call_stats),
        }
