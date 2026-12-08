# -*- coding: utf-8 -*-
"""天道守卫模块 — 三层防护: 监控 + 检查点 + 自愈恢复

对应用户分析的三类风险:
  monitor.py     WeightGuard — EMA平滑 + NaN/Inf检测 + 范数突变拒绝  (防熔断)
  checkpoint.py  CheckpointGuard — 自动快照 + 异常回滚 + 版本轮转     (熔断恢复)
  recovery.py    RecoveryOrchestrator — 健康检查 + 插件隔离 + 级联恢复  (防崩溃)

完整防护链:
  每次权重更新:
    WeightGuard.safe_update(W_old, W_new)
        ├─ NaN/Inf → 拒绝 + 记录异常
        ├─ 范数突变 >10× → 拒绝 + 记录异常
        └─ 正常 → EMA 平滑 (α=0.99) → CheckpointGuard.save(W_safe)

  连续5次异常:
    WeightGuard.needs_rollback()=True
        → RecoveryOrchestrator.auto_recover()
            → CheckpointGuard.rollback() → 加载最近正常快照

  天眼健康检查:
    HealthChecker.check(name, output)
        ├─ NaN输出 → UNHEALTHY
        ├─ 常量输出(方差<1e-6) → UNHEALTHY
        └─ 高熵(>8.0) → WARNING
    → RecoveryOrchestrator.plugin_recover(plugin_name, old_weights)

用法:
  from common.L4_0_engines.safety.guard import WeightGuard, CheckpointGuard, RecoveryOrchestrator

  wg = WeightGuard(ema_alpha=0.99)
  ckpt = CheckpointGuard("data/checkpoints/guard", max_snapshots=10)
  recovery = RecoveryOrchestrator(wg, ckpt)

  safe_w, report = wg.safe_update(W_old, W_new)
  if not report.anomaly:
      ckpt.save(safe_w, step=100)
  elif wg.needs_rollback():
      recovered = recovery.auto_recover(component_name="vision")
"""

from .monitor import WeightGuard, NormTracker, AnomalyReport
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from .checkpoint import CheckpointGuard, CheckpointSnapshot
from .recovery import (RecoveryOrchestrator, HealthChecker,
                          HealthStatus, ComponentHealth)

__all__ = [
    "WeightGuard", "NormTracker", "AnomalyReport",
    "CheckpointGuard", "CheckpointSnapshot",
    "RecoveryOrchestrator", "HealthChecker",
    "HealthStatus", "ComponentHealth",
]

