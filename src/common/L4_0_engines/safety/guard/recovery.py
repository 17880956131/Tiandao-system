from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.safety.health_recovery_types import HealthStatus, ComponentHealth
# -*- coding: utf-8 -*-
"""自愈编排器 — 健康检查 + 插件隔离 + 自动恢复

对应风险: 模型崩溃

核心逻辑:
  1. 天眼健康检查: 用已知测试样本验证输出是否合理
  2. 异常检测: 熵过高/常量输出/NaN输出 → 标记 unhealthy
  3. 自动恢复:
     - 插件级: 隔离(disable) → 重启 → 回退旧版本
     - 模块级: 权重回滚 → 重新加载
     - 系统级: 从最近检查点完全恢复

与其他模块联动的信号流:
  WeightGuard.needs_rollback() → RecoveryOrchestrator.auto_recover()
  CheckpointGuard.rollback()    → RecoveryOrchestrator.load_recovery_checkpoint()
  NormTracker warnings           → RecoveryOrchestrator.plugin_isolate()
"""

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("Recovery")


class HealthChecker(BaseModule):
    """天眼健康检查器

    用已知测试样本验证模块输出是否合理:
      - 熵过高 → 输出随机化 → 权重可能已损坏
      - 常量输出 → 梯度消失/权重死区
      - NaN 输出 → 数值不稳定
    """

    def __init__(self, max_entropy: float = 8.0,
                  min_variance: float = 1e-6,
                  max_consecutive_failures: int = 3):
        self._max_entropy = max_entropy
        self._min_variance = min_variance
        self._max_failures = max_consecutive_failures
        self._components: Dict[str, ComponentHealth] = {}
        self._test_inputs: Dict[str, np.ndarray] = {}

    def register_test_input(self, name: str, test_input: np.ndarray,
                             expected_range: Tuple[float, float] = None):
        self._test_inputs[name] = test_input
        self._components[name] = ComponentHealth(name=name)

    def check(self, name: str, output: np.ndarray) -> HealthStatus:
        """对单个组件执行健康检查

        Returns:
            HealthStatus
        """
        if name not in self._components:
            self._components[name] = ComponentHealth(name=name)

        comp = self._components[name]
        comp.last_check = time.time()

        # 检查1: NaN 检测
        nan_count = int(np.sum(np.isnan(output)))
        if nan_count > 0:
            comp.status = HealthStatus.UNHEALTHY
            comp.consecutive_failures += 1
            comp.message = f"NaN输出: {nan_count}个"
            return comp.status

        # 检查2: Inf 检测
        inf_count = int(np.sum(np.isinf(output)))
        if inf_count > 0:
            comp.status = HealthStatus.UNHEALTHY
            comp.consecutive_failures += 1
            comp.message = f"Inf输出: {inf_count}个"
            return comp.status

        # 检查3: 常量检测
        variance = float(np.var(output))
        if variance < self._min_variance:
            comp.status = HealthStatus.UNHEALTHY
            comp.consecutive_failures += 1
            comp.message = f"退化输出 (方差={variance:.2e})"
            return comp.status

        # 检查4: 熵检测 (对 softmax-like 输出)
        if output.ndim >= 2 and output.shape[-1] > 1:
            probs = np.abs(output) / (np.sum(np.abs(output), axis=-1, keepdims=True) + 1e-8)
            entropy = -np.sum(probs * np.log(probs + 1e-8), axis=-1).mean()
            if entropy > self._max_entropy:
                comp.status = HealthStatus.WARNING
                comp.consecutive_failures += 1
                comp.message = f"高熵 ({entropy:.1f})"
                return comp.status

        comp.status = HealthStatus.HEALTHY
        comp.consecutive_failures = 0
        comp.message = "正常"
        return comp.status

    def verify_component(self, name: str, forward_fn: Callable
                          ) -> Tuple[HealthStatus, np.ndarray]:
        """用注册的测试输入执行完整验证"""
        test_input = self._test_inputs.get(name)
        if test_input is None:
            return HealthStatus.HEALTHY, np.zeros(1)

        try:
            output = forward_fn(test_input)
            output = np.asarray(output)
            status = self.check(name, output)
            return status, output
        except Exception as e:
            comp = self._components.get(name, ComponentHealth(name=name))
            comp.status = HealthStatus.CRASHED
            comp.message = f"崩溃: {str(e)[:100]}"
            comp.consecutive_failures += 1
            self._components[name] = comp
            return HealthStatus.CRASHED, np.zeros(1)

    def get_unhealthy(self) -> List[str]:
        return [name for name, comp in self._components.items()
                 if comp.status in (HealthStatus.UNHEALTHY,
                                     HealthStatus.CRASHED)]

    def get_all_health(self) -> Dict[str, dict]:
        return {name: {"status": comp.status.value, "message": comp.message,
                        "failures": comp.consecutive_failures,
                        "last_check": comp.last_check}
                for name, comp in self._components.items()}


class RecoveryOrchestrator(BaseModule):
    """(P37 审计：项目共61个Orchestrator类。RecoveryOrchestrator是自动恢复编排器，四级恢复策略：L1拒绝+L2隔离重试+L3回滚+L4系统恢复。)
    自动恢复编排器

    级联恢复:
      Level 1: 拒绝单次更新 (WeightGuard)
      Level 2: 隔离插件 + 重试
      Level 3: 权重回滚 (CheckpointGuard)
      Level 4: 系统级恢复 (重新加载精炼版本)
    """

    def __init__(self, weight_guard, checkpoint_guard,
                  health_checker: HealthChecker = None):
        self.weight_guard = weight_guard
        self.checkpoint_guard = checkpoint_guard
        self.health_checker = health_checker or HealthChecker()
        self._isolated_plugins: set = set()
        self._recovery_log: List[dict] = []

    def auto_recover(self, component_name: str = "",
                      current_weights: Dict[str, np.ndarray] = None
                      ) -> dict:
        """自动恢复 — 逐级尝试

        Returns:
            {action, success, weights, message}
        """
        self._recovery_log.append({
            "time": time.time(),
            "component": component_name,
            "action": "attempting",
        })

        # Level 1: 拒绝异常更新 (守护已做)
        if current_weights and self.weight_guard.needs_rollback():
            self._recovery_log[-1]["action"] = "rollback_weight_guard"
            recovered, snap_id = self.checkpoint_guard.rollback()
            if recovered:
                self.weight_guard.reset_anomaly_counter()
                return {
                    "action": "WeightGuard rollback",
                    "success": True,
                    "weights": recovered,
                    "snapshot": snap_id,
                    "message": f"回滚到 {snap_id} (连续异常触发)",
                }

        # Level 2: 插件隔离
        if component_name and component_name not in self._isolated_plugins:
            self._isolated_plugins.add(component_name)
            self._recovery_log[-1]["action"] = "isolate_plugin"
            logger.warning("插件已隔离: %s", component_name)
            return {
                "action": "isolate_plugin",
                "success": True,
                "weights": current_weights,
                "message": f"已隔离 {component_name}",
            }

        # Level 3: 健康检查驱动回滚
        if self.health_checker:
            unhealthy = self.health_checker.get_unhealthy()
            if unhealthy or component_name in unhealthy:
                recovered, snap_id = self.checkpoint_guard.rollback()
                if recovered:
                    return {
                        "action": "HealthCheck rollback",
                        "success": True,
                        "weights": recovered,
                        "snapshot": snap_id,
                        "message": f"健康检查失败 → 回滚到 {snap_id}",
                    }

        # Level 4: 系统级恢复
        snapshots = self.checkpoint_guard.list_snapshots()
        if snapshots:
            recovered = self.checkpoint_guard.load(snapshots[0]["snapshot_id"])
            if recovered:
                return {
                    "action": "system_recovery",
                    "success": True,
                    "weights": recovered,
                    "snapshot": snapshots[0]["snapshot_id"],
                    "message": f"系统级恢复: {snapshots[0]['snapshot_id']}",
                }

        return {
            "action": "failed",
            "success": False,
            "weights": current_weights,
            "message": "所有恢复级别均失败",
        }

    def plugin_recover(self, plugin_name: str,
                        old_version_weights: Dict[str, np.ndarray] = None
                        ) -> dict:
        """恢复单个插件 — 回退到旧版本"""
        if plugin_name in self._isolated_plugins:
            self._isolated_plugins.discard(plugin_name)

        if old_version_weights:
            logger.info("插件 %s 已恢复 (回退旧版本)", plugin_name)
            return {
                "action": "plugin_rollback",
                "success": True,
                "weights": old_version_weights,
                "message": f"已回退 {plugin_name} 到旧版本",
            }

        logger.warning("插件 %s 重新加入 (无旧版本)", plugin_name)
        return {
            "action": "plugin_rejoin",
            "success": True,
            "message": f"{plugin_name} 重新加入",
        }

    def isolate(self, component_name: str) -> bool:
        """显式隔离一个组件（热重建前需要知道隔离清单）"""
        if component_name in self._isolated_plugins:
            return False
        self._isolated_plugins.add(component_name)
        self._recovery_log.append({
            "time": time.time(),
            "component": component_name,
            "action": "isolate_plugin",
        })
        return True

    def list_isolated(self) -> List[str]:
        return list(self._isolated_plugins)

    def rebuild_if_idle(self, idle: bool = True, component_name: str = "",
                        force: bool = False) -> dict:
        """空闲时热重建被隔离组件（对齐 FreeToken scheduler.rebuild_cache）

        非破坏性：仅在系统空闲时把隔离组件重新挂载，并从最新快照无损重载，
        不触发级联回滚。系统繁忙时跳过，避免抢占计算资源。
        """
        if not idle:
            return {
                "action": "skipped_busy",
                "success": False,
                "message": "系统繁忙, 跳过空闲热重建",
            }

        targets = list(self._isolated_plugins)
        if component_name:
            targets = [component_name] if component_name in self._isolated_plugins else []

        if not targets:
            return {
                "action": "no_rebuild_needed",
                "success": True,
                "message": "无隔离组件, 无需热重建",
            }

        snapshot_id = None
        weights = None
        if self.checkpoint_guard:
            snapshot_id = self.checkpoint_guard.get_latest_snapshot_id()
            if snapshot_id:
                weights = self.checkpoint_guard.load(snapshot_id)

        rebuilt = []
        for comp in targets:
            self._isolated_plugins.discard(comp)
            rebuilt.append(comp)

        self._recovery_log.append({
            "time": time.time(),
            "action": "hot_rebuild",
            "components": rebuilt,
            "snapshot": snapshot_id,
        })
        return {
            "action": "hot_rebuild",
            "success": True,
            "components": rebuilt,
            "weights": weights,
            "snapshot": snapshot_id,
            "message": f"空闲热重建 {len(rebuilt)} 组件 ({'、'.join(rebuilt)})"
                       + (f" @ {snapshot_id}" if snapshot_id else ""),
        }

    def get_recovery_log(self, n: int = 20) -> List[dict]:
        return self._recovery_log[-n:]

    def get_status(self) -> dict:
        return {
            "isolated_plugins": list(self._isolated_plugins),
            "weight_guard_anomalies": self.weight_guard.get_stats()["consecutive_anomalies"],
            "checkpoint_snapshots": self.checkpoint_guard.get_stats()["snapshots"],
            "health": self.health_checker.get_all_health() if self.health_checker else {},
            "recovery_attempts": len(self._recovery_log),
        }
