# -*- coding: utf-8 -*-
"""
WorkflowRegistry - 工作流技能注册表

动态管理所有脑区工作流 Skill，支持:
  - register / unregister: 注册/注销 Skill 工厂
  - activate / deactivate: 激活/停用 Skill（实例化+注册到脑区）
  - execute: 执行已激活的 Skill
  - forget: 遗忘机制（基于执行频率、成功率、内存压力）
  - get_activation_report: 激活状态报告（用户硬约束）

设计文档: docs/design/脑区工作流动态扩展专项方案.md 第三章 3.2 节

硬约束合规:
  - 动态激活+优雅降级：单个 Skill 激活失败不影响其他 Skill（L13）
  - 激活状态报告：get_activation_report 记录所有 Skill 状态（用户硬约束）
  - 失败模块记日志+失败原因：activate 失败记录原因（用户硬约束）
  - 所有接线规则包含 priority：Skill 按 PRIORITY 排序激活（L18）
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Type

from common.L3_0_base import BaseModule
from common.L4_0_engines.modeling.workflow.skill_base import WorkflowSkill

logger = logging.getLogger(__name__)


class WorkflowRegistry(BaseModule):
    """工作流技能注册表 — 动态管理所有脑区工作流

    三层状态:
      _skill_factories: 已注册的 Skill 类（延迟实例化，不占资源）
      _active_skills:   已激活的 Skill 实例（占用资源，可执行）
      _activation_log:  激活/停用事件日志（用于审计）

    用法:
        registry = WorkflowRegistry()

        # 注册
        registry.register(BuilderReviewerSkill)

        # 激活（实例化+注册到脑区）
        registry.activate("builder_reviewer", corpus_callosum, hemispheres)

        # 执行
        result = registry.execute("builder_reviewer", input_data)

        # 停用（释放资源）
        registry.deactivate("builder_reviewer")

        # 激活状态报告
        report = registry.get_activation_report()
    """

    # ── 遗忘机制阈值（可配置）──────────────────────────────────
    DEFAULT_INACTIVE_DAYS = 30         # 30天未执行 → 自动停用
    DEFAULT_LOW_SUCCESS_RATE = 0.2     # 成功率 < 20% → 标记待优化
    DEFAULT_MEMORY_PRESSURE = 0.8      # 内存压力 > 80% → LRU 停用

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(name="WorkflowRegistry", config=config or {})

        # 已注册的 Skill 工厂（skill_id → Skill 类）
        self._skill_factories: Dict[str, Type[WorkflowSkill]] = {}

        # Skill 默认 config（skill_id → config dict）
        # 注册时可通过 default_config 注入依赖（如 assembler 引用），
        # 实例化时合并到 Skill 的 config 中，避免 Skill 与底层模块循环依赖
        self._skill_default_configs: Dict[str, Dict[str, Any]] = {}

        # 已激活的 Skill 实例（skill_id → 实例）
        # 用 OrderedDict 实现 LRU：最近访问的移到尾部
        self._active_skills: "OrderedDict[str, WorkflowSkill]" = OrderedDict()

        # 激活失败记录（skill_id → 失败原因）
        self._activation_failures: Dict[str, str] = {}

        # 激活/停用事件日志（最近 N 条）
        self._activation_log: List[Dict[str, Any]] = []
        self._log_max_size = 200

        # 遗忘机制阈值（从 config 读取，默认值见类属性）
        cfg = config or {}
        self.inactive_threshold_sec = (
            cfg.get("inactive_days", self.DEFAULT_INACTIVE_DAYS) * 86400
        )
        self.low_success_rate = cfg.get(
            "low_success_rate", self.DEFAULT_LOW_SUCCESS_RATE
        )
        self.memory_pressure_threshold = cfg.get(
            "memory_pressure", self.DEFAULT_MEMORY_PRESSURE
        )

    # ── 注册 / 注销 ──────────────────────────────────

    def register(
        self,
        skill_class: Type[WorkflowSkill],
        auto_activate: bool = False,
        corpus_callosum: Any = None,
        hemispheres: Optional[Dict[str, Any]] = None,
        default_config: Optional[Dict[str, Any]] = None,
    ) -> str:
        """注册 Skill 类（不实例化，不占资源）

        Args:
            skill_class: WorkflowSkill 的子类
            auto_activate: 是否立即激活（需提供 corpus_callosum 和 hemispheres）
            corpus_callosum: 自动激活时传入
            hemispheres: 自动激活时传入
            default_config: 可选，注册时绑定的默认 config；
                实例化时合并到 Skill 的 config 中，用于依赖注入
                （如 {"assembler": self} 让 Skill 调用底层模块）

        Returns:
            skill_id；注册失败返回空字符串
        """
        skill_id = skill_class.SKILL_ID
        if not skill_id:
            logger.error(
                f"[WorkflowRegistry] 注册失败 — "
                f"{skill_class.__name__} 缺少 SKILL_ID"
            )
            return ""

        if skill_id in self._skill_factories:
            logger.warning(
                f"[WorkflowRegistry] Skill {skill_id} 已注册，覆盖旧工厂"
            )

        self._skill_factories[skill_id] = skill_class
        if default_config:
            self._skill_default_configs[skill_id] = dict(default_config)
        else:
            self._skill_default_configs.pop(skill_id, None)

        logger.info(
            f"[WorkflowRegistry] 已注册 Skill: {skill_id} "
            f"({skill_class.__name__} v{skill_class.SKILL_VERSION}, "
            f"type={skill_class.SKILL_TYPE}, priority={skill_class.PRIORITY})"
        )

        if auto_activate:
            self.activate(skill_id, corpus_callosum, hemispheres or {})

        return skill_id

    def unregister(self, skill_id: str) -> bool:
        """注销 Skill（先停用再移除工厂）

        Args:
            skill_id: Skill 标识

        Returns:
            True 表示注销成功
        """
        if skill_id not in self._skill_factories:
            logger.warning(
                f"[WorkflowRegistry] 注销失败 — Skill {skill_id} 未注册"
            )
            return False

        # 先停用（释放资源）
        if skill_id in self._active_skills:
            self.deactivate(skill_id)

        # 再移除工厂和默认 config
        self._skill_factories.pop(skill_id, None)
        self._skill_default_configs.pop(skill_id, None)
        self._activation_failures.pop(skill_id, None)
        logger.info(f"[WorkflowRegistry] 已注销 Skill: {skill_id}")
        return True

    # ── 激活 / 停用 ──────────────────────────────────

    def activate(
        self,
        skill_id: str,
        corpus_callosum: Any,
        hemispheres: Dict[str, Any],
    ) -> bool:
        """激活 Skill（实例化+注册到脑区）

        Args:
            skill_id: Skill 标识
            corpus_callosum: 胼胝体实例
            hemispheres: 半球字典

        Returns:
            True 表示激活成功；False 表示失败（已记日志）
        """
        if skill_id in self._active_skills:
            logger.debug(
                f"[WorkflowRegistry] Skill {skill_id} 已激活，跳过"
            )
            return True

        factory = self._skill_factories.get(skill_id)
        if factory is None:
            reason = f"Skill {skill_id} 未注册"
            logger.warning(f"[WorkflowRegistry] {reason}")
            self._activation_failures[skill_id] = reason
            self._log_event(skill_id, "activate_failed", reason)
            return False

        # 实例化（合并注册时绑定的 default_config）
        try:
            merged_config = dict(self._skill_default_configs.get(skill_id, {}))
            skill = factory(config=merged_config)
        except Exception as e:
            reason = f"实例化异常: {e}"
            logger.error(
                f"[WorkflowRegistry] Skill {skill_id} {reason}",
                exc_info=True,
            )
            self._activation_failures[skill_id] = reason
            self._log_event(skill_id, "activate_failed", reason)
            return False

        # 激活
        if not skill.activate(corpus_callosum, hemispheres):
            reason = skill._last_failure_reason or "activate 返回 False"
            self._activation_failures[skill_id] = reason
            self._log_event(skill_id, "activate_failed", reason)
            return False

        # 加入激活字典（LRU 尾部）
        self._active_skills[skill_id] = skill
        self._activation_failures.pop(skill_id, None)
        self._log_event(skill_id, "activated")
        return True

    def deactivate(self, skill_id: str) -> bool:
        """停用 Skill（释放资源）"""
        skill = self._active_skills.pop(skill_id, None)
        if skill is None:
            logger.debug(
                f"[WorkflowRegistry] Skill {skill_id} 未激活，deactivate 空操作"
            )
            return True

        ok = skill.deactivate()
        self._log_event(skill_id, "deactivated" if ok else "deactivate_failed")
        return ok

    def touch(self, skill_id: str) -> None:
        """更新 Skill 的 LRU 位置（最近访问移到尾部）"""
        if skill_id in self._active_skills:
            self._active_skills.move_to_end(skill_id)

    # ── 执行 ──────────────────────────────────

    def execute(self, skill_id: str, input_data: Any) -> Any:
        """执行指定 Skill

        Args:
            skill_id: Skill 标识
            input_data: 输入数据

        Returns:
            Skill 输出；未激活或执行失败返回 None
        """
        skill = self._active_skills.get(skill_id)
        if skill is None:
            logger.warning(
                f"[WorkflowRegistry] Skill {skill_id} 未激活，拒绝执行"
            )
            return None

        # 更新 LRU
        self.touch(skill_id)
        return skill.execute(input_data)

    def execute_all(
        self,
        input_data: Any,
        sorted_by_priority: bool = True,
    ) -> Dict[str, Any]:
        """按优先级顺序执行所有已激活的 Skill（用于流水线编排）

        Args:
            input_data: 输入数据（链式传递：上一 Skill 输出 → 下一 Skill 输入）
            sorted_by_priority: 是否按 PRIORITY 排序（数字小先执行）

        Returns:
            {skill_id: 输出} 字典
        """
        items = list(self._active_skills.items())
        if sorted_by_priority:
            items.sort(key=lambda kv: kv[1].PRIORITY)

        results: Dict[str, Any] = {}
        current = input_data
        for sid, skill in items:
            out = skill.execute(current)
            results[sid] = out
            # 链式传递：上一 Skill 的输出作为下一 Skill 的输入
            if out is not None:
                current = out
        return results

    # ── 查询 ──────────────────────────────────

    def list_registered(self) -> List[str]:
        """列出所有已注册 Skill ID"""
        return list(self._skill_factories.keys())

    def list_active(self) -> List[str]:
        """列出所有已激活 Skill ID"""
        return list(self._active_skills.keys())

    def get_skill(self, skill_id: str) -> Optional[WorkflowSkill]:
        """获取已激活的 Skill 实例"""
        return self._active_skills.get(skill_id)

    def is_active(self, skill_id: str) -> bool:
        return skill_id in self._active_skills

    def get_skill_info(self, skill_id: str) -> Optional[Dict[str, Any]]:
        """获取 Skill 元信息（不需要激活）"""
        factory = self._skill_factories.get(skill_id)
        if factory is None:
            return None
        return {
            "skill_id": factory.SKILL_ID,
            "skill_name": factory.SKILL_NAME,
            "version": factory.SKILL_VERSION,
            "type": factory.SKILL_TYPE,
            "layer": factory.SKILL_LAYER,
            "priority": factory.PRIORITY,
            "required_hemispheres": list(factory.REQUIRED_HEMISPHERES),
            "required_tracts": list(factory.REQUIRED_TRACTS),
            "active": skill_id in self._active_skills,
        }

    # ── 激活状态报告（用户硬约束）──────────────────────────

    def get_activation_report(self) -> Dict[str, Any]:
        """获取激活状态报告

        合规: 用户硬约束 — 必须包含激活模块、失败模块、失败原因、调用统计
        """
        active_details = []
        for sid, skill in self._active_skills.items():
            active_details.append(skill.get_status())

        # 失败模块清单
        failed_details = []
        for sid, reason in self._activation_failures.items():
            failed_details.append({
                "skill_id": sid,
                "failure_reason": reason,
                "registered": sid in self._skill_factories,
            })

        # 调用统计
        total_exec = sum(s._execution_count for s in self._active_skills.values())
        total_success = sum(s._success_count for s in self._active_skills.values())
        total_failure = sum(s._failure_count for s in self._active_skills.values())

        return {
            "registered_count": len(self._skill_factories),
            "active_count": len(self._active_skills),
            "failed_count": len(self._activation_failures),
            "active_skills": active_details,
            "failed_skills": failed_details,
            "call_statistics": {
                "total_executions": total_exec,
                "total_successes": total_success,
                "total_failures": total_failure,
                "overall_success_rate": (
                    round(total_success / total_exec, 4)
                    if total_exec > 0 else 0.0
                ),
            },
            "recent_events": self._activation_log[-20:],
        }

    # ── 遗忘机制 ──────────────────────────────────

    def forget_inactive(self, threshold_sec: Optional[float] = None) -> List[str]:
        """停用长时间未执行的 Skill

        Args:
            threshold_sec: 阈值秒数；None 用默认值

        Returns:
            被停用的 skill_id 列表
        """
        threshold = threshold_sec or self.inactive_threshold_sec
        now = time.time()
        deactivated: List[str] = []
        for sid in list(self._active_skills.keys()):
            skill = self._active_skills.get(sid)
            if skill is None:
                continue
            if skill._last_executed_at == 0:
                # 从未执行过：检查激活时间（用 _stats.created_at 近似）
                continue
            if (now - skill._last_executed_at) > threshold:
                logger.info(
                    f"[WorkflowRegistry] 遗忘机制: 停用 {sid} "
                    f"(已 {int((now - skill._last_executed_at)/86400)} 天未执行)"
                )
                self.deactivate(sid)
                deactivated.append(sid)
        return deactivated

    def forget_low_success(self, threshold: Optional[float] = None) -> List[str]:
        """标记成功率持续低的 Skill 为"待优化"

        不会直接停用，仅返回需优化的 skill_id 列表，
        供 SelfOptimizingWorkflowExecutor 进一步处理。

        Args:
            threshold: 成功率阈值；None 用默认值

        Returns:
            待优化的 skill_id 列表
        """
        thr = threshold if threshold is not None else self.low_success_rate
        to_optimize: List[str] = []
        for sid, skill in self._active_skills.items():
            if skill._execution_count < 5:
                continue  # 样本不足，跳过
            rate = skill._success_count / skill._execution_count
            if rate < thr:
                to_optimize.append(sid)
                logger.info(
                    f"[WorkflowRegistry] 待优化: {sid} "
                    f"(成功率 {rate:.2%} < {thr:.2%})"
                )
        return to_optimize

    def forget_lru(self, memory_pressure: Optional[float] = None) -> List[str]:
        """按 LRU 策略停用最久未用的 Skill（应对内存压力）

        Args:
            memory_pressure: 当前内存压力 0-1；None 用默认阈值

        Returns:
            被停用的 skill_id 列表
        """
        pressure = memory_pressure if memory_pressure is not None else 0.0
        if pressure < self.memory_pressure_threshold:
            return []

        # LRU：头部最久未用
        if not self._active_skills:
            return []
        sid, skill = self._active_skills.popitem(last=False)
        logger.info(
            f"[WorkflowRegistry] 内存压力 {pressure:.2%}，LRU 停用 {sid}"
        )
        # 直接调用 skill.deactivate() 释放资源（已从 _active_skills 弹出）
        try:
            skill.deactivate()
        except Exception as e:
            logger.warning(
                f"[WorkflowRegistry] LRU 停用 {sid} 时 deactivate 异常: {e}"
            )
        self._log_event(sid, "deactivated_lru")
        return [sid]

    # ── 内部工具 ──────────────────────────────────

    def _log_event(
        self,
        skill_id: str,
        event: str,
        reason: Optional[str] = None,
    ) -> None:
        """记录激活/停用事件"""
        entry = {
            "timestamp": time.time(),
            "skill_id": skill_id,
            "event": event,
        }
        if reason:
            entry["reason"] = reason
        self._activation_log.append(entry)
        if len(self._activation_log) > self._log_max_size:
            self._activation_log.pop(0)

    # ── 组合 Skill 便捷方法（Phase 4）──────────────────────────

    def register_composite(
        self,
        composite_id: str,
        plan: Any,
        name: str = "",
        version: str = "1.0.0",
        auto_activate: bool = False,
        corpus_callosum: Any = None,
        hemispheres: Optional[Dict[str, Any]] = None,
    ) -> str:
        """注册组合 Skill（便捷方法，动态生成子类）

        Args:
            composite_id: 组合 Skill ID
            plan: OrchestrationPlan 编排计划
            name: 人类可读名
            version: 版本号
            auto_activate: 是否自动激活
            corpus_callosum: 自动激活时传入
            hemispheres: 自动激活时传入

        Returns:
            skill_id；失败返回空字符串
        """
        try:
            from common.L4_0_engines.modeling.workflow.composite.base import CompositeSkill

            cls = type(
                f"CompositeSkill_{composite_id}",
                (CompositeSkill,),
                {
                    "SKILL_ID": composite_id,
                    "SKILL_NAME": name or composite_id,
                    "SKILL_VERSION": version,
                    "SKILL_TYPE": CompositeSkill.SKILL_TYPE_COMPOSITE,
                },
            )

            # 用闭包注入 plan
            original_init = cls.__init__

            def __init_with_plan(self, config=None, _plan=plan, _orig=original_init):
                _orig(self, plan=_plan, config=config)

            cls.__init__ = __init_with_plan

            return self.register(
                cls,
                auto_activate=auto_activate,
                corpus_callosum=corpus_callosum,
                hemispheres=hemispheres,
                default_config={"registry": self},
            )
        except Exception as e:
            logger.error(
                f"[WorkflowRegistry] 注册组合 Skill {composite_id} 失败: {e}",
                exc_info=True,
            )
            return ""

    def load_composites_from_yaml(
        self,
        config_path: Optional[str] = None,
        auto_activate: bool = False,
        corpus_callosum: Any = None,
        hemispheres: Optional[Dict[str, Any]] = None,
    ) -> int:
        """从 YAML 文件加载并注册所有组合 Skill

        Args:
            config_path: YAML 配置文件路径；None 用默认路径
            auto_activate: 是否自动激活
            corpus_callosum: 自动激活时传入
            hemispheres: 自动激活时传入

        Returns:
            成功注册的数量
        """
        try:
            from common.L4_0_engines.modeling.workflow.composite.loader import (
                CompositeSkillLoader,
            )
            loader = CompositeSkillLoader(config_path)
            loader.load()
            return loader.register_all(
                self,
                auto_activate=auto_activate,
                corpus_callosum=corpus_callosum,
                hemispheres=hemispheres,
            )
        except Exception as e:
            logger.warning(
                f"[WorkflowRegistry] 加载组合 Skill YAML 失败: {e}",
                exc_info=True,
            )
            return 0

    def get_composite_report(self) -> Dict[str, Any]:
        """获取组合 Skill 专项报告

        返回所有已注册的组合 Skill 及其子 Skill 执行统计。
        """
        composite_details = []
        for sid, skill in self._active_skills.items():
            info = self.get_skill_info(sid) or {}
            if info.get("type") != "composite":
                continue
            status = skill.get_status() if hasattr(skill, "get_status") else {}
            composite_details.append({
                "skill_id": sid,
                "skill_name": info.get("skill_name", sid),
                "collaboration_type": status.get("collaboration_type", "unknown"),
                "sub_skill_count": status.get("sub_skill_count", 0),
                "sub_skill_ids": status.get("sub_skill_ids", []),
                "sub_skill_stats": status.get("sub_skill_stats", {}),
                "low_performers": (
                    skill.get_low_performing_sub_skills()
                    if hasattr(skill, "get_low_performing_sub_skills") else []
                ),
            })

        return {
            "composite_count": len(composite_details),
            "composites": composite_details,
        }

    def optimize_composites(self, threshold: float = 0.3) -> Dict[str, List[str]]:
        """优化组合 Skill — 标记低性能子 Skill 供降级

        遍历所有已激活的组合 Skill，获取其低性能子 Skill 列表，
        可用于后续的自优化决策（如停用或重组）。

        Args:
            threshold: 成功率阈值

        Returns:
            {composite_id: [低性能子 skill_id 列表]}
        """
        result: Dict[str, List[str]] = {}
        for sid, skill in self._active_skills.items():
            if not hasattr(skill, "get_low_performing_sub_skills"):
                continue
            try:
                low_performers = skill.get_low_performing_sub_skills(threshold)
                if low_performers:
                    result[sid] = low_performers
                    logger.info(
                        f"[WorkflowRegistry] 组合 Skill {sid} 低性能子 Skill: "
                        f"{low_performers}"
                    )
            except Exception as e:
                logger.debug(
                    f"[WorkflowRegistry] 获取 {sid} 低性能子 Skill 失败: {e}"
                )
        return result

    def run_forget_cycle(
        self,
        memory_pressure: Optional[float] = None,
        inactive_threshold_sec: Optional[float] = None,
        low_success_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """统一遗忘周期 — 整合三种遗忘策略 + 组合 Skill 优化

        应在系统空闲或定期调度时调用，执行完整的遗忘+优化流程：
          1. forget_inactive: 停用长时间未执行的 Skill
          2. forget_low_success: 标记成功率低的 Skill（供自优化）
          3. forget_lru: 内存压力时 LRU 停用
          4. optimize_composites: 标记组合 Skill 中的低性能子 Skill

        设计文档: docs/design/脑区工作流动态扩展专项方案.md 第八章 Phase 4

        Args:
            memory_pressure: 可选，当前内存压力 0-1
            inactive_threshold_sec: 可选，未执行阈值秒数
            low_success_threshold: 可选，低成功率阈值

        Returns:
            遗忘周期报告
        """
        report: Dict[str, Any] = {
            "timestamp": time.time(),
            "deactivated_inactive": [],
            "low_success_skills": [],
            "deactivated_lru": [],
            "composite_low_performers": {},
        }

        # 1. 停用长时间未执行的 Skill
        try:
            report["deactivated_inactive"] = self.forget_inactive(
                threshold_sec=inactive_threshold_sec
            )
        except Exception as e:
            logger.debug(f"[WorkflowRegistry] forget_inactive 异常: {e}")

        # 2. 标记成功率低的 Skill（不停用，供自优化）
        try:
            report["low_success_skills"] = self.forget_low_success(
                threshold=low_success_threshold
            )
        except Exception as e:
            logger.debug(f"[WorkflowRegistry] forget_low_success 异常: {e}")

        # 3. 内存压力时 LRU 停用
        if memory_pressure is not None:
            try:
                report["deactivated_lru"] = self.forget_lru(
                    memory_pressure=memory_pressure
                )
            except Exception as e:
                logger.debug(f"[WorkflowRegistry] forget_lru 异常: {e}")

        # 4. 标记组合 Skill 中的低性能子 Skill
        try:
            report["composite_low_performers"] = self.optimize_composites(
                threshold=low_success_threshold or 0.3
            )
        except Exception as e:
            logger.debug(f"[WorkflowRegistry] optimize_composites 异常: {e}")

        # 汇总日志
        total_deactivated = (
            len(report["deactivated_inactive"])
            + len(report["deactivated_lru"])
        )
        if total_deactivated > 0 or report["low_success_skills"]:
            logger.info(
                f"[WorkflowRegistry] 遗忘周期完成: "
                f"停用 {total_deactivated} 个 Skill, "
                f"标记 {len(report['low_success_skills'])} 个待优化, "
                f"组合 Skill 低性能子 Skill {len(report['composite_low_performers'])} 组"
            )

        return report

    def __repr__(self) -> str:
        return (
            f"WorkflowRegistry(registered={len(self._skill_factories)}, "
            f"active={len(self._active_skills)})"
        )
