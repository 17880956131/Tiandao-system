# -*- coding: utf-8 -*-
"""[P1038/P168] P595 调度器观测钩子 + P604 count_hook 记账 Mixin（从 training_step_mixin 抽取，≤500 行）。

职责：
- [P595] _apply_scheduler_hooks：训练步组件循环后观测四类调度器（resource_state /
  training_trigger / dream / global_mode），纯观测记录指标，不门控、不阻断训练；
  调度器实例懒加载缓存到 self._p595_schedulers。
- [P604] _apply_count_hook：按 activity_layers.yaml 声明与 sample_interval 递增
  组件调用计数器，存入 self._count_hook_counters；get_count_hook_counters 供对账读取。

依赖：
- 运行时由宿主实例提供 self._logger（WholeBrainSystem.__init__ setup_logging）；
- 配置经 config_router.load_yaml_config("unified_training" / "activity_layers") 路由读取；
- 调度器类均在方法内局部 import，避免循环导入。
- 状态属性（_p595_schedulers / _p604_count_hook_table / _count_hook_counters）本 Mixin 懒建，
  不被 training_step_mixin 其余方法读取。

创建时间：2026-11-18（P1038 规则 G 超长治理 P0 首片抽取；纯结构搬迁，未改逻辑/签名/常量）。
"""
from typing import Dict


import logging
_logger = logging.getLogger(__name__)
class SchedulerHooksP595Mixin:
    """P595 调度器观测 + P604 计数记账：纯观测/记账，配置门控默认关，零行为回归。"""

    def _apply_scheduler_hooks(self, engine, global_step: int, component_losses: dict) -> None:
        """[P595] 调度器观测钩子（配置门控 scheduler_hooks.enabled 默认关，零行为回归）。

        在 unified_train_step 组件训练循环后调用。仅观测/记录指标，不门控、不阻断训练：
        - [01] resource_state: 驱动 engine.evaluate_resource_state(step) 三态(active/power_save/idle)评估
        - [02] training_trigger: 观测 TrainingTriggerScheduler.should_train（from_config 路由加载）
        - [03] dream: 观测 DreamScheduler.should_dream（from_config 路由加载）
        - [04] global_mode: 观测 GlobalScheduler.tick 全局模式状态机

        总开关 enabled（默认 false）：false 时整体短路，不实例化任何调度器。
        调度器实例懒加载缓存到 self._p595_schedulers，避免每步重复构造。
        P145：无新模块/无独立训练器，仅在既有循环加观测钩子。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = (load_yaml_config("unified_training") or {}).get("scheduler_hooks", {}) or {}
            if not bool(cfg.get("enabled", False)):
                return
            sch = getattr(self, "_p595_schedulers", None)
            if sch is None:
                sch = {}
                self._p595_schedulers = sch

            # [01] resource_state 三态评估（写入间隔缩放，纯读+自适应）
            if bool(cfg.get("resource_state", False)) and hasattr(engine, "evaluate_resource_state"):
                try:
                    state = engine.evaluate_resource_state(int(global_step))
                    component_losses["sched_resource_state"] = state
                except Exception as _e:
                    self._logger.debug("[P595] resource_state 评估降级: %s", str(_e)[:60])

            # [02] TrainingTriggerScheduler.should_train（观测，非门控）
            if bool(cfg.get("training_trigger", False)):
                try:
                    if "trigger" not in sch:
                        from common.L4_0_engines.training.whole_brain.training_trigger_scheduler import TrainingTriggerScheduler
                        sch["trigger"] = TrainingTriggerScheduler.from_config()
                    do_train, reason = sch["trigger"].should_train(int(global_step))
                    component_losses["sched_trigger_should_train"] = bool(do_train)
                    component_losses["sched_trigger_reason"] = str(reason)[:40]
                except Exception as _e:
                    self._logger.debug("[P595] trigger 观测降级: %s", str(_e)[:60])

            # [03] DreamScheduler.should_dream（观测，非门控）
            if bool(cfg.get("dream", False)):
                try:
                    if "dream" not in sch:
                        from common.L4_0_engines.training.whole_brain.dream_scheduler import DreamScheduler
                        sch["dream"] = DreamScheduler.from_config()
                    do_dream, dreason = sch["dream"].should_dream(int(global_step))
                    component_losses["sched_dream"] = bool(do_dream)
                    component_losses["sched_dream_reason"] = str(dreason)[:40]
                except Exception as _e:
                    self._logger.debug("[P595] dream 观测降级: %s", str(_e)[:60])

            # [04] GlobalScheduler.tick 全局模式状态机（观测）
            if bool(cfg.get("global_mode", False)):
                try:
                    from common.L4_0_engines.training.whole_brain.global_scheduler import get_global_scheduler
                    decision = get_global_scheduler().tick(int(global_step))
                    component_losses["sched_global_mode"] = decision.get("mode", "inference")
                except Exception as _e:
                    self._logger.debug("[P595] global_mode 观测降级: %s", str(_e)[:60])
        except Exception as e:  # noqa: BLE001 — L8
            self._logger.debug("[P595] 调度器观测钩子整体降级: %s", str(e)[:80])

    def _apply_count_hook(self, comp_name: str, global_step: int) -> None:
        """[P604] count_hook 运行时计数（配置门控 count_hooks.enabled 默认关，零行为回归）。

        对 configs/model/activity_layers.yaml layers.alive.detail[] 中声明了 count_hook
        且 count_hook.enabled=true 的组件，按 sample_interval 递增 counter_key 计数器，
        存入 self._count_hook_counters，供"配置声明→运行时计数→对账"闭环读取。

        双门控：unified_training.yaml count_hooks.enabled（总开关） AND 组件 count_hook.enabled。
        任一为 false 则不计数。纯记账、不改训练行为、不门控。
        覆盖范围：仅训练循环内的可训练组件（当前 basal_ganglia/motor_cortex 2/30）；
        其余认知组件运行时调用计数待装配器 invoke 执行点（dynamic.py 冻结后）接入。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            if not bool((load_yaml_config("unified_training") or {}).get(
                    "count_hooks", {}).get("enabled", False)):
                return
            # 懒加载 count_hook 声明表（id -> count_hook 配置）
            table = getattr(self, "_p604_count_hook_table", None)
            if table is None:
                table = {}
                try:
                    detail = ((load_yaml_config("activity_layers") or {})
                              .get("layers", {}).get("alive", {}).get("detail", []))
                    for d in detail:
                        ch = d.get("count_hook")
                        if ch:
                            table[d.get("id")] = ch
                except Exception:
                    table = {}
                self._p604_count_hook_table = table
            ch = table.get(comp_name)
            if not ch or not bool(ch.get("enabled", False)):
                return
            counter_key = ch.get("counter_key") or f"{comp_name}_calls"
            interval = max(1, int(ch.get("sample_interval", 100)))
            if int(global_step) % interval != 0:
                return
            counters = getattr(self, "_count_hook_counters", None)
            if counters is None:
                counters = {}
                self._count_hook_counters = counters
            counters[counter_key] = int(counters.get(counter_key, 0)) + 1
        except Exception as e:
            _logger.debug("_apply_count_hook 操作失败: %s", e)

    def get_count_hook_counters(self) -> Dict[str, int]:
        """[P604] 读取 count_hook 运行时计数器（对账闭环读取接口）。"""
        return dict(getattr(self, "_count_hook_counters", {}) or {})
