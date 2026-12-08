# -*- coding: utf-8 -*-
"""
模式管理 Mixin — 从 DynamicBrainAssembler 提取

方法列表：
  - switch_mode                   切换到指定任务模式
  - evaluate_auto_mode            模型自主评估并切换模式
  - _enter_auto_sleep             进入自主睡眠
  - _evaluate_sleep_wake          在睡眠中评估是否应该醒来
  - mark_interaction              标记用户交互
  - is_sleeping (property)        模型是否处于自主睡眠
  - auto_mode_enabled (property)  自主模式是否启用
  - set_auto_mode                 设置自主模式开关
  - _set_region_level_with_cascade  设置脑区激活级别并级联子脑区
  - _set_region_level             设置脑区激活级别
  - _count_active                 统计已激活脑区数量
"""

from __future__ import annotations

import logging
from typing import Optional

# [Phase 10-模式修复] 魂侧自主活动判定：意识态清醒稳定（空闲不误降级静息/睡眠）
from common.L4_0_engines.cognitive.consciousness_mode_gate import auto_ready

_logger = logging.getLogger("dynamic_brain_assembly")


class ModeManagerMixin:
    """模式管理 Mixin — 提供任务模式切换、自主睡眠/唤醒、脑区级联激活等功能。

    作为 DynamicBrainAssembler 的 Mixin 基类，通过 self 访问以下属性：
      - self._reg / self._regions / self._current_mode
      - self._auto_mode_enabled / self._total_ticks / self._idle_ticks
      - self._sleep_idle_threshold / self._last_interaction_tick
      - self._cached_sleep_state / self._cortical_wave_adapter
      - self._idle_threshold
    """

    def switch_mode(self, mode: str) -> bool:
        """切换到指定任务模式"""
        mode_cfg = self._reg.get_task_mode(mode)
        if not mode_cfg:
            _logger.warning("未知任务模式: %s", mode)
            return False

        dyn_cfg = self._reg.get_dynamic_activation_config()

        # 先全部重置为 dormant（除 core 外）
        for r, act in self._regions.items():
            if act.level != "core":
                act.level = "dormant"
                act.intensity = 0.0

        # baseline 级别
        for r in mode_cfg.get('baseline', []):
            self._set_region_level_with_cascade(r, "baseline", 0.3)

        # secondary 级别
        for r in mode_cfg.get('secondary', []):
            self._set_region_level_with_cascade(r, "secondary", 0.6)

        # primary 级别
        for r in mode_cfg.get('primary', []):
            self._set_region_level_with_cascade(r, "primary", 0.9)

        # dormant 级别（显式休眠）
        for r in mode_cfg.get('dormant', []):
            self._set_region_level_with_cascade(r, "dormant", 0.0)

        self._current_mode = mode
        active = self._count_active()
        _logger.info("切换模式: %s → 激活 %d/%d 脑区", mode, active, len(self._regions))
        
        # P2-5: 模式切换联动脑电波状态
        if self._cortical_wave_adapter is not None:
            if mode == "sleep_consolidation":
                self._cortical_wave_adapter.set_sleep_stage("deep_sleep")
                self._cortical_wave_adapter.set_consciousness_level(0.2)
                _logger.info("脑电波联动: 睡眠模式 → Delta波主导")
            elif mode == "rest_default":
                self._cortical_wave_adapter.set_sleep_stage("rest")
                self._cortical_wave_adapter.set_consciousness_level(0.6)
                _logger.info("脑电波联动: 静息模式 → Alpha波主导")
            else:
                self._cortical_wave_adapter.set_sleep_stage("wake")
                self._cortical_wave_adapter.set_consciousness_level(1.0)
                _logger.info("脑电波联动: 清醒模式 → Theta+Gamma波主导")
        
        return True

    def evaluate_auto_mode(self, has_recent_interaction: bool = False) -> Optional[str]:
        """模型自主评估并切换模式（非手动控制）。

        决策逻辑：
          1. 有交互 → 保持当前模式（或从睡眠中唤醒）
          2. 无交互 + idle_ticks > sleep_idle_threshold → 进入睡眠（NREM/REM 巩固）
          3. 无交互 + idle_ticks > idle_threshold → 进入静息态 rest_default

        睡眠期间：信息流仅保留核心阶段（矩阵核心 + 睡眠巩固），
        跳过感知/决策/输出等非必要阶段。

        Returns:
            切换后的模式名，或 None（未切换）
        """
        if not self._auto_mode_enabled:
            return None

        self._total_ticks += 1

        # [P458] 负载驱动自动扩缩：每 tick 采样活跃脑区占用率并调整 worker
        self._autoscale_region_pools()

        if has_recent_interaction:
            self._idle_ticks = 0
            self._auto_active = False
            self._last_interaction_tick = self._total_ticks
            # 如果正在睡眠，唤醒
            if self._current_mode == "sleep_consolidation":
                self.switch_mode("rest_default")
                _logger.info("自主唤醒: 检测到交互，切回 rest_default")
                return "rest_default"
            return None

        self._idle_ticks += 1

        # [Phase 10-模式修复] 自主活动判定：空闲达阈值 ∧ 意识态清醒稳定
        # （"什么时候才是自主模式"的魂侧答案——不只看空不空闲，还要看清不清醒；
        #   清醒稳定则保持自主活动，不误降级静息/睡眠；否则走原静息/睡眠逻辑）
        if self._idle_ticks >= self._idle_threshold and auto_ready()[0]:
            self._auto_active = True
            return "auto_active"
        self._auto_active = False

        # 阶段1: 长时间空闲 → 进入睡眠巩固
        if self._idle_ticks >= self._sleep_idle_threshold:
            if self._current_mode != "sleep_consolidation":
                # 睡眠模式：只激活核心脑区 + 睡眠系统
                self._enter_auto_sleep()
                _logger.info("自主睡眠: idle=%d ticks, 进入 sleep_consolidation",
                             self._idle_ticks)
                return "sleep_consolidation"
            # 已在睡眠中，检查睡眠系统状态决定是否醒来
            return self._evaluate_sleep_wake()

        # 阶段2: 中等空闲 → 静息态
        if self._idle_ticks >= self._idle_threshold:
            if self._current_mode not in ("rest_default", "sleep_consolidation"):
                self.switch_mode("rest_default")
                _logger.info("自主静息: idle=%d ticks, 切回 rest_default", self._idle_ticks)
                return "rest_default"

        return None

    def _enter_auto_sleep(self):
        """进入自主睡眠：降低非核心脑区，只保留睡眠巩固系统"""
        # 先切换到 rest_default 作为基础
        self.switch_mode("rest_default")
        self._current_mode = "sleep_consolidation"
        # 进一步降低非核心脑区强度
        for r, act in self._regions.items():
            if act.level == "primary":
                act.level = "secondary"
                act.intensity = 0.4
            elif act.level == "secondary":
                act.level = "baseline"
                act.intensity = 0.2
            elif act.level == "baseline":
                act.level = "dormant"
                act.intensity = 0.0
        # 确保睡眠系统保持激活
        self._set_region_level_with_cascade("sleep_system", "primary", 0.95)

    def _evaluate_sleep_wake(self) -> Optional[str]:
        """在睡眠中评估是否应该醒来"""
        # 查询睡眠系统的 tick 状态（通过信息流缓存）
        if self._cached_sleep_state:
            phase = self._cached_sleep_state.get("phase", "awake")
            # 如果睡眠系统完成一个周期（NREM→REM→awake），唤醒
            if phase == "awake" and self._idle_ticks < self._sleep_idle_threshold:
                self.switch_mode("rest_default")
                self._idle_ticks = 0
                _logger.info("自主唤醒: 睡眠周期完成")
                return "rest_default"
        return None

    def mark_interaction(self):
        """标记用户交互，重置空闲计时器"""
        self._idle_ticks = 0
        self._last_interaction_tick = self._total_ticks
        if self._current_mode == "sleep_consolidation":
            self.switch_mode("rest_default")
            _logger.info("交互唤醒: 从 sleep_consolidation 切回 rest_default")

    @property
    def is_sleeping(self) -> bool:
        """模型是否处于自主睡眠"""
        return self._current_mode == "sleep_consolidation"

    @property
    def auto_mode_enabled(self) -> bool:
        return self._auto_mode_enabled

    def set_auto_mode(self, enabled: bool):
        self._auto_mode_enabled = enabled
        _logger.info("自主模式切换: %s", "启用" if enabled else "禁用")

    def _set_region_level_with_cascade(self, region: str, level: str, intensity: float):
        """设置脑区激活级别，并级联激活其下属子脑区

        当激活一个组级别脑区（如 sensory_input）时，自动激活
        该组下所有组件的子脑区（如 retina_v1、cochlea_a1、skin_s1）。
        子脑区继承父级别但强度略降。
        """
        self._set_region_level(region, level, intensity)

        if intensity <= 0.0:
            return

        all_components = self._reg.list_all()
        sub_intensity = intensity * 0.8
        for name, info in all_components.items():
            if info.category == region and info.brain_region and info.brain_region != region:
                if info.brain_region in self._regions:
                    r = self._regions[info.brain_region]
                    if r.level == "dormant" or r.intensity < sub_intensity:
                        r.level = level
                        r.intensity = sub_intensity

    def _set_region_level(self, region: str, level: str, intensity: float):
        """设置脑区激活级别，并联动并发池生命周期（[P458]）"""
        if region not in self._regions:
            from .dynamic import RegionActivation
            self._regions[region] = RegionActivation(region=region)
        act = self._regions[region]
        act.level = level
        act.intensity = intensity

        # [P458] 脑区激活 → 按 parallelism 配置创建池；休眠/强度归零 → 释放池
        active = (level != "dormant") and (intensity > 0.0)
        if active:
            par = self._get_region_parallel_config(region)
            if par and par.get("enabled", True):
                act.parallel_type = par.get("type", "none")
                act.parallel_workers = int(par.get("max_workers", 4) or 4)
                if act.parallel_type in ("thread", "process"):
                    act.ensure_pool(act.parallel_workers)
            else:
                act.parallel_type = "none"
                act.parallel_workers = 0
                act.release_pool()
        else:
            act.release_pool()
            act.parallel_type = "none"
            act.parallel_workers = 0

    def _get_region_parallel_config(self, region: str) -> Optional[dict]:
        """从 dynamic_activation.region_parallelism 读取脑区并行配置（[P458] 配置驱动）"""
        try:
            dyn_cfg = self._reg.get_dynamic_activation_config()
            par = (dyn_cfg or {}).get("region_parallelism", {}).get(region)
            return par if isinstance(par, dict) else None
        except Exception:
            return None

    def _autoscale_region_pools(self) -> None:
        """负载驱动自动扩缩（[P458]）：遍历活跃且启用并行的脑区，按占用率扩缩 worker。

        扩缩阈值/步长走配置（region_parallelism.<region>.autoscale），读不到用默认。
        这是"自扩展"回路：负载高自动扩并发、负载低自动缩并发，无需人工介入。
        """
        try:
            dyn_cfg = self._reg.get_dynamic_activation_config() or {}
            rp = dyn_cfg.get("region_parallelism", {})
            for region, act in self._regions.items():
                if act._pool is None or act.parallel_workers <= 0:
                    continue
                par = rp.get(region, {}) if isinstance(rp, dict) else {}
                asc = par.get("autoscale", {}) if isinstance(par, dict) else {}
                if not asc.get("enabled", True):
                    continue
                high = float(asc.get("target_high", 0.8) or 0.8)
                low = float(asc.get("target_low", 0.3) or 0.3)
                step = max(1, int(asc.get("step", 1) or 1))
                cap = max(1, int(asc.get("max_workers_cap", 8) or 8))
                act.max_workers_cap = cap
                action = act.autoscale(high, low, step)
                if action != "none":
                    _logger.info("[P458] 脑区自动扩缩 %s: %s (util=%.2f)",
                                 region, action, act.utilization())
        except Exception as e:  # noqa: BLE001 — 扩缩失败仅告警，不影响主循环
            _logger.debug("[P458] 自动扩缩异常: %s", str(e)[:80])

    def _count_active(self) -> int:
        return sum(1 for a in self._regions.values() if a.is_active())
