# -*- coding: utf-8 -*-
"""
[P337 2026-09-17] 做梦学习调度器
功能：智能判断什么时候该进入做梦模式（离线重放、记忆巩固、RSI自进化）
核心原则：平时正常训练，定期进入做梦模式巩固记忆、重放经验、自进化

这是第二个完全配置驱动的组件样板：
- 不硬编码在引擎里
- 通过配置文件注册
- 引擎通过智能路由调用
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch


logger = logging.getLogger(__name__)


class DreamScheduler:
    """[P337] 做梦学习调度器（配置驱动组件）

    职责：
    1. 判断当前步要不要进入做梦模式
    2. 管理做梦计数器和间隔
    3. 决定做梦内容（重放什么记忆、做什么梦）

    组件声明（P340 §十.1 配置式声明，禁止源码 @component）：
        见 configs/model/module_registry/auto_generated_components.yaml
        见 configs/services/training/training_schedulers.yaml

    用法：
        # 经组件注册表实例化（配置驱动）
        from common.L4_0_engines.infra.component_set.component_registry import (
            ComponentRegistry,
        )
        scheduler = ComponentRegistry.get_instance().get_component_instance(
            "dream_scheduler"
        )

        # 每步判断
        should_dream, reason = scheduler.should_dream(
            step=global_step,
            hippocampus_memory=memory_data,
        )
    """

    def __init__(
        self,
        enabled: bool = True,
        dream_interval: int = 50,
        min_memory_episodes: int = 5,
        dream_duration_steps: int = 5,
        hardware_aware_interval: bool = True,
    ):
        """初始化做梦调度器

        Args:
            enabled: 是否启用做梦模式
            dream_interval: 每多少步做一次梦
            min_memory_episodes: 最少积累多少记忆才做梦
            dream_duration_steps: 一次做梦持续多少步
            hardware_aware_interval: 是否根据硬件负载动态调节间隔
        """
        self.enabled = enabled
        self.dream_interval = dream_interval
        self.min_memory_episodes = min_memory_episodes
        self.dream_duration_steps = dream_duration_steps
        self.hardware_aware_interval = hardware_aware_interval

        # 运行时状态
        self._dream_counter: int = 0
        self._is_dreaming: bool = False
        self._dream_step: int = 0
        self._dream_count: int = 0

    @classmethod
    def from_config(cls, scheduler_name: str = "dream_scheduler") -> "DreamScheduler":
        """[P595-05] 配置驱动构造（P363）：从 config_router 路由 load_yaml_config('training_schedulers')
        读 components.<name>.kwargs，调度参数不再走构造默认值。

        配置源：configs/services/training/unified/training_schedulers.yaml（已注册 services 路由表）。
        加载失败 L8 降级为默认构造（零回归）。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            comps = (load_yaml_config("training_schedulers") or {}).get("components", {}) or {}
            kwargs = (comps.get(scheduler_name, {}) or {}).get("kwargs", {}) or {}
            return cls(**kwargs)
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("[P595] DreamScheduler.from_config 降级默认: %s", str(_e)[:80])
            return cls()

    def get_component_name(self) -> str:
        """组件名称"""
        return "dream_scheduler"

    def should_dream(
        self,
        step: int,
        hippocampus_memory: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """[P337] 判断当前步要不要做梦

        Args:
            step: 当前全局步数
            hippocampus_memory: 海马体记忆数据（可选）
                {
                    "episodes": list,  # 记忆片段列表
                    "count": int,  # 记忆片段数量
                }

        Returns:
            (是否做梦, 原因说明)
        """
        if not self.enabled:
            return False, "做梦模式关闭"

        # 1. 如果正在做梦，检查是不是做完了
        if self._is_dreaming:
            self._dream_step += 1
            if self._dream_step >= self.dream_duration_steps:
                self._is_dreaming = False
                self._dream_step = 0
                return False, "做梦结束，回到正常训练"
            else:
                return True, f"正在做梦（{self._dream_step}/{self.dream_duration_steps}）"

        # 2. 检查记忆数量够不够做梦
        memory_count = 0
        if hippocampus_memory is not None:
            memory_count = hippocampus_memory.get("count", 0)

        if memory_count < self.min_memory_episodes:
            return False, f"记忆不够（{memory_count}/{self.min_memory_episodes}），继续积累"

        # 3. 硬件感知动态调节间隔
        if self.hardware_aware_interval:
            interval = self._adjust_interval_by_hardware()
        else:
            interval = self.dream_interval

        # 4. 检查到了做梦间隔没有
        if self._dream_counter % interval == 0 and self._dream_counter > 0:
            self._is_dreaming = True
            self._dream_step = 1
            self._dream_count += 1
            return True, f"开始做梦（第{self._dream_count}次），间隔{interval}步"

        self._dream_counter += 1
        return False, f"正常训练（计数器{self._dream_counter}/{self.dream_interval}）"

    def _adjust_interval_by_hardware(self) -> int:
        """根据硬件负载动态调节做梦间隔
        GPU负载高 → 减少做梦频率（做梦也很耗资源）
        GPU负载低 → 增加做梦频率（利用空闲资源）
        """
        try:
            gpu_util = 0.5
            if torch.cuda.is_available():
                gpu_util = torch.cuda.utilization() / 100.0
            elif hasattr(torch, 'xpu') and torch.xpu.is_available():
                gpu_util = 0.5

            # 负载高 → 间隔翻倍（少做梦）
            if gpu_util > 0.85:
                return min(self.dream_interval * 2, 200)
            # 负载低 → 间隔减半（多做梦）
            elif gpu_util < 0.30:
                return max(self.dream_interval // 2, 10)
            # 中等负载 → 用基础间隔
            else:
                return self.dream_interval
        except Exception as e:
            logger.warning("_adjust_interval_by_hardware 执行失败: %s", e)
            return self.dream_interval

    def get_dream_content(self, hippocampus_memory: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """获取做梦内容（决定这次梦要重放什么记忆）

        Args:
            hippocampus_memory: 海马体记忆数据

        Returns:
            做梦内容配置
        """
        if hippocampus_memory is None:
            return {"type": "random", "content": None}

        episodes = hippocampus_memory.get("episodes", [])
        if not episodes:
            return {"type": "random", "content": None}

        # 简单策略：随机选几个记忆片段重放
        import random
        selected = random.sample(episodes, min(3, len(episodes)))

        return {
            "type": "memory_replay",
            "content": selected,
            "episode_count": len(selected),
        }

    def get_stats(self) -> Dict[str, Any]:
        """获取调度器统计信息"""
        return {
            "component": self.get_component_name(),
            "enabled": self.enabled,
            "is_dreaming": self._is_dreaming,
            "dream_counter": self._dream_counter,
            "dream_count": self._dream_count,
            "current_interval": self.dream_interval,
        }
