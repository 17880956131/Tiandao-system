# -*- coding: utf-8 -*-
"""DeviceUtilsMixin — 设备对齐工具（共享层）

从 WholeBrainTrainingEngine 下沉（2026-09-18），通用设备对齐工具，
其他组件/系统也可继承使用。

提供：
- _role_device：按角色注册表解析设备对象
- _place_core：训练路径设备对齐（core → 目标设备）
- _place_bridge：训练主图设备对齐（bridge 核心组件按角色迁移）

依赖：DeviceRoleResolver（L2_0_tools/hardware/device_role）
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


class DeviceUtilsMixin:
    """设备对齐工具 Mixin（共享层）

    用法：任何需要设备对齐的组件继承本 Mixin，即可获得
    按角色注册表解析设备 + 模块迁移能力。
    """

    def _role_device(self, role_path: str, fallback: Optional[str] = None):
        """[DeviceRole] 按角色注册表解析设备对象；缺失/异常回退 fallback（默认 cpu）。"""
        target_str = fallback or "cpu"
        try:
            from common.L2_0_tools.hardware.device_role import DeviceRoleResolver
            resolver = DeviceRoleResolver.get_instance()
            target_str = resolver.resolve(role_path) or target_str
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("角色 %s 解析失败(%s)，回退 %s", role_path, e, target_str)
        return torch.device(target_str)

    def _place_core(self, core: Any) -> Any:
        """[XPU/DeviceRole] 训练路径设备对齐：core（nn.Module）统一迁移到目标设备。

        设备目标 = 角色注册表 training.matrix_core 解析值（默认 xpu→cuda→cpu 降级链）；
        注册表缺失/异常 → 回退 self._device（原行为零回归）。
        L8：迁移失败 → 记录警告并保持原设备。
        """
        if core is None:
            return core
        target = self._role_device("training.matrix_core", fallback=getattr(self, "_device", "cpu"))
        try:
            from common.L2_0_tools.hardware.device_role import same_device
            cur = next(core.parameters()).device
            if not same_device(cur, target):
                core.to(target)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("core 迁移到 %s 失败(%s)，保持原设备", target, e)
        return core

    def _place_bridge(self, bridge: Any) -> int:
        """[XPU/DeviceRole] 训练主图设备对齐：bridge 核心组件按角色迁移。

        混合分工（角色注册表驱动）：重计算组件（four_head/liquid 时序整合/
        self_correction）→ training 角色解析设备（GPU）；感知编码器
        （percept_encoders/proj）→ training.percept_encoders（CPU，减少设备间拷贝）。
        注册表缺失 → 回退 self._device 原行为（零回归）。

        Returns: 成功迁移组件数。L8：逐组件包裹，失败记录原因不中断。
        """
        if bridge is None:
            return 0
        role_map = {
            "_four_head": "training.four_head_attn",
            "_self_correction": "training.matrix_core",
            "_liquid_integrator": "training.liquid_integrator",
            "_concept_decoder": "training.concept_decoder",
        }
        moved = 0
        for attr, role in role_map.items():
            mod = getattr(bridge, attr, None)
            if mod is not None and hasattr(mod, "to"):
                try:
                    target = self._role_device(role, fallback=getattr(self, "_device", "cpu"))
                    mod.to(target)
                    moved += 1
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("bridge.%s 迁移到角色 %s 失败(%s)", attr, role, e)
        return moved
