# -*- coding: utf-8 -*-
"""
WholeBrainTrainingEngine 杂项 Mixin — P168 代码长度治理提取

从 training_engine.py 提取：
  - _apply_osal_adaptive_config / _siof_step / _get_epoch_steps / evaluate
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

_logger = logging.getLogger("WholeBrainTrainingEngine")


class WholeBrainMiscMixin:
    """全脑训练引擎杂项 Mixin：OSAL 自适应配置 + SIOF 步 + epoch 步 + 评估"""

    def _apply_osal_adaptive_config(self):
        """[P144] 应用OSAL自适应配置到训练引擎

        从核心scan_hardware获取OSAL增强信息，覆盖device/d_model/num_layers等参数。
        L8：OSAL不可用时静默降级，不影响原有配置。
        """
        try:
            from common.L3_0_base.hardware.capabilities import scan_hardware
            cap = scan_hardware()

            if not getattr(cap, 'osal_available', False):
                _logger.debug("[P144] OSAL不可用，跳过自适应配置注入")
                return

            # 设备选择：优先使用OSAL推荐的主设备
            osal_device = cap.osal_primary_device
            if osal_device and osal_device != "cpu":
                if osal_device == "gpu" and (cap.cuda_available or cap.xpu_available):
                    self._device = "xpu" if cap.xpu_available else "cuda"
                    _logger.info("[P144] OSAL设备适配: 使用 %s 后端", self._device)
                elif osal_device == "npu" and cap.npu_available:
                    _logger.info("[P144] OSAL设备适配: NPU可用，训练仍使用GPU/CPU")

            # 存储OSAL配置供后续使用
            self._osal_config = {
                "run_mode": cap.osal_run_mode,
                "d_model": cap.osal_d_model,
                "num_layers": cap.osal_num_layers,
                "num_heads": cap.osal_num_heads,
                "primary_device": cap.osal_primary_device,
                "max_context_length": getattr(cap.osal_adaptive_config, 'max_context_length', 4096),
                "batch_size": getattr(cap.osal_adaptive_config, 'batch_size', 1),
                "enable_training": getattr(cap.osal_adaptive_config, 'enable_training', True),
            }
            _logger.info(
                "[P144] OSAL自适应配置: mode=%s, d_model=%d, layers=%d, heads=%d, device=%s",
                self._osal_config["run_mode"],
                self._osal_config["d_model"],
                self._osal_config["num_layers"],
                self._osal_config["num_heads"],
                self._osal_config["primary_device"],
            )
        except Exception as e:
            _logger.debug("[P144] OSAL自适应配置注入失败(降级): %s", e)
            self._osal_config = None

    # ── [Phase 10-补丁8 P0-2] 统一 e2e 训练（矩阵+四头+全局意识态） ──

    def _siof_step(self, step: int) -> None:
        """[P273] SIOF 运行态公共调用点：train_joint_step 与 run_unified_step 共用。

        配置驱动 self_incremental.enabled（默认关零回归）；L8 异常记日志
        降级不中断训练。绑定引擎（幂等）→ 每步 on_train_step（SIOF 内部
        按 interval 周期执行一代全脑增长）。
        """
        try:
            from common.L4_0_engines.evolution.growth_runtime import (
                SelfIncrementalRuntime,
                REGION_COMPONENT_MAP,
            )
            rt = SelfIncrementalRuntime.get_instance()
            # [P272] SIOF 扩层扩维 → 间隔自适应联动：绑定引擎，
            #   apply_growth 实际增长后按参数量变化回调 on_model_scale_change
            #   （配置驱动 interval_adapt.siof_link，默认 true）。
            if getattr(self, "_siof_link", False):
                rt.bind_engine(self)
            # [P912] register_growth_hook 接通（原定义后零外部调用方）：
            # SIOF accepted → apply_growth 真实 grow_* 后，按 region 回调
            # rebuild_optimizer_state_after_growth（形状变化参数冷启动零动量，防
            # in-place 形状错位 RuntimeError）。幂等只注册一次（引擎生命周期内）。
            if not getattr(self, "_siof_growth_hooks_registered", False):
                for _rid in REGION_COMPONENT_MAP.keys():
                    rt.register_growth_hook(
                        _rid,
                        lambda instance, cfg, _rid=_rid:
                            self.rebuild_optimizer_state_after_growth(
                                instance, _rid),
                    )
                self._siof_growth_hooks_registered = True
            rt.on_train_step(step)
        except Exception as e:  # noqa: BLE001 — L8：SIOF 增长失败不中断训练
            # P543-包4b: 原裸吞 pass —— SIOF 增长钩子本步失败，
            # rebuild_optimizer_state_after_growth 未触发，形状变化参数可能错位。
            _logger.warning(
                "[P543] SIOF 增长钩子本步失败 degraded=siof_growth_step impact=optimizer_state_may_not_rebuild err=%s",
                str(e)[:160])

    def _get_epoch_steps(self) -> int:
        """[P48-R20] 当前相位训练周期步数（phases.<phase>.steps_per_epoch，缺省 100）。
        世代落盘按此粒度触发（epoch 末整体产物），50 步快照走 checkpoint。"""
        try:
            for p in self._phase_cfg:
                if isinstance(p, dict) and p.get("name") == self._current_phase:
                    return int(p.get("steps_per_epoch", 100) or 100)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_get_epoch_steps 执行失败: %s", e)
        return 100

    def evaluate(self, n_samples: int = 8, max_len: int = 64,   # [补丁40] 32→64：BPE 子词≈0.5 字/词
                 temperature: float = 0.5, top_k: int = 10) -> Dict[str, Any]:
        """[补丁34] 内建质量评估：生成采样 → LQ8 覆盖率/平均长度/KL（L8 降级）。"""
        try:
            from common.L4_0_engines.training.whole_brain.unified_phase_patch import (
                PhaseLossDispatcher,
            )
            return PhaseLossDispatcher.get_instance().evaluate(
                self, n_samples=n_samples, max_len=max_len,
                temperature=temperature, top_k=top_k)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("内建评估降级: %s", e)
            return {"ok": False, "reason": repr(e)[:120]}

    # ── 自动发现 + 运行时梯度诊断（替代手工白名单）──

