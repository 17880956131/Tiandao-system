# -*- coding: utf-8 -*-
"""
BrainInitializer — 脑初始化独立工厂类

从 `whole_brain/assembler/_brain_init_mixin.py` 的 `BrainInitMixin` 提取并改造为独立类。

改造要点：
  - 原 mixin 中写入 `self.xxx` 的属性 → 改为方法返回 dict
  - 原 mixin 中读取 `self.xxx` 的地方 → 改为从构造函数属性或方法参数读取
  - 初始化逻辑保持不变

包含：
  - init_consciousness_state: 初始化意识空间状态和全脑状态管理，返回所有创建的对象
  - init_gwt_workspace: 初始化全局工作空间门控
  - tick_brain_fluid: 液态神经网络 tick
  - apply_fluid_modulation: 液态神经递质输出 → 动态激活调制
"""

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.strict_init import handle_init_error
from typing import Any, Dict


class BrainInitializer:
    """脑初始化工厂：独立于宿主类的意识空间、GWT、液态神经网络初始化。

    构造函数接收外部依赖（regions、neurotransmitter dict、logger），
    各方法返回创建的对象字典，不再写入 self。
    """

    def __init__(
        self,
        regions: Dict[str, Any] | None = None,
        neurotransmitter: Dict[str, Any] | None = None,
        log: logging.Logger | None = None,
    ):
        self._regions: Dict[str, Any] = regions or {}
        self._neurotransmitter: Dict[str, Any] = neurotransmitter or {}
        self._log: logging.Logger = log or get_logger("brain_init")

    # ------------------------------------------------------------------
    # init_consciousness_state
    # ------------------------------------------------------------------

    def init_consciousness_state(self) -> Dict[str, Any]:
        """初始化意识空间状态和全脑状态管理（内核填充 v1.2）

        WB-CCM §7.1: HCS是状态载体，在装配时初始化。
        全脑状态管理器追踪21脑区激活状态。

        P2-5: 新增五频段脑电波皮层行波带适配器。

        Returns:
            dict 包含:
              - hilbert_state: HilbertStateManager 实例
              - brain_state: BrainStateManager 实例
              - cortical_wave_adapter: CorticalWaveBeltAdapter 或 None
              - consciousness_metrics: ConsciousnessMetrics 或 None
              - brain_fluid: BrainFluidOrchestrator 或 None
              - neurotransmitter: 神经递质系统 dict（已原地填充）
              - gwt: GWT 工作空间 dict（gate, state, decay, input_gain）
              - auto_trainables: {}（独立类不依赖 AutoTrainableMixin）
        """
        hilbert_state = None
        brain_state = None
        cortical_wave_adapter = None
        consciousness_metrics = None
        brain_fluid = None

        try:
            from whole_brain.state import HilbertStateManager, BrainStateManager

            hilbert_state = HilbertStateManager(dim=64)
            hilbert_state.init_state()
            brain_state = BrainStateManager()

            # 同步当前激活状态到全脑状态管理器
            for region_id, act in self._regions.items():
                brain_state.update_region(
                    region_id=region_id,
                    active=act.is_active(),
                    activation_level=act.intensity,
                )

            # P2-5: 初始化皮层行波带适配器（五频段脑电波）
            try:
                from common.L4_1_models.cognitive.wave.cortical_adapter import (
                    CorticalWaveBeltAdapter,
                )
                from common.L4_1_models.cognitive.wave.cortical.traveling.belt import (
                    CorticalTravelingWaveBelt,
                )
                # 创建默认配置的皮层行波带
                belt = CorticalTravelingWaveBelt(
                    n_electrodes=32,
                    electrode_spacing_mm=22.0,
                    axis_length_cm=20.0,
                )
                cortical_wave_adapter = CorticalWaveBeltAdapter(wave_belt=belt)
                cortical_wave_adapter.set_consciousness_level(1.0)
                cortical_wave_adapter.set_sleep_stage("wake")
                self._log.info("皮层行波带适配器初始化完成（五频段脑电波已启用）")
            except Exception as e:  # noqa: BLE001
                handle_init_error("brain_initializer", e, logger=self._log)
                self._log.warning("皮层行波带适配器初始化失败（非致命）: %s", e)

            # P2-6: 初始化意识指标计算器
            try:
                from whole_brain.consciousness.metrics import ConsciousnessMetrics

                consciousness_metrics = ConsciousnessMetrics(max_nodes=64)
                self._log.info("意识指标计算器初始化完成")
            except Exception as e:  # noqa: BLE001
                handle_init_error("brain_initializer", e, logger=self._log)
                self._log.warning("意识指标计算器初始化失败（非致命）: %s", e)

            # P2-8 Phase1: 初始化液态神经网络编排器（神经递质介质）
            try:
                from common.L4_1_models.snn.brain.fluid.orchestrator import (
                    BrainFluidOrchestrator,
                )

                brain_fluid = BrainFluidOrchestrator(
                    entity_dim=64,
                    state_dim=16,
                    relation_dim=8,
                    encoder_time_steps=16,
                    decoder_time_steps=12,
                    freq_gain=1.0,
                )
                self._log.info("液态神经网络编排器初始化完成（脑脊液介质已启用）")
            except Exception as e:  # noqa: BLE001
                handle_init_error("brain_initializer", e, logger=self._log)
                self._log.warning("液态神经网络编排器初始化失败（非致命）: %s", e)

            # P2-8 Phase2: 初始化四大神经递质系统
            try:
                from common.L4_1_models.neural.neurotransmitter_systems import (
                    SerotoninStabilizer,
                    GlutamateExcitatoryNetwork,
                    AcetylcholineArousal,
                    NoradrenalineAlertness,
                )

                self._neurotransmitter["serotonin"] = SerotoninStabilizer(
                    emotion_dim=8,
                    baseline=0.4,
                )
                self._neurotransmitter["glutamate"] = GlutamateExcitatoryNetwork(
                    input_dim=64,
                    hidden_dim=128,
                )
                self._neurotransmitter["acetylcholine"] = AcetylcholineArousal(
                    signal_dim=64,
                )
                self._neurotransmitter["noradrenaline"] = NoradrenalineAlertness(
                    signal_dim=64,
                )
                self._log.info("四大神经递质系统初始化完成")
            except Exception as e:  # noqa: BLE001
                handle_init_error("brain_initializer", e, logger=self._log)
                self._log.warning("神经递质系统初始化失败（非致命）: %s", e)

            # P2-9 Phase5: GWT 全局工作空间门控参数
            gwt = self.init_gwt_workspace()

            # 独立类不继承 AutoTrainableMixin，无法自动扫描 trainable 组件
            auto_trainables: Dict[str, Any] = {}

            region_count = len(brain_state.current.regions) if brain_state is not None else 0
            self._log.info(
                "意识空间状态初始化完成: HCS dim=%d, 脑区数=%d",
                hilbert_state.dim if hilbert_state is not None else 0,
                region_count,
            )
        except Exception as e:  # noqa: BLE001
            handle_init_error("brain_initializer", e, logger=self._log)
            self._log.warning("意识空间状态初始化失败（非致命）: %s", e)
            gwt = self.init_gwt_workspace()  # 尝试返回默认 GWT
            auto_trainables = {}

        return {
            "hilbert_state": hilbert_state,
            "brain_state": brain_state,
            "cortical_wave_adapter": cortical_wave_adapter,
            "consciousness_metrics": consciousness_metrics,
            "brain_fluid": brain_fluid,
            "neurotransmitter": self._neurotransmitter,
            "gwt": gwt,
            "auto_trainables": auto_trainables,
        }

    # ------------------------------------------------------------------
    # init_gwt_workspace
    # ------------------------------------------------------------------

    def init_gwt_workspace(self) -> Dict[str, Any]:
        """P2-9 Phase5: 初始化全局工作空间（Global Workspace Theory）门控。

        GWT 核心思想：信息通过一个"中央剧场"被全局广播，
        只有"获胜"的信息才能进入工作空间并被全脑访问。

        Returns:
            dict 包含:
              - gate: 可学习的门控向量 [n_regions]（nn.Parameter 或 None）
              - state: 工作空间当前内容 [workspace_dim]（nn.Parameter 或 None）
              - decay: 工作空间衰减率 (float)
              - input_gain: 输入增益 (float)
        """
        try:
            import torch
            import torch.nn as nn
            import numpy as np  # noqa: F401

            n_regions = len(self._regions)
            workspace_dim = 64

            gate = nn.Parameter(
                torch.randn(n_regions) * 0.1,
                requires_grad=True,
            )
            state = nn.Parameter(
                torch.zeros(workspace_dim),
                requires_grad=True,
            )
            decay = 0.9  # 工作空间衰减率
            input_gain = 0.5  # 输入增益

            self._log.info(
                "GWT 全局工作空间初始化: n_regions=%d, dim=%d",
                n_regions,
                workspace_dim,
            )
        except Exception as e:  # noqa: BLE001
            handle_init_error("brain_initializer", e, logger=self._log)
            self._log.warning("GWT 工作空间初始化失败（非致命）: %s", e)
            gate = None
            state = None
            decay = 0.9
            input_gain = 0.5

        return {
            "gate": gate,
            "state": state,
            "decay": decay,
            "input_gain": input_gain,
        }

    # ------------------------------------------------------------------
    # tick_brain_fluid
    # ------------------------------------------------------------------

    def tick_brain_fluid(
        self,
        stimulus_intensity: float,
        dyn_act: Dict[str, Any],
        brain_fluid: Any = None,
        learnable_defaults: Any = None,
    ) -> Dict[str, Any]:
        """液态神经网络 tick（脑脊液介质传递神经递质信号）。

        P2-8 Phase1: 频率谱 → 电流编码 → SNN脉冲 → 液态网络 → 解码 → 认知更新

        Args:
            stimulus_intensity: 刺激强度
            dyn_act: 动态激活状态 dict（用于提取频率谱）
            brain_fluid: BrainFluidOrchestrator 实例（外部传入）
            learnable_defaults: 可训练默认值（暂未使用，保留接口）

        Returns:
            dict 包含 tick_id, encoder_spike_count, decoder_spike_count,
                 active_entities, total_energy, lateral_mean, cognitive_delta,
                 firing_rate, elapsed_ms
        """
        import numpy as np

        if brain_fluid is None:
            self._log.warning("brain_fluid 未提供，返回空结果")
            return {
                "tick_id": -1,
                "encoder_spike_count": 0,
                "decoder_spike_count": 0,
                "active_entities": 0,
                "total_energy": 0.0,
                "lateral_mean": 0.0,
                "cognitive_delta": [],
                "firing_rate": [],
                "elapsed_ms": 0,
            }

        freq_dict = dyn_act.get("frequency_spectrum", {}) if isinstance(dyn_act, dict) else {}
        if not freq_dict:
            freq_dict = {
                "dominant_frequency": 10.0 + stimulus_intensity * 20.0,
                "dominant_magnitude": 0.3 + stimulus_intensity * 0.5,
                "energy_distribution": [0.2, 0.3, 0.25, 0.15, 0.1],
            }

        tick_result = brain_fluid.tick(freq_dict=freq_dict)

        return {
            "tick_id": tick_result.tick_id,
            "encoder_spike_count": tick_result.metadata.get("encoder_spike_count", 0),
            "decoder_spike_count": tick_result.metadata.get("decoder_spike_count", 0),
            "active_entities": tick_result.active_entities,
            "total_energy": tick_result.total_energy,
            "lateral_mean": tick_result.lateral_mean,
            "cognitive_delta": tick_result.cognitive_delta.tolist()
            if hasattr(tick_result.cognitive_delta, "tolist")
            else tick_result.cognitive_delta,
            "firing_rate": tick_result.decoder_firing_rate.tolist()
            if hasattr(tick_result.decoder_firing_rate, "tolist")
            else tick_result.decoder_firing_rate,
            "elapsed_ms": tick_result.metadata.get("elapsed_ms", 0),
        }

    # ------------------------------------------------------------------
    # apply_fluid_modulation
    # ------------------------------------------------------------------

    def apply_fluid_modulation(
        self,
        cognitive_delta: Any,
        dyn_params: Dict[str, Any] | None = None,
    ) -> Dict[str, float]:
        """液态神经递质输出 → 动态激活调制（全局增益/抑制效应）。

        P2-8 Phase1 (轻量版): 用认知更新量的均值作为全局调制信号，
        微调所有脑区的动态激活基础水平。

        Args:
            cognitive_delta: 认知更新量数组
            dyn_params: 可选动态参数（保留接口，当前未使用）

        Returns:
            dict 包含：
              - global_modulation: 全局调制值
              - 各脑区的调制后激活值（键为 region_id）
        """
        import numpy as np

        result: Dict[str, float] = {}

        delta_arr = np.asarray(cognitive_delta, dtype=np.float32).ravel()
        if len(delta_arr) == 0:
            return result

        global_modulation = float(np.mean(delta_arr)) * 0.1  # 弱调制，避免振荡
        result["global_modulation"] = global_modulation

        for region_id, act in self._regions.items():
            if act.is_active():
                modulated = act.dynamic_activation + global_modulation
                clamped = max(0.0, min(1.0, modulated))
                act.dynamic_activation = clamped
                result[region_id] = clamped

        return result
