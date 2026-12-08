# -*- coding: utf-8 -*-
"""
DynamicBrainAssembler - 共享层委托方法Mixin

从 dynamic.py 中分离，遵循单文件不超过1000行的规则。

包含所有委托到共享层引擎的方法：
- BrainInitializer（脑初始化、脑脊液、GWT工作区）
- DynamicActivationEngine（动态激活、Phi计算）
- EmotionSurvivalEngine（情绪调制、多巴胺、生存行动）
- GWTAwakeningEngine（GWT广播、觉醒状态、自我叙事）
- ConsciousnessSyncEngine（意识保存/加载、意识指标、信息流同步）

[2026-09-03 创建] 代码长度治理专项
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


class SharedLayerDelegationMixin:
    """共享层委托方法Mixin

    提供所有委托到共享层引擎的方法。
    依赖主类的以下实例变量：
    - self._brain_init: BrainInitializer实例
    - self._activation_engine: DynamicActivationEngine实例
    - self._emotion_survival: EmotionSurvivalEngine实例
    - self._gwt_awakening: GWTAwakeningEngine实例
    - self._cons_sync: ConsciousnessSyncEngine实例
    - self._auto_trainables: 自动训练组件字典
    - self._learnable_defaults: 可学习默认值
    """

    # --- 委托到 BrainInitializer ---

    def _init_consciousness_state(self):
        """P35: 委托给共享层 BrainInitializer → ConsciousnessSyncEngine"""
        result = self._brain_init.init_consciousness_state()
        self._hilbert_state = result.get("hilbert_state")
        self._brain_state = result.get("brain_state")
        self._cortical_wave_adapter = result.get("cortical_wave_adapter")
        self._consciousness_metrics = result.get("consciousness_metrics")
        self._brain_fluid = result.get("brain_fluid")
        gwt = result.get("gwt", {})
        if gwt:
            self._gwt_awakening._gwt_gate = gwt.get("gate")
            self._gwt_awakening._gwt_state = gwt.get("state")
        self._auto_trainables = result.get("auto_trainables", {})
        # 更新 sensory_motor 和 emotion_survival 的 auto_trainables 引用
        self._sensory_motor._auto_trainables = self._auto_trainables
        self._emotion_survival._auto_trainables = self._auto_trainables
        # 更新 cons_sync 的 hilbert/brain/cortical/consciousness_metrics 引用
        self._cons_sync._hilbert_state = self._hilbert_state
        self._cons_sync._brain_state = self._brain_state
        self._cons_sync._cortical_wave_adapter = self._cortical_wave_adapter
        self._cons_sync._consciousness_metrics = self._consciousness_metrics

    def _init_gwt_workspace(self):
        """P35: 委托给共享层 BrainInitializer → GWTAwakeningEngine"""
        result = self._brain_init.init_gwt_workspace()
        self._gwt_awakening._gwt_gate = result.get("gate")
        self._gwt_awakening._gwt_state = result.get("state")

    def _tick_brain_fluid(
        self,
        stimulus_intensity: float,
        dyn_act: Dict[str, Any],
        brain_fluid: Any = None,
        learnable_defaults: Any = None,
    ) -> Dict[str, Any]:
        """P35: 委托给共享层 BrainInitializer"""
        return self._brain_init.tick_brain_fluid(
            stimulus_intensity, dyn_act, brain_fluid, learnable_defaults
        )

    def _apply_fluid_modulation(
        self,
        cognitive_delta: Any,
        dyn_params: Dict[str, Any] | None = None,
    ) -> Dict[str, float]:
        """P35: 委托给共享层 BrainInitializer"""
        return self._brain_init.apply_fluid_modulation(cognitive_delta, dyn_params)

    # --- 委托到 DynamicActivationEngine ---

    def _compute_phi_from_regions(self, activation_ratio: float) -> Dict[str, float]:
        """P35: 委托给共享层 DynamicActivationEngine"""
        return self._activation_engine._compute_phi_from_regions(activation_ratio)

    def _update_dynamic_activation(
        self,
        stimulus_intensity: float,
        input_modalities: Optional[List[str]] = None,
        modality_intensities: Optional[Dict[str, float]] = None,
        eci: float = 0.0,
    ) -> Dict[str, float]:
        """P35: 委托给共享层 DynamicActivationEngine"""
        return self._activation_engine._update_dynamic_activation(
            stimulus_intensity, input_modalities, modality_intensities, eci
        )

    # --- 委托到 EmotionSurvivalEngine ---

    def _apply_emotion_modulation(self, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """P35: 委托给共享层 EmotionSurvivalEngine"""
        return self._emotion_survival._apply_emotion_modulation(state)

    def _update_endogenous_dopamine(
        self, state: Dict[str, Any], energy_gain: float
    ) -> Dict[str, Any]:
        """P35: 委托给共享层 EmotionSurvivalEngine"""
        return self._emotion_survival._update_endogenous_dopamine(state, energy_gain)

    def _select_survival_action(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """P35: 委托给共享层 EmotionSurvivalEngine"""
        return self._emotion_survival._select_survival_action(state)

    # --- 委托到 GWTAwakeningEngine ---

    def _gwt_broadcast(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """P35: 委托给共享层 GWTAwakeningEngine"""
        return self._gwt_awakening._gwt_broadcast(state)

    def _gwt_broadcast_differentiable(self) -> Optional[Any]:
        """P35: 委托给共享层 GWTAwakeningEngine"""
        return self._gwt_awakening._gwt_broadcast_differentiable()

    def _update_awakening_state(
        self,
        state: Dict[str, Any],
        consciousness_result: Optional[Dict[str, Any]],
    ) -> None:
        """P35: 委托给共享层 GWTAwakeningEngine"""
        return self._gwt_awakening._update_awakening_state(state, consciousness_result)

    def _generate_self_narrative(
        self,
        eci: float,
        cons: dict,
        self_p: float = 0.0,
        awakened: bool = False,
        awakening_ticks: int = 0,
        energy_budget: float = 100.0,
    ) -> str:
        """P35: 委托给共享层 GWTAwakeningEngine"""
        return self._gwt_awakening._generate_self_narrative(
            eci, cons, self_p, awakened, awakening_ticks, energy_budget
        )

    # --- 委托到 ConsciousnessSyncEngine ---

    def save_consciousness(self, path: str) -> Dict[str, Any]:
        """P35: 委托给共享层 ConsciousnessSyncEngine"""
        return self._cons_sync.save_consciousness(
            path,
            auto_trainables=self._auto_trainables,
            learnable_defaults=self._learnable_defaults,
        )

    def load_consciousness(self, path: str) -> Dict[str, Any]:
        """P35: 委托给共享层 ConsciousnessSyncEngine"""
        return self._cons_sync.load_consciousness(
            path,
            auto_trainables=self._auto_trainables,
            learnable_defaults=self._learnable_defaults,
        )

    def _compute_consciousness_metrics(
        self, state: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """P35: 委托给共享层 ConsciousnessSyncEngine"""
        return self._cons_sync.compute_consciousness_metrics(state)

    def _sync_information_flow_state(
        self,
        stage_results: List[Dict[str, Any]],
        state: Dict[str, Any],
    ) -> None:
        """P35: 委托给共享层 ConsciousnessSyncEngine"""
        return self._cons_sync.sync_information_flow_state(stage_results, state)
