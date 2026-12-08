# -*- coding: utf-8 -*-
"""
DynamicBrainAssembler - 阶段处理Mixin

从 dynamic.py 中分离，遵循单文件不超过1000行的规则。

包含阶段处理相关的方法：
- _stage_handlers: 阶段处理器
- _run_configured_invokes: 运行配置化调用

[2026-09-03 创建] 代码长度治理专项
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from ._data_models import _stage_handler_registry
# [P521-修复] P37 拆分时漏迁 invoke_component（_run_configured_invokes 引用，
# 原在 _stage_handlers.py 顶部导入）
from common.L2_0_tools.connectors import invoke_component

_logger = logging.getLogger(__name__)


class StageProcessingMixin:
    """阶段处理Mixin

    提供阶段处理相关的方法。
    依赖主类的以下实例变量和方法：
    - self._reg: 组件注册表
    - self._regions: 脑区字典
    - self._current_mode: 当前模式
    - 以及其他全脑模型相关的方法和属性
    """

    def _stage_handlers(self) -> Dict[str, Any]:
        """阶段名 → handler 方法的注册表映射。

        通过 @register_stage_handler 装饰器自动发现所有已注册的阶段 handler。
        未注册 handler 的阶段自动 fallback 到 _run_configured_invokes。
        新增阶段 handler 只需加装饰器，零硬编码。
        """
        result = {}
        for stage_name, method_name in _stage_handler_registry.items():
            method = getattr(self, method_name, None)
            if method is not None:
                result[stage_name] = method
        return result

    def _run_configured_invokes(self, stage_name: str, instances: Dict[str, Any],
                                 state: Dict[str, Any]) -> Dict[str, Any]:
        """配置驱动的阶段执行 — 优先 wiring_groups，回退 yaml invoke 契约

        v3: 集成 _prepare_component_input，为神经组件自动准备 tensor 输入。
        """
        # Step 0: 尝试 wiring_groups 接线编排
        wiring_out = self._try_wiring_dispatch(stage_name, instances, state)

        # Step 1: 回退/补充执行 yaml invoke 契约
        # wiring_groups可能只处理部分组件（如transform类型规则只做数据转换），
        # 对于wiring未产生output_key的契约组件，继续通过yaml invoke执行
        out: Dict[str, Any] = {}
        if wiring_out:
            out.update(wiring_out)
        try:
            contracts = self._reg.list_invoke_by_stage(stage_name)
        except Exception:
            contracts = []

        for c in contracts:
            name = c["name"]
            if name not in instances:
                continue

            # 如果wiring_out已经成功处理了该组件（标记为ok），跳过
            if wiring_out and wiring_out.get(name) == "ok":
                continue
            # 如果state中已经有该组件的output_key（wiring_groups已写入），跳过
            okey = c.get("output_key")
            if okey and okey in state and state[okey] is not None:
                continue

            # v2: 使用预加载适配后的方法名
            method = self._reg.get_adapted_method(name)
            if not method:
                method = c["method"]
            if not method:
                continue

            # v3: 使用智能输入路由，为神经组件准备 tensor 输入
            component = instances.get(name)
            if component is not None:
                call_args, call_kwargs = self._prepare_component_input(component, state, method)
            else:
                call_args, call_kwargs = [state], {}

            result = invoke_component(instances, name, method, args=call_args, kwargs=call_kwargs)
            if result["ok"]:
                okey = c.get("output_key")
                if okey:
                    state[okey] = result["result"]
                out[name] = "ok"
                # [P608] count_hook 运行时记账（纯记账，不改行为）：复用 TrainingStepMixin 计数逻辑，
                # 计数器懒建于本装配器实例 self._count_hook_counters；门控（总开关+组件 enabled）全关时零回归。
                try:
                    from common.L5_1_system.training_step_mixin import TrainingStepMixin
                    self._invoke_tick = int(getattr(self, "_invoke_tick", 0)) + 1
                    TrainingStepMixin._apply_count_hook(self, name, self._invoke_tick)
                except Exception as e:
                    _logger.debug("_run_configured_invokes 操作失败: %s", e)
            else:
                out[name] = f"skip: {result.get('error', '')[:40]}"
        return out

    def _try_wiring_dispatch(self, stage_name: str, instances: Dict[str, Any],
                              state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """尝试通过 wiring_groups 接线编排执行阶段

        v3: 对 invoke 类型规则，跳过 wiring loader 的默认 "run" 方法，
            使用智能输入路由为神经组件准备 tensor 输入。
        """
        rule_id = f"dba_{stage_name}"
        try:
            loader = get_wiring_group_loader()
            rules = loader.list_wiring_rules()

            if rule_id not in rules:
                return None

            rule = rules[rule_id]

            # 对 invoke / invoke_chain 类型规则，直接用适配方法 + tensor 输入手动调度
            if rule.via in ("invoke", "registry", "invoke_chain"):
                manual_results: Dict[str, Any] = {}
                for comp_name in list(instances.keys()):
                    info = self._reg.get(comp_name)
                    if info and info.invoke:
                        invoke_stage = info.invoke.get("stage", "")
                        if invoke_stage and invoke_stage != stage_name:
                            continue

                    method = self._reg.get_adapted_method(comp_name)
                    if not method:
                        info = self._reg.get(comp_name)
                        if info and info.invoke:
                            method = info.invoke.get("method", "")
                    if not method:
                        # 无可用方法，跳过（不尝试默认 forward）
                        manual_results[comp_name] = "skip: no_callable_method"
                        continue

                    # v3: 使用智能输入路由
                    component = instances.get(comp_name)
                    if component is not None:
                        call_args, call_kwargs = self._prepare_component_input(component, state, method)
                    else:
                        call_args, call_kwargs = [state], {}

                    ret = invoke_component(
                        instances, comp_name, method,
                        args=call_args, kwargs=call_kwargs,
                    )
                    if ret["ok"]:
                        manual_results[comp_name] = "ok"
                        info = self._reg.get(comp_name)
                        if info and info.invoke:
                            okey = info.invoke.get("output_key")
                            if okey:
                                state[okey] = ret["result"]
                    else:
                        manual_results[comp_name] = f"skip: {ret.get('error', '')[:40]}"

                if manual_results:
                    return {"via": "manual_adapted", "rule": rule_id, **manual_results}

            # 非 invoke 类型规则（transform/fuse），走 wiring loader
            result = loader.wire(
                rule_id,
                source_instances=instances,
                state=state,
            )
            if result.get("ok"):
                out: Dict[str, Any] = {"via": "wiring_groups", "rule": rule_id}
                wire_result = result.get("result", {})
                if isinstance(wire_result, dict):
                    out.update(wire_result)
                return out
        except Exception as e:
            _logger.debug("wiring dispatch for stage '%s' failed: %s", stage_name, e)

        return None

    def _get_regions_for_stage(self, stage_name: str) -> List[str]:
        """根据阶段名获取关联的脑区ID"""
        flow_cfg = self._reg.get_information_flow_config()
        stages = flow_cfg.get("serial_stages", [])
        
        for stage in stages:
            if stage.get("stage") == stage_name:
                brain_regions = stage.get("brain_regions", [])
                return brain_regions
        
        return []

    # ── P35: 委托方法（薄委托到共享层组件） ──

    # --- 委托到 SensoryMotorProcessor ---

    def _compute_stimulus_intensity(self, input_data: Dict[str, Any]) -> float:
        """P35: 委托给共享层 SensoryMotorProcessor"""
        return self._sensory_motor._compute_stimulus_intensity(input_data)

    def _compute_modality_intensities(self, input_data: Dict[str, Any]) -> Dict[str, float]:
        """P35: 委托给共享层 SensoryMotorProcessor"""
        return self._sensory_motor._compute_modality_intensities(input_data)

    def _route_modalities(self, input_data: Dict[str, Any], state: Dict[str, Any]):
        """P35: 委托给共享层 SensoryMotorProcessor"""
        return self._sensory_motor._route_modalities(input_data, state)

    def _fuse_multimodal_subspace(self, state: Dict[str, Any]) -> Optional[Any]:
        """P35: 委托给共享层 SensoryMotorProcessor"""
        return self._sensory_motor._fuse_multimodal_subspace(state)

    def _drive_motor_from_input(self, state: Dict[str, Any],
                                input_tensor: torch.Tensor,
                                source: str = "touch") -> Optional[Dict[str, Any]]:
        """P35: 委托给共享层 SensoryMotorProcessor"""
        return self._sensory_motor._drive_motor_from_input(state, input_tensor, source)

    def _touch_motor_closed_loop(self, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """P35: 委托给共享层 SensoryMotorProcessor"""
        return self._sensory_motor._touch_motor_closed_loop(state)

    # --- 委托到 ComponentIORouter ---

    def _inject_consciousness_decoder_output(self, state: Dict[str, Any]) -> None:
        """阶段3：调用意识解码器和预测器，把输出注入 state 字典。

        让可训练的 consciousness_decoder / consciousness_predictor 真正参与推理路径，
        而不是只在测试脚本里被调用。失败时静默，由下游组件回退到手工公式。
        """
        core = self.get_core() if hasattr(self, 'get_core') else None
        if core is None:
            state['_decoder_available'] = False
            return

        try:
            if hasattr(core, 'decode_consciousness'):
                semantic = core.decode_consciousness()
                if semantic is not None:
                    import numpy as np
                    state['semantic_vector'] = self._to_numpy_or_tensor(semantic)
                    state['_decoder_available'] = True

            if hasattr(core, 'predict_consciousness_features'):
                features = core.predict_consciousness_features()
                if features is not None:
                    import numpy as np
                    feat_np = self._to_numpy_or_tensor(features)
                    # 7维：eci, phi, gwt, activation, coherence, valence, arousal
                    state['predicted_consciousness'] = {
                        'eci': float(np.clip(feat_np[0], 0.0, 1.0)),
                        'phi_mixture': float(np.clip(feat_np[1], 0.0, 1.0)),
                        'gwt_ignition': float(np.clip(feat_np[2], 0.0, 1.0)),
                        'activation_ratio': float(np.clip(feat_np[3], 0.0, 1.0)),
                        'coherence': float(np.clip(feat_np[4], 0.0, 1.0)),
                        'valence': float(np.clip(feat_np[5], -1.0, 1.0)),
                        'arousal': float(np.clip(feat_np[6], 0.0, 1.0)),
                    }
                    state['_predictor_available'] = True
        except Exception as e:
            _logger.debug("意识解码器调用失败（使用回退）: %s", e)
            state['_decoder_available'] = False
            state['_predictor_available'] = False

    def _inject_concept_stream_output(self, state: Dict[str, Any]) -> None:
        """阶段7：调用概念流解码器，从矩阵状态生成字级语言输出。

        这是输出侧的关键：认知矩阵的意识状态不再只是内部指标，
        而是通过可训练的解码器转化为实际的语言输出。
        整个链路端到端可微，支持反向传播训练核心矩阵。
        """
        core = self.get_core() if hasattr(self, 'get_core') else None
        if core is None:
            state['_concept_stream_available'] = False
            return

        try:
            # [Phase 8-耦合] 四头语义调制优先（bridge 在岗；失败降级原链路）
            try:
                from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
                _bridge = E2ELanguageBridge.get_instance()
                # [Phase 8-耦合-感知] 传感知帧：语言生成真正"感知到什么 → 表达什么"
                _percept = state.get("_perception") or {}
                _res = _bridge.generate_with_intent(
                    core, state.get("_input_text", ""), perception=_percept)
                if _res is not None:
                    state['concept_stream'] = _res
                    state['_concept_stream_available'] = True
                    state['concept_text'] = _res.get('text', '')
                    return
            except Exception as e:
                _logger.debug("_inject_concept_stream_output 操作失败: %s", e)  # 四头调制不可用 → 原链路
            if hasattr(core, 'generate_concept_stream'):
                _cs_cfg = self._config.get("brain_assembler", {}).get("concept_stream", {})
                result = core.generate_concept_stream(
                    max_len=_cs_cfg.get("max_len", 32),
                    temperature=_cs_cfg.get("temperature", 0.7),
                    top_k=_cs_cfg.get("top_k", 20))
                if result is not None:
                    state['concept_stream'] = result
                    state['_concept_stream_available'] = True
                    state['concept_text'] = result.get('text', '')
        except Exception as e:
            _logger.debug("概念流解码器调用失败: %s", e)
            state['_concept_stream_available'] = False

    def _inject_spatial_attention_to_core(self, state: Dict[str, Any]) -> None:
        """[P750 B1] 把空间梯度注意力输出真实融合进认知矩阵——接通设计好却未接线的消费方。

        背景（P749 B4 停算根因复审）：SpatialGradientAttention.forward 返回 dict
        （attended_output / attention_weights / gate / alpha / beta / ...），association 阶段
        invoke 契约把它写入 state['spatial_grad_attn_out']。CognitiveMatrixCore 早已继承
        SpatialAttentionFusionMixin.fuse_spatial_attention（spatial_attention_fusion_mixin.py
        docstring 明示「把空间注意力梯度的输出融合进认知矩阵 4D 状态张量，作为全脑统筹
        的空间感知通道」）——即本组件的设计消费方，此前全库零调用（输出孤儿）。

        本方法即该设计消费点：attended_output → 矩阵 4D 状态（_fuse_state 可微融合，梯度可
        回流），attention_weights → 注意能量/coherence 通道。接通后输出不再是自嗨孤儿。

        L8 降级：输出缺失/非 dict/无 attended_output/无 core/异常 → 静默跳过，置
        state['spatial_fused_to_core']=False，不破坏主链路、不覆盖 matrix_core 阶段已产的
        matrix_state。
        """
        try:
            spatial_out = state.get("spatial_grad_attn_out")
            if not isinstance(spatial_out, dict):
                state["spatial_fused_to_core"] = False
                return
            attended = spatial_out.get("attended_output")
            weights = spatial_out.get("attention_weights")
            if attended is None:
                state["spatial_fused_to_core"] = False
                return

            core = self.get_core() if hasattr(self, "get_core") else None
            if core is None:
                core = state.get("cognitive_matrix_core")
            if core is None or not hasattr(core, "fuse_spatial_attention"):
                state["spatial_fused_to_core"] = False
                return

            # 可微融合进矩阵 4D 状态（内部更新 core._state_param + consciousness_energy）
            core.fuse_spatial_attention(attended, weights)
            state["spatial_fused_to_core"] = True
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("空间注意力融合进矩阵失败(降级): %s", str(e)[:120])
            state["spatial_fused_to_core"] = False

    def _generate_text_output(
        self,
        state: Dict[str, Any],
        consciousness_result: Optional[Dict[str, Any]],
        input_data: Dict[str, Any],
    ) -> str:
        """P35: 委托给共享层 ComponentIORouter"""
        return self._io_router._generate_text_output(state, consciousness_result, input_data)

    def _prepare_component_input(
        self, component: Any, state: Dict[str, Any],
        target_method: str = "",
    ) -> tuple:
        """P35: 委托给共享层 ComponentIORouter"""
        return self._io_router._prepare_component_input(component, state, target_method)

    def _auto_inject_core(self):
        """自动创建并注入 CognitiveMatrixCore（当外部未通过 BrainSoul 注入时）。

        从 YAML matrix_core 配置读取参数，创建核心实例并注入 matrix_core 脑区。
        失败时静默降级，pipeline 仍可运行（但无意识解码器/概念流输出）。
        """
        try:
            import importlib
            core_cfg = self._reg.get_matrix_core_config() or {}
            class_path = core_cfg.get("class_path", "common.L4_1_models.matrix.core")
            class_name = core_cfg.get("class_name", "CognitiveMatrixCore")
            params = dict(core_cfg.get("default_config", {}))
            params.setdefault("time_steps", 16)
            params.setdefault("entity_dim", 128)
            params.setdefault("relation_dim", 64)
            params.setdefault("state_dim", 256)

            try:
                from common.L4_1_models.matrix.four_separation_manager import get_four_separation_manager
                params["separation_manager"] = get_four_separation_manager()
            except Exception as e:
                _logger.debug("四分离管理器加载失败: %s", e)

            mod = importlib.import_module(class_path)
            cls = getattr(mod, class_name)
            core = cls(**params)
            self.inject_core(core)
            _logger.info("自动注入 CognitiveMatrixCore（%s参数）", len(params))
        except Exception as e:
            _logger.debug("自动注入核心失败（pipeline将降级运行）: %s", e)

    def _load_language_weights_to_core(self) -> None:
        """[Phase 10-补丁8 P0-4] 语言权重加载到系统装配的 core（推理统一消费训练产物）。

        训练整体统一：系统推理直接加载统一训练引擎/训练脚本产出的 checkpoint，
        替代"新建随机实例"（补丁5 审计差距）。L8：缺失/失败 → 静默降级回退随机实例。
        """
        core = self.get_core() if hasattr(self, "get_core") else None
        if core is None:
            return
        try:
            from common.L4_0_engines.cognitive.language_checkpoint import LanguageCheckpoint
            _lc = LanguageCheckpoint.get_instance()
            _bridge = None
            try:
                from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
                _bridge = E2ELanguageBridge.get_instance()
            except Exception as e:
                _logger.debug("_load_language_weights_to_core 操作失败: %s", e)
            if _lc.load_language_weights(core=core, bridge=_bridge):
                _logger.info("[Phase 10-补丁8] 推理统一加载: 训练产物已载入系统 core")
        except Exception as e:
            _logger.debug("语言权重加载降级(推理回退随机实例): %s", e)

    @staticmethod
    def _detect_expected_input_dim(component: Any, target_method: str = "") -> Optional[int]:
        """P35: 委托给共享层 ComponentIORouter（静态方法）"""
        return ComponentIORouter._detect_expected_input_dim(component, target_method)

