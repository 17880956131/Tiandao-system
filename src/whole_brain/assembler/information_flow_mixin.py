# -*- coding: utf-8 -*-
"""
DynamicBrainAssembler - 信息流运行Mixin

从 dynamic.py 中分离，遵循单文件不超过1000行的规则。

包含信息流运行相关的方法：
- run_information_flow: 运行信息流（核心方法）

设计理念：
- 配置驱动的管道引擎
- 三模式：run/train/daemon_tick
- 全脑梯度真实贯穿

[2026-09-03 创建] 代码长度治理专项
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict

_logger = logging.getLogger(__name__)


class InformationFlowMixin:
    """信息流运行Mixin

    提供信息流运行相关的方法。
    依赖主类的以下实例变量和方法：
    - self._reg: 组件注册表
    - self._regions: 脑区字典
    - self._current_mode: 当前模式
    - self._pipeline_engine: 管道引擎
    - 以及其他全脑模型相关的方法和属性
    """

    def run_information_flow(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """P36: 委托给统一管道引擎（配置驱动，替代原硬编码编排）

        [P2修复] 首次运行时自动加载端到端训练的解码器权重
        """
        if not getattr(self, '_trained_decoder_loaded', False):
            self._trained_decoder_loaded = True
            try:
                import os as _os
                import torch as _torch
                _dpath = _os.path.join("data", "checkpoints", "concept_decoder_e2e_trained.pt")
                if _os.path.exists(_dpath):
                    _core = self.get_core()
                    if _core is not None and hasattr(_core, "concept_decoder"):
                        _dec = _core.concept_decoder
                        _sd = _torch.load(_dpath, map_location="cpu")
                        _dec.load_state_dict(_sd, strict=False)
                        print("[系统] 已加载端到端训练解码器权重")
            except Exception as e:
                _logger.debug("run_information_flow 操作失败: %s", e)  # L8

        import numpy as np

        # [自动传感器接入] 当input_data中vision/audio/touch为None时，
        # 从UnifiedSensorPool自动读取最新传感器帧，实现硬件数据→全脑模型自动流转
        if isinstance(input_data, dict):
            try:
                from common.L4_0_engines.hardware.sensors.sensor.pool.orchestrator import UnifiedSensorPool
                _sp = UnifiedSensorPool.get_instance()
                if input_data.get("vision") is None:
                    _cam = _sp.get_latest("camera/rgb")
                    if _cam is not None and _cam.data is not None:
                        input_data["vision"] = _cam.data
                        input_data["_vision_source"] = _cam.source
                if input_data.get("audio") is None:
                    _aud = _sp.get_latest("audio/raw")
                    if _aud is not None and _aud.data is not None:
                        input_data["audio"] = _aud.data
                        input_data["_audio_source"] = _aud.source
                if input_data.get("touch") is None:
                    _touch = _sp.get_latest("touch/coord")
                    if _touch is not None and _touch.data is not None:
                        input_data["touch"] = _touch.data
            except Exception as e:
                _logger.debug("run_information_flow 操作失败: %s", e)  # L8: 传感器池不可用时不影响主链路

            # [视觉特征提取] 对原始帧调用VisionEncoder提取128维语义特征
            # 原始帧保留在input_data["vision"]，特征存入input_data["vision_features"]
            # 供_perception和四头语义调制使用，让全脑模型"理解"视觉内容而非只"看到"像素
            _vis_frame = input_data.get("vision")
            if _vis_frame is not None and hasattr(_vis_frame, 'shape') and len(_vis_frame.shape) == 3:
                try:
                    if not hasattr(self, '_vision_encoder') or self._vision_encoder is None:
                        from common.L4_0_engines.vision.visual.encoder import VisionEncoderVisual
                        self._vision_encoder = VisionEncoderVisual(model_type='lightweight')
                        self._vision_encoder.initialize()
                    _vis_result = self._vision_encoder.extract_features(_vis_frame)
                    input_data["vision_features"] = _vis_result.get("visual_features", [])
                    input_data["vision_meta"] = {
                        "brightness": _vis_result.get("brightness", 0),
                        "contrast": _vis_result.get("contrast", 0),
                        "mean_color": _vis_result.get("mean_color", (0,0,0)),
                        "feature_dim": _vis_result.get("feature_dim", 128),
                    }
                except Exception as e:
                    _logger.debug("run_information_flow 操作失败: %s", e)  # L8: 编码器失败时不影响主链路

            # [音频特征提取] 对原始波形调用统一多模态编码器提取256维语义特征
            # 对标视觉特征提取，让全脑模型听懂声音内容而非只听到波形
            _aud_frame = input_data.get("audio")
            if _aud_frame is not None:
                try:
                    import numpy as _np
                    _aud_arr = _np.asarray(_aud_frame, dtype=_np.float32).flatten()
                    if _aud_arr.size > 0:
                        if not hasattr(self, '_unified_encoder') or self._unified_encoder is None:
                            from common.L4_1_models.integrations.unified_multimodal_encoder import get_unified_encoder
                            self._unified_encoder = get_unified_encoder(latent_dim=256)
                        _aud_latent = self._unified_encoder.encode_audio(_aud_arr)
                        _aud_energy = float(_np.sqrt(_np.mean(_aud_arr ** 2))) if _aud_arr.size > 0 else 0.0
                        input_data["audio_features"] = _aud_latent.tolist()
                        input_data["audio_meta"] = {
                            "energy": _aud_energy,
                            "feature_dim": 256,
                            "sample_count": int(_aud_arr.size),
                            "source": input_data.get("_audio_source", "unknown"),
                        }
                except Exception as e:
                    _logger.debug("run_information_flow 操作失败: %s", e)  # L8: 音频编码器失败时不影响主链路

            # [多模态概念对齐] 感知输入→概念检索→对齐结果注入state
            # 用视觉/听觉/触觉特征检索最接近的概念，供语言生成和意识计算参考
            try:
                from common.L4_1_models.integrations.multimodal_concept_aligner import MultimodalConceptAligner
                _aligner = MultimodalConceptAligner.get_instance(embedding_dim=256)
                _matched_concepts = {}
                # 视觉特征→概念检索
                _vis_feat = input_data.get("vision_features")
                if _vis_feat is not None and _aligner.concept_count() > 0:
                    import numpy as _np
                    _vis_arr = _np.asarray(_vis_feat, dtype=_np.float32).flatten()
                    _vis_matches = _aligner.retrieve_by_embedding(_vis_arr, top_k=3)
                    if _vis_matches:
                        _matched_concepts["vision"] = [{"name": n, "score": float(s)} for n, s in _vis_matches]
                # 听觉特征→概念检索
                _aud_feat = input_data.get("audio_features")
                if _aud_feat is not None and _aligner.concept_count() > 0:
                    import numpy as _np
                    _aud_arr = _np.asarray(_aud_feat, dtype=_np.float32).flatten()
                    _aud_matches = _aligner.retrieve_by_embedding(_aud_arr, top_k=3)
                    if _aud_matches:
                        _matched_concepts["audio"] = [{"name": n, "score": float(s)} for n, s in _aud_matches]
                # 文本输入→概念检索
                _input_text = input_data.get("text")
                if isinstance(_input_text, str) and _input_text and _aligner.concept_count() > 0:
                    _text_matches = _aligner.retrieve("semantic", _input_text, top_k=3)
                    if _text_matches:
                        _matched_concepts["text"] = [{"name": n, "score": float(s)} for n, s in _text_matches]
                if _matched_concepts:
                    input_data["_matched_concepts"] = _matched_concepts
            except Exception as e:
                _logger.debug("run_information_flow 操作失败: %s", e)  # L8: 概念对齐失败不影响主链路

        # 同步 regions 引用（引擎持有的是引用，但需确保最新）
        self._pipeline.set_regions(self._regions)

        # 注入上下文（睡眠模式判定）
        context = {
            "current_mode": self._current_mode,
            "is_sleeping": self._current_mode == "sleep_consolidation",
        }

        result = self._pipeline.run(input_data, context)

        # 兼容旧接口：提取常用字段
        state = result.get("state", {})
        stage_results = result.get("stage_results", [])

        # [视觉认知管道] YOLO检测 → 语义提取 → 波值 → SNN脉冲 → 认知状态
        # 结果注入state["visual_cognitive"]，供意识计算和GWT参考
        if isinstance(input_data, dict):
            _vis_frame = input_data.get("vision")
            if _vis_frame is not None and hasattr(_vis_frame, 'shape') and len(_vis_frame.shape) == 3:
                # 确保管道初始化（独立try，不被YOLO失败影响）
                if not hasattr(self, '_visual_cog_pipeline') or self._visual_cog_pipeline is None:
                    try:
                        from common.L4_0_engines.vision.visual.pipeline import VisualCognitivePipeline
                        self._visual_cog_pipeline = VisualCognitivePipeline()
                    except Exception:
                        self._visual_cog_pipeline = None
                # YOLO检测（独立try，失败时用空检测）
                _detections = []
                if not hasattr(self, '_yolo_chain') or self._yolo_chain is None:
                    try:
                        from common.L4_0_engines.vision.yolo.vision.chain import YOLOVisionChain
                        self._yolo_chain = YOLOVisionChain()
                    except Exception:
                        self._yolo_chain = None
                if self._yolo_chain is not None:
                    try:
                        _dets = self._yolo_chain.detect(_vis_frame)
                        _detections = [d.to_dict() if hasattr(d, 'to_dict') else d for d in _dets]
                    except Exception:
                        _detections = []
                # 管道处理（独立try，确保一定执行）
                if self._visual_cog_pipeline is not None:
                    try:
                        _vc_state = self._visual_cog_pipeline.process(_detections)
                        state["visual_cognitive"] = {
                            "awareness": getattr(_vc_state, 'awareness', 0.0),
                            "attention": getattr(_vc_state, 'attention', 0.0),
                            "energy": getattr(_vc_state, 'energy', 0.0),
                            "coherence": getattr(_vc_state, 'coherence', 0.0),
                            "detection_count": len(_detections),
                            "dominant_categories": getattr(_vc_state, 'dominant_categories', {}),
                        }
                    except Exception as _vc_e:
                        state["visual_cognitive"] = {"error": str(_vc_e)[:100], "detection_count": len(_detections)}

            # [P901 2026-10-27] 视觉→云台联动（真实触发源，闭合 P899 挂账
            #   "execute 零调用方"）：真实帧差分 → 运动量超阈 → camera_look_*
            #   → motor_cortex.plan → action_executor.execute → bridge → gateway。
            try:
                state["_p901_motor_trigger"] = self._p901_vision_ptz_trigger(input_data)
            except Exception as _p901_e:  # noqa: BLE001 — L8
                state["_p901_motor_trigger"] = {"triggered": False,
                                                "error": str(_p901_e)[:100]}

            # [P579] 源语义标记收集（模型可读路径）：感知→模型可读的来源摘要
            # 收集 _vision_source / 感知适配器 get_sensory_sources() / _body_meta / _spatial_meta
            # → state["perception_sources"]。全程 L8 包裹，失败不影响主链路。
            try:
                from common.L3_0_base.config.config_router import (
                    load_yaml_config as _lyc,
                )
                _sh_cfg = _lyc("services_vision_hud", required=False) or {}
                _sh_seg = _sh_cfg.get("vision_hud", _sh_cfg) or {}
                if _sh_seg.get("source_tag_consumed", True):
                    import time as _time
                    _vision_src = input_data.get("_vision_source", "unknown")
                    # 感知适配器源语义标记（P509：screen|camera|mixed）
                    # 懒加载单例；导入/启动失败 → "unknown"（诚实降级）
                    _sensory = "unknown"
                    try:
                        from common.L4_0_engines.research.perception.system_adapter import (
                            get_perception_adapter,
                        )
                        _sensory = get_perception_adapter().get_sensory_sources()
                    except Exception:
                        _sensory = "unknown"
                    state["perception_sources"] = {
                        "vision_source": _vision_src,
                        "sensory_sources": _sensory,
                        "body": input_data.get("_body_meta"),
                        "spatial": input_data.get("_spatial_meta"),
                        "timestamp": _time.time(),
                    }
            except Exception as e:
                _logger.debug("run_information_flow 操作失败: %s", e)

            # [音频认知管道] 音频特征 → 语义提取 → 波值 → SNN脉冲 → 认知状态
            # 对标视觉认知管道，结果注入state["audio_cognitive"]
            _aud_feat = input_data.get("audio_features")
            if _aud_feat is not None:
                try:
                    import numpy as _np
                    _aud_feat_arr = _np.asarray(_aud_feat, dtype=_np.float32).flatten()
                    _aud_energy = input_data.get("audio_meta", {}).get("energy", 0.0) if isinstance(input_data.get("audio_meta"), dict) else 0.0
                    if not hasattr(self, '_audio_cog_pipeline') or self._audio_cog_pipeline is None:
                        from common.L4_0_engines.audio.acoustic.pipeline import AudioCognitivePipeline
                        self._audio_cog_pipeline = AudioCognitivePipeline()
                    if self._audio_cog_pipeline is not None:
                        _ac_state = self._audio_cog_pipeline.process(_aud_feat_arr, energy=_aud_energy)
                        state["audio_cognitive"] = {
                            "awareness": _ac_state.get("awareness", 0.0),
                            "attention": _ac_state.get("attention", 0.0),
                            "energy": _ac_state.get("energy", 0.0),
                            "coherence": _ac_state.get("coherence", 0.5),
                            "spike_count": _ac_state.get("spike_count", 0),
                            "dominant_sounds": _ac_state.get("dominant_sounds", {}),
                            "entity_count": _ac_state.get("entity_count", 0),
                        }
                except Exception as _ac_e:
                    state["audio_cognitive"] = {"error": str(_ac_e)[:100]}

        # [Phase 8-耦合-闭环补齐] 反馈回路落地执行（4 个纸面回路 → state 增益）
        # 丘脑-皮层 / 前额叶-感觉 / 多巴胺-可塑性 / 记忆巩固；失败降级不影响主链路
        try:
            from common.L4_0_engines.cognitive.feedback_loops_executor import (
                FeedbackLoopsExecutor,
            )
            _fl_exec = FeedbackLoopsExecutor.get_instance()
            state["feedback_loops_result"] = _fl_exec.apply(state, context)
        except Exception as _fl_e:  # noqa: BLE001 — L8
            logger.debug("反馈回路执行降级: %s", _fl_e)

        # 神经递质调制（引擎不处理，由 dynamic.py 自行调度）
        neurotransmitter_result = None
        if any(k.startswith("auto_nt_") for k in state):
            neurotransmitter_result = {}
            for k, v in list(state.items()):
                if k.startswith("auto_nt_"):
                    neurotransmitter_result[k.replace("auto_nt_", "")] = v
        if neurotransmitter_result:
            self._apply_neurotransmitter_modulation(neurotransmitter_result)

        # 液态输出反馈
        brain_fluid_result = state.get("auto_brain_fluid")
        if brain_fluid_result and isinstance(brain_fluid_result, dict) and \
           brain_fluid_result.get("cognitive_delta") is not None:
            self._apply_fluid_modulation(brain_fluid_result["cognitive_delta"])

        # 情绪调制 + 感受记忆 + 生存策略（引擎不处理，由 dynamic.py 补充）
        emotion_result = self._apply_emotion_modulation(state)
        if emotion_result:
            state["emotion_state"] = emotion_result

        # 代谢 + 多巴胺
        metabolism_result = self._update_metabolism(state)
        energy_gain = self._apply_energy_behavior_feedback(state)
        dopamine_result = self._update_endogenous_dopamine(state, energy_gain)
        qualia_result = self._update_qualia_memory(state)
        qualia_pref = self._apply_qualia_preference(state)
        survival = self._select_survival_action(state)

        # 觉醒状态更新
        cons_metrics = state.get("consciousness_metrics", {})
        self._update_awakening_state(state, cons_metrics)

        # ═══ 世界模型预测-校正闭环接入 ═══
        # [世界模型接入] 用当前认知状态做预测-校正，预测结果注入state供意识计算和语言生成使用
        try:
            from common.L4_0_engines.cognitive.world_model_gateway import WorldModelGateway
            _wmg = WorldModelGateway.get_instance()
            # 从state提取当前状态向量（优先用semantic_vector，回退用感知融合）
            _current_state = state.get("semantic_vector")
            if _current_state is None:
                _current_state = state.get("multimodal_subspace")
            if _current_state is not None:
                import numpy as np
                if hasattr(_current_state, "cpu"):
                    _current_state = self._to_numpy_or_tensor(_current_state)
                if isinstance(_current_state, np.ndarray):
                    _current_state = _current_state.flatten().tolist()[:64]
                elif isinstance(_current_state, list):
                    _current_state = _current_state[:64]
            # 预测-校正闭环：observation用当前state的感知数据
            _wm_result = _wmg.predict_correct(
                current_state=_current_state,
                action=None,
                observation=_current_state,  # 当前状态作为观测
            )
            if _wm_result is not None:
                state["world_model_prediction"] = _wm_result.get("next_state")
                state["world_model_uncertainty"] = _wm_result.get("uncertainty")
                state["world_model_prior"] = _wm_result.get("prior_state")
                state["world_model_gain_used"] = _wm_result.get("gain_used", False)
                state["_world_model_available"] = True
                # 把预测结果注入感知上下文，供四头语义调制使用
                if not isinstance(state.get("_perception"), dict):
                    state["_perception"] = {}
                state["_perception"]["world_model_pred"] = _wm_result.get("next_state")
        except Exception as _wm_e:  # noqa: BLE001 — L8
            logger.debug("世界模型预测-校正闭环降级: %s", _wm_e)
            state["_world_model_available"] = False

        # ═══ 阶段3：意识解码器 + 预测器接入主路径 ═══
        # 从矩阵状态通过可训练模块生成语义向量和意识特征
        # 替代原来的 numpy 手工公式，让意识从"投影"变为"涌现"
        self._inject_consciousness_decoder_output(state)

        # ═══ 阶段7：概念流解码器 — 输出侧可训练生成 ═══
        # 认知矩阵状态 → 概念流解码器 → 字级语言输出
        # 关键：整个链路端到端可微，支持反向传播训练核心矩阵
        # [Phase 8-耦合] 注入输入文本供四头语义调制使用
        if isinstance(input_data, dict):
            # 注意：input_data["text"] 可能是 768 维向量（内部模型路径），不能直接用 Python or 判断
            _raw_text = input_data.get("text")
            if not isinstance(_raw_text, str):
                _raw_text = input_data.get("input")
            if not isinstance(_raw_text, str):
                _sm = input_data.get("_scene_meta")
                if isinstance(_sm, dict):
                    _raw_text = _sm.get("text")
            state["_input_text"] = _raw_text if isinstance(_raw_text, str) else (
                str(_raw_text) if _raw_text is not None else ""
            )
            # [Phase 8-耦合-感知] 透传感知帧（vision/audio/touch）+ 视觉特征供四头感知语义调制
            state["_perception"] = {
                k: input_data.get(k) for k in ("vision", "audio", "touch", "vision_features", "vision_meta", "audio_features", "audio_meta")
                if input_data.get(k) is not None
            }
            # [Phase 8-耦合-联网] 透传查询意图（用户输入文本）供 HUD 联网知识提示
            state["_perception"]["_input_text"] = state.get("_input_text", "")
            # [P988] L0 系统传感器读数注入感知帧（cpu/mem/disk/net/battery/temp）
            # 修"真通道假死"断点：sensor.py register_sensor 此前全 src/ 无生产实例化，
            # psutil 硬件读数从未进 state["_perception"]。此处经 get_global_sensor_manager()
            # 懒加载单例 + 5s 节流缓存（避免每帧阻塞 cpu_percent(interval=0.1)）。
            # L8 降级：任何异常静默跳过，不破坏主链路；下游 E2ELanguageBridge 在
            # perception["sensors"] 里看到硬件状态，让语言生成能"感知到机器自身负载"。
            try:
                _now_sensors = time.time()
                if not hasattr(self, "_last_sensors_ts") or _now_sensors - getattr(self, "_last_sensors_ts", 0.0) >= 5.0:
                    from common.L0_0_adapters.hardware.sensor import get_global_sensor_manager
                    _mgr = get_global_sensor_manager()
                    self._cached_sensors = _mgr.read_all()
                    self._last_sensors_ts = _now_sensors
                if isinstance(getattr(self, "_cached_sensors", None), dict) and self._cached_sensors:
                    state["_perception"]["sensors"] = self._cached_sensors
            except Exception as _sens_e:  # noqa: BLE001 — L8
                _logger.debug("L0 系统传感器注入 _perception 降级: %s", _sens_e)
            # [世界模型预测注入感知] _perception在此处重建，补注world_model_pred供四头调制
            if state.get("world_model_prediction") is not None:
                state["_perception"]["world_model_pred"] = state["world_model_prediction"]
            # [多模态概念对齐] 把检索到的概念注入_perception，供四头语义调制和语言生成使用
            _matched = input_data.get("_matched_concepts")
            if _matched is not None:
                state["_perception"]["matched_concepts"] = _matched
                state["matched_concepts"] = _matched
            # [Phase 8-耦合-闭环补齐] 具身自我认知注入：本体感觉（硬件状态→body）
            # + 屏幕自视（屏幕帧→screen）+ 自我认知状态（"我是笔记本→能不能动"）
            # 感知融合的通用模态循环会自动把 body/screen 编码进感知语义
            try:
                from common.L4_0_engines.cognitive.embodied_self_awareness import (
                    EmbodiedSelfAwareness,
                )
                _esa = EmbodiedSelfAwareness.get_instance()
                _esa.inject(state["_perception"])
            except Exception as _esa_e:  # noqa: BLE001 — L8
                logger.debug("具身自我认知注入降级: %s", _esa_e)
            # [Phase 10-补丁24-脑干] 脑干调节注入：RAS 唤醒/脑桥节律/延髓稳态（L8 降级）
            try:
                from common.L4_0_engines.cognitive.brainstem import BrainstemRegulator
                state["_perception"]["brainstem"] = BrainstemRegulator().regulate()
            except Exception as _bs_e:  # noqa: BLE001 — L8
                logger.debug("脑干调节注入降级: %s", _bs_e)
            # [Phase 10-补丁10] 世界模型运行时预测：看到→预测（魂侧预测基座接入运行时）
            try:
                from common.L4_0_engines.cognitive.world_model_runtime import (
                    WorldModelRuntimeBridge,
                )
                WorldModelRuntimeBridge.get_instance().observe(state)
            except Exception as _wm_e:  # noqa: BLE001 — L8
                logger.debug("世界模型运行时预测降级: %s", _wm_e)
        self._inject_concept_stream_output(state)

        # 统一 consciousness 输出：预测器可用时优先使用预测器值
        # 解决"两套意识系统并存"的问题
        predicted = state.get("predicted_consciousness")
        if predicted and isinstance(predicted, dict):
            cons_metrics = {**cons_metrics, **predicted}
            cons_metrics['source'] = 'consciousness_predictor'
        else:
            cons_metrics['source'] = 'handcrafted_formula'

        # 文本输出生成
        text_output = self._generate_text_output(state, cons_metrics, input_data)

        # [P128] 在线学习：推理即训练，用当前输入输出更新权重
        self._online_learning_step(input_data, state)

        return {
            "stages": len(stage_results),
            "stage_results": stage_results,
            "state": state,
            "stimulus_intensity": result.get("stimulus_intensity", 0.0),
            "consciousness": cons_metrics,
            "emotion": emotion_result,
            "metabolism": metabolism_result,
            "dopamine": dopamine_result,
            "qualia": qualia_result,
            "qualia_preference": qualia_pref,
            "survival": survival,
            "text_output": text_output,
            "concept_stream": state.get("concept_stream", {}),
            "concept_text": state.get("concept_text", ""),
            "gwt": state.get("gwt", {}),
            "rl_reward": state.get("rl_reward_signal", {}),
        }

    # ------------------------------------------------------------------
    def _p901_vision_ptz_trigger(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """[P901 2026-10-27] 视觉→云台联动决策（真实触发源，闭合 P899 挂账）。

        输入：input_data["vision"]（真实帧 ndarray HWC uint8）。
        流程：两帧真实差分 → 归一化运动量 motion（mean(absdiff)/255）+ 阈值像素质心方向
          → motion>0.15 且转动闸通过 → registry 取 motor_cortex.plan("camera_look_*")
          → registry 取 action_executor.execute(cmd) → bridge → gateway → 云台。
        闸：①帧间隔 min_gap=1.0s（自设设定值，文档披露）；②ptz_moving_now() False
          （物理链路闸；DigitalPtzExecutor 无 is_moving，数字链路恒 False，已披露）；
          ③gateway 频控兜底（不重复造闸）。
        阈值 0.15：依据 P898 实测 ContinuousMove→Stop 后 RTSP 抓帧像素差
          mean=58.73（/255≈0.23）转动后量级并留裕量；"0.5 阈值"在代码库/文档无出处。
        返回观测 dict（未触发时也返回，triggered=False，供回看/下游/日志）。
        禁假：零 randn/占位/伪目标；任何异常 L8 记录，不影响主链路。
        """
        import time as _p901_t
        import numpy as _p901_np
        _p901_frame = input_data.get("vision")
        _p901_rec = {"triggered": False, "action": None, "motion": None,
                     "direction": None, "reward": None,
                     "ts": _p901_t.time(), "reason": ""}
        if not (_p901_frame is not None and hasattr(_p901_frame, "shape")
                and len(_p901_frame.shape) == 3):
            return _p901_rec
        _p901_now = _p901_t.time()
        _p901_prev = getattr(self, "_p901_prev_frame", None)
        _p901_prev_ts = getattr(self, "_p901_prev_ts", 0.0)
        if _p901_prev is None:
            _p901_rec["reason"] = "first_frame_cached"
        elif (_p901_now - float(_p901_prev_ts)) < 1.0:
            _p901_rec["reason"] = "min_gap_wait"
        else:
            _p901_moving = False
            try:
                from common.L0_0_adapters.hardware.backend.variants.camera_ptz_executor import (
                    ptz_moving_now,
                )
                _p901_moving = bool(ptz_moving_now())
            except Exception:  # noqa: BLE001 — L8
                _p901_moving = False
            if _p901_moving:
                _p901_rec["reason"] = "ptz_moving_now"
            else:
                # 真实差分：灰度 → absdiff → 归一化运动量 + 阈值像素质心方向
                try:
                    import cv2 as _p901_cv2
                    _g0 = _p901_cv2.cvtColor(_p901_prev, _p901_cv2.COLOR_RGB2GRAY)
                    _g1 = _p901_cv2.cvtColor(_p901_frame, _p901_cv2.COLOR_RGB2GRAY)
                    if _g0.shape != _g1.shape:
                        _g1 = _p901_cv2.resize(_g1, (_g0.shape[1], _g0.shape[0]))
                    _diff = _p901_cv2.absdiff(_g0, _g1)
                except Exception:  # noqa: BLE001 — L8：cv2 不可用走 numpy 等价
                    _g0 = _p901_np.asarray(_p901_prev).mean(axis=2)
                    _g1 = _p901_np.asarray(_p901_frame).mean(axis=2)
                    if _g0.shape != _g1.shape:
                        _diff = None
                    else:
                        _diff = _p901_np.abs(
                            _g1.astype(_p901_np.int16) - _g0.astype(_p901_np.int16))
                if _diff is None:
                    _p901_rec["reason"] = "shape_mismatch"
                else:
                    _p901_motion = float(_p901_np.mean(_diff)) / 255.0
                    _p901_rec["motion"] = round(_p901_motion, 4)
                    _ys, _xs = _p901_np.nonzero(_diff > 12)
                    if len(_xs) > 50 and _p901_motion > 0.15:
                        _cx = float(_xs.mean()) / float(_diff.shape[1])
                        _cy = float(_ys.mean()) / float(_diff.shape[0])
                        if abs(_cx - 0.5) >= abs(_cy - 0.5):
                            _dir = "left" if _cx < 0.5 else "right"
                        else:
                            _dir = "up" if _cy < 0.5 else "down"
                        _p901_rec["direction"] = _dir
                        _p901_reg = getattr(self, "_reg", None)
                        _p901_mc = None
                        try:
                            if _p901_reg is not None:
                                _p901_mc = _p901_reg.get_preloaded("motor_cortex")
                                if _p901_mc is None:
                                    _p901_mc = _p901_reg.create_instance("motor_cortex")
                        except Exception:  # noqa: BLE001 — L8
                            _p901_mc = None
                        if _p901_mc is None:
                            _p901_rec["reason"] = "motor_cortex_unavailable"
                        else:
                            _p901_rec["action"] = f"camera_look_{_dir}"
                            _p901_cmd = _p901_mc.plan(
                                f"camera_look_{_dir}",
                                state_context={"motion": _p901_motion},
                                bg_value=0.0)
                            _p901_ae = None
                            try:
                                if _p901_reg is not None:
                                    _p901_ae = _p901_reg.get_preloaded("action_executor")
                            except Exception:  # noqa: BLE001 — L8
                                _p901_ae = None
                            if _p901_ae is None:
                                _p901_rec["reason"] = "action_executor_unavailable"
                            else:
                                _p901_exec = _p901_ae.execute(_p901_cmd)
                                _p901_rec["reward"] = float(_p901_exec.get("reward", 0.0))
                                _p901_rec["triggered"] = True
                                _p901_rec["reason"] = str(_p901_exec.get("result", ""))[:80]
                    else:
                        _p901_rec["reason"] = (
                            f"below_threshold(motion={_p901_motion:.3f})")
        # 每步缓存当前帧+ts（含首拍/闸拦截拍），供下一步差分
        if hasattr(_p901_frame, "shape"):
            self._p901_prev_frame = _p901_frame
            self._p901_prev_ts = _p901_t.time()
        return _p901_rec

