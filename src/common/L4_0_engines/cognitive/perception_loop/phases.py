# -*- coding: utf-8 -*-
"""
UnifiedPerceptionLoop 感知-认知-执行阶段 (Mixin)

职责:
  - Phase 1: See  — 多模态感知 (YOLO/麦克风/触觉/光流)
  - Matrix↔Loop  — 认知矩阵读写通道 + 残差连接
  - Emergency     — 认知矩阵崩溃检测与紧急旁路
  - Phase 2: Think — 认知状态→动作规划
  - Phase 3: Speak+Act — 语音输出 + 抓取执行
  - Phase 4: Hear — 听觉/触觉/视觉反馈
  - _build_sensory_vector — YOLO检测→矩阵输入向量
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .unified.perception.loop.unified_perception_loop_types import (
    PerceptionData, CognitiveState, ActionPlan, FeedbackData,
)

logger = logging.getLogger("UnifiedPerceptionLoop")


class UnifiedPerceptionLoopPhasesMixin(BaseModule):
    """感知-认知-执行各阶段实现

    依赖:
      - self.yolo / self.registry / self.bridge (modules mixin)
      - self.cognitive / self.wave_bridge / self.kg (modules mixin)
      - self.output_validator / self.execution_guard / self.pipeline (modules mixin)
    """

    def _ensure_temporal_sync(self):
        """[P558] 惰性装配多模态时间同步器（感知循环接线，装配链强行穿透）

        穿透路径：IntegrationOrchestrator.get_system() → 系统单例 → 各模态组件
        （model_architecture 语言区域 / world_model_gateway / 音频引擎 / 视觉编码器）。
        多路径 getattr 防御：任何属性缺失 → None 降级；构造失败只试一次。
        真实注入效果取决于系统组件实际可用性（tick 内部自带降级容忍）。
        """
        if getattr(self, "_temporal_sync", None) is not None:
            return self._temporal_sync
        if getattr(self, "_temporal_sync_tried", False):
            return None
        self._temporal_sync_tried = True
        try:
            from common.L4_0_engines.cognitive.multimodal_temporal_synchronizer import (
                MultimodalTemporalSynchronizer)
            # 穿透到系统单例（强行注入真实模态组件）
            core = world_model = tts = asr = vision = None
            try:
                from common.L5_2_services.orchestrators.integration_orchestrator import (
                    IntegrationOrchestrator)
                system = IntegrationOrchestrator.get_system()
                # 语言区域：系统顶层 core（P558 自建装配）→ model_architecture
                # （架构容器）→ 容器内语言核心子路径
                core = getattr(system, "core", None) or None
                ma = getattr(system, "model_architecture", None) or None
                if core is None:
                    core = (getattr(ma, "core", None) or getattr(ma, "language", None)
                            or getattr(ma, "language_model", None) or ma)
                # 世界模型：world_model_gateway / world_model
                world_model = (getattr(system, "world_model_gateway", None)
                               or getattr(system, "world_model", None))
                # 音频：audio_engine / tts_engine / asr_engine / tts / asr
                audio = (getattr(system, "audio_engine", None)
                         or getattr(system, "unified_audio_engine", None))
                tts = (getattr(system, "tts_engine", None)
                       or getattr(audio, "tts", None) or getattr(audio, "synthesize", None) and audio)
                asr = (getattr(system, "asr_engine", None)
                       or getattr(audio, "asr", None) or audio)
                # 视觉：vision_encoder / vision
                vision = (getattr(system, "vision_encoder", None)
                          or getattr(system, "vision", None))
            except Exception as e:
                logger.warning("_ensure_temporal_sync 执行失败: %s", e)
            # 语言核心兜底：系统 core 不可用/接口不匹配（无 generate_concept_stream）
            # → 自建认知矩阵核心（概念流解码器，config 驱动装配）+ 注册解码器
            if core is None or not hasattr(core, "generate_concept_stream"):
                try:
                    from common.L4_1_models.matrix.core import CognitiveMatrixCore
                    _core = CognitiveMatrixCore()
                    if (getattr(_core, "concept_decoder", None) is not None
                            and not getattr(_core, "_decoders", {})):
                        _core.register_decoder("text", _core.concept_decoder, "text")
                    if hasattr(_core, "generate_concept_stream"):
                        core = _core
                except Exception as e:
                    logger.warning("_ensure_temporal_sync 执行失败: %s", e)
            self._temporal_sync = MultimodalTemporalSynchronizer(
                core=core, world_model=world_model, tts=tts, asr=asr,
                vision_encoder=vision, device="cpu")
            self._logger.info(
                "[P558] 多模态时间同步器已装配（穿透注入: core=%s world_model=%s tts=%s asr=%s vision=%s）",
                type(core).__name__ if core else None,
                type(world_model).__name__ if world_model else None,
                type(tts).__name__ if tts else None,
                type(asr).__name__ if asr else None,
                type(vision).__name__ if vision else None)
        except Exception as e:
            self._temporal_sync = None
            self._logger.debug("[P558] 时间同步器装配跳过: %s", str(e)[:60])
        return self._temporal_sync

    # ── Phase 1: See ──

    def _get_system_encoder(self, attr: str):
        """[P558] 惰性拉取系统顶层编码器（vision_encoder/audio_encoder）。

        一次失败后缓存 None（不重试）；系统未装配时降级跳过。
        """
        cache_key = f"_sys_enc_{attr}"
        if getattr(self, cache_key, None) is not None:
            return getattr(self, cache_key)
        enc = None
        try:
            from common.L5_2_services.orchestrators.integration_orchestrator import (
                IntegrationOrchestrator,
            )
            _sys = IntegrationOrchestrator.get_system()
            enc = getattr(_sys, attr, None)
        except Exception as e:  # noqa: BLE001 — L8 系统不可用降级
            logger.debug("_get_system_encoder 执行失败: %s", e)
            enc = None
        setattr(self, cache_key, enc)
        return enc

    def _phase_see(self, frame=None, **kwargs) -> PerceptionData:
        t0 = time.perf_counter()
        perception = PerceptionData()

        try:
            if frame is not None:
                yolo_result = self.yolo.detect(frame, conf_threshold=0.25)
            else:
                yolo_result = self.yolo.perceive_and_learn(conf_threshold=0.25)
            perception.frame_shape = yolo_result.frame_shape
            perception.yolo_detections = [
                {"class": obj.class_name,
                 "concept": yolo_result.concepts[i][0]
                     if i < len(yolo_result.concepts or []) else obj.class_name,
                 "confidence": obj.confidence,
                 "bbox": obj.bbox,
                 "center": obj.center,
                 "area_ratio": obj.area_ratio}
                for i, obj in enumerate(yolo_result.objects)
            ]
            perception.visual = {"detections": len(yolo_result.objects)}
            if yolo_result.wave_values:
                perception.visual["wave_count"] = len(yolo_result.wave_values)
        except Exception as e:
            logger.debug("YOLO感知失败: %s", str(e)[:60])

        mic = self.registry.get("microphone")
        if mic and hasattr(mic, "listen"):
            try:
                audio = mic.listen(1.0)
                perception.audio = {"frames": len(audio)}
            except Exception as e:
                logger.debug("_phase_see 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        touch = self.registry.get("touchpad")
        if touch and hasattr(touch, "position"):
            try:
                pos = touch.position()
                perception.tactile = {"position": pos}
            except Exception as e:
                logger.debug("_phase_see 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        try:
            if perception.frame_shape[0] > 0:
                frame = np.zeros((perception.frame_shape[0],
                                   perception.frame_shape[1], 3),
                                  dtype=np.uint8)
                for d in perception.yolo_detections[:3]:
                    b = d.get("bbox", [0, 0, 0, 0])
                    if len(b) >= 4:
                        x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
                        if 0 <= x1 < x2 <= perception.frame_shape[1] and \
                           0 <= y1 < y2 <= perception.frame_shape[0]:
                            frame[y1:y2, x1:x2, :] = 255
                motion = self.bridge.optical_flow.compute_motion(frame)
                if motion:
                    perception.optical_flow_motion = motion
                # [P558] 视觉编码器消费：重建帧（bbox 图）经编码器真实前向 → 感知特征
                _venc = self._get_system_encoder("vision_encoder")
                if _venc is not None:
                    _vf = np.asarray(_venc.encode(frame))
                    perception.visual["vision_features"] = _vf.tolist()
                    perception.visual["vision_feature_dim"] = int(_vf.size)
        except Exception as e:
            logger.debug("_phase_see 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        perception.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return perception

    # ── 矩阵输出通道 1: update(感知→矩阵) ──

    def _matrix_update_from_sensors(self, perception: PerceptionData):
        sensory_vec = self._build_sensory_vector(perception)
        try:
            self.cognitive.update(sensory_vec,
                                   residual=True,
                                   residual_weight=self._residual_matrix_weight)
        except Exception as e:
            logger.debug("认知矩阵更新失败(感知): %s", str(e)[:60])

    # ── 矩阵输出通道 2: get_state()→CognitiveState ──

    def _matrix_read_state(self, perception: PerceptionData,
                            query: str = "", concept: str = "",
                            **kwargs) -> CognitiveState:
        state = CognitiveState()

        try:
            cm_dict = self.cognitive.get_consciousness_state()
            if isinstance(cm_dict, dict):
                state.energy = cm_dict.get("energy", 0.5)
                state.entropy = cm_dict.get("entropy", 0.5)
                state.attention = cm_dict.get("attention", 0.5)
        except Exception as e:
            logger.debug("_matrix_read_state 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        detected_concepts: List[str] = []
        for d in perception.yolo_detections:
            cn = d.get("concept", "")
            if cn:
                detected_concepts.append(cn)

        active = concept or (detected_concepts[0] if detected_concepts else (
            (query[:12] if query else "未知")))
        state.active_concepts = [active] + detected_concepts[:4]

        if detected_concepts:
            try:
                for cn in detected_concepts[:3]:
                    vec = np.zeros(256, dtype=np.float32)
                    vec[0] = state.energy
                    vec[1] = state.entropy
                    vec[2] = state.attention
                    wv = self.wave_bridge.encoder.learn(cn, vec)
                    state.wave_values[cn] = {
                        "frequency": wv.frequency,
                        "energy": wv.energy,
                        "exposure_count": wv.exposure_count,
                    }
            except Exception as e:
                logger.debug("_matrix_read_state 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        try:
            node = self.kg.get_node(active)
            state.confidence = 0.7 if node else 0.3
        except Exception as e:
            logger.debug("_matrix_read_state 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        return state

    # ── 矩阵输出通道 3: get_consciousness_state→动作参数 ──

    def _matrix_get_action_drive(self, cognitive: CognitiveState
                                  ) -> Dict[str, Any]:
        drive: Dict[str, Any] = {"energy": cognitive.energy}
        try:
            fluc = self.cognitive.get_fluctuation_pattern()
            if isinstance(fluc, np.ndarray) and fluc.size > 0:
                drive["fluctuation_mean"] = float(np.mean(fluc))
                drive["fluctuation_std"] = float(np.std(fluc))
        except Exception as e:
            logger.debug("_matrix_get_action_drive 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])
        return drive

    # ── 矩阵输入通道 4: update(反馈→矩阵) ──

    def _matrix_update_from_feedback(self, feedback: FeedbackData,
                                      cognitive: CognitiveState):
        fb_vec = np.zeros(32, dtype=np.float32)
        idx = 0
        if feedback.tactile_reading:
            for k, v in feedback.tactile_reading.items():
                if isinstance(v, (int, float)) and idx < 32:
                    fb_vec[idx] = float(v); idx += 1
        fb_vec[30] = 1.0 if feedback.visual_change else 0.0
        fb_vec[31] = cognitive.energy

        try:
            self.cognitive.update(fb_vec)
        except Exception as e:
            logger.debug("_matrix_update_from_feedback 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

    # ── 矩阵修正 ──

    def _matrix_apply_correction(self, verification: Any,
                                  cognitive: CognitiveState,
                                  action: ActionPlan):
        if not verification.correction_detail:
            return

        detail = verification.correction_detail
        entity = detail.get("focus_entity", "")

        if entity:
            try:
                suggested = self.output_validator._fact.suggest_correction(
                    verification.contradictions[0] if verification.contradictions else "",
                    action.speech)
                if suggested and suggested != action.speech:
                    action.speech = suggested
                    action.corrections.append(detail)
            except Exception as e:
                logger.debug("_matrix_apply_correction 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])

    # ── 紧急旁路 ──

    def _is_matrix_broken(self) -> bool:
        try:
            state = self.cognitive.get_consciousness_state()
            energy = float(state.get("energy", 0))

            if np.isnan(energy) or np.isinf(energy):
                return True

            fluc_hist = getattr(self.cognitive, 'fluctuation_history', [])
            if energy <= 0 and len(fluc_hist) == 0:
                return self._tick > 3
        except Exception as e:
            logger.warning("_is_matrix_broken 执行失败: %s", e)
            return True
        return False

    def _emergency_bypass(self, perception: PerceptionData) -> ActionPlan:
        logger.critical("紧急旁路激活! 认知矩阵异常, 感知→直接停止。")

        dets = perception.yolo_detections
        obj_desc = ", ".join(
            d.get("concept", "?") for d in dets[:3]) if dets else "无"

        return ActionPlan(
            speech="[紧急] 认知矩阵异常。当前观察: %s。已停止。" % obj_desc,
            motion="emergency_stop",
            force_target=0.0,
            origin="emergency_bypass",
        )

    # ── Phase 2: Think ──

    def _phase_think(self, cognitive: CognitiveState,
                      query: str = "", **kwargs) -> ActionPlan:
        # [P558] 多模态时间同步器接线：每个感知-认知周期触发时间步同步（缺依赖自动降级）
        try:
            _ts = self._ensure_temporal_sync()
            if _ts is not None:
                _ts.tick(time.time())
        except Exception as e:
            logger.warning("_phase_think 执行失败: %s", e)

        plan = ActionPlan(origin="cognitive")

        concepts = cognitive.active_concepts
        if concepts and concepts[0] and concepts[0] != "未知":
            plan.speech = "我看到: %s。" % "、".join(concepts[:3])
            if query:
                plan.speech = "关于'%s': " % query[:15] + plan.speech
        elif query:
            plan.speech = "关于'" + query[:20] + "'，我在观察中。"
        else:
            plan.speech = "我在观察环境。"

        try:
            state_vec = np.array([
                cognitive.energy, cognitive.entropy,
                cognitive.attention, cognitive.confidence], dtype=np.float32)
            predicted = self.bridge.world_model.predict_future(
                state_vec, horizon=3)
            uncertainty = self.bridge.world_model.get_prediction_uncertainty(
                state_vec)
            if predicted is not None:
                plan.corrections.append({
                    "world_model_uncertainty": round(uncertainty, 3),
                    "prediction_steps": len(predicted) if hasattr(predicted, '__len__') else 3,
                })
        except Exception as e:
            logger.debug("_phase_think 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        return plan

    # ── Phase 3: Speak + Act ──

    def _get_system_heartbeat(self):
        """[P561] 惰性拉取系统认知心跳（HeartbeatEngine）。"""
        if getattr(self, "_sys_heartbeat", None) is not None:
            return getattr(self, "_sys_heartbeat")
        hb = None
        try:
            from common.L5_2_services.orchestrators.integration_orchestrator import (
                IntegrationOrchestrator,
            )
            _sys = IntegrationOrchestrator.get_system()
            hb = getattr(_sys, "heartbeat_engine", None)
        except Exception as e:  # noqa: BLE001 — L8 系统不可用降级
            logger.debug("_get_system_heartbeat 执行失败: %s", e)
            hb = None
        setattr(self, "_sys_heartbeat", hb)
        return hb

    def _get_system_action_registry(self):
        """[P561] 惰性拉取系统行动执行核心（ActionRegistry 单例）。

        一次失败后缓存 None 不重试；系统未装配时降级跳过。
        """
        if getattr(self, "_sys_action_registry", None) is not None:
            return getattr(self, "_sys_action_registry")
        reg = None
        try:
            from common.L5_2_services.orchestrators.integration_orchestrator import (
                IntegrationOrchestrator,
            )
            _sys = IntegrationOrchestrator.get_system()
            reg = getattr(_sys, "action_registry", None)
        except Exception as e:  # noqa: BLE001 — L8 系统不可用降级
            logger.debug("_get_system_action_registry 执行失败: %s", e)
            reg = None
        setattr(self, "_sys_action_registry", reg)
        return reg

    def _phase_speak_and_act(self, action: ActionPlan,
                              perception: PerceptionData,
                              cognitive: CognitiveState,
                              **kwargs) -> ActionPlan:
        plan = action

        try:
            result = self.pipeline.text(
                prompt=plan.speech if plan.speech else "描述你看到了什么。",
                energy=cognitive.energy,
            )
            if result.completed and result.output_text:
                plan.speech = result.output_text
            elif not plan.speech:
                concepts = cognitive.active_concepts
                if concepts and concepts[0]:
                    plan.speech = "我看到: %s。" % "、".join(concepts[:3])
                else:
                    plan.speech = "我在观察环境。"
        except Exception as e:
            logger.warning("_phase_speak_and_act 执行失败: %s", e)
            if not plan.speech:
                plan.speech = "我在观察中。"

        needs_grip = False
        for d in perception.yolo_detections:
            cn = d.get("concept", "")
            if cn in ("苹果", "橙子", "香蕉", "杯子", "瓶子"):
                needs_grip = True
                plan.motion = "grasp_" + cn
                break

        if needs_grip:
            exec_plan = (self.execution_guard._plan_from_action(plan)
                          if hasattr(self.execution_guard, "_plan_from_action")
                          else None)

            if exec_plan is not None:
                try:
                    guard_result = self.execution_guard.run(
                        exec_plan,
                        sensor_reader=lambda: {
                            "contact_force": 0.01 * self._tick % 1.0,
                            "surface_roughness": 0.3,
                            "hardness": 0.4,
                            "collision": 0,
                            "in_bounds": 1,
                            "energy_ok": 1,
                        },
                    )
                    if guard_result.completed:
                        gs = self.execution_guard.get_grip_state()
                        plan.force_target = gs.get("grip_force_N")
                except Exception as e:
                    logger.debug("_phase_speak_and_act 执行失败: %s", e)
                    import traceback
                    get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        if plan.speech:
            speaker = self.registry.get("speaker")
            if speaker and hasattr(speaker, "say"):
                try:
                    speaker.say(plan.speech)
                    speaker.runAndWait()
                except Exception as e:
                    logger.debug("_phase_speak_and_act 执行失败: %s", e)
                    import traceback
                    get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        # [P561] 认知心跳消费：ActionPlan 产出后记录心跳脉冲（意识信号随循环走）
        _hb = self._get_system_heartbeat()
        if _hb is not None:
            try:
                _hb.pulse(consciousness_signal={
                    "origin": "cognitive",
                    "concepts": len(cognitive.active_concepts or []),
                    "energy": getattr(cognitive, "energy", 0.0),
                })
            except Exception as e:
                logger.debug("_phase_speak_and_act 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        # [P561] 行动执行核心消费：ActionPlan → ActionRegistry 安全动作子集
        # 安全原则：只执行 wait/launch 等无坐标无害动作；grasp/tap/swipe 需
        # 坐标源+硬件在位，暂记录执行意图不触发真实硬件操作。
        # [执行-反馈一体（神经末梢）]：执行端产生数据，同一数据即反馈端
        # ——ExecutionResult → 运动反馈（motor_feedback）→ 认知状态（感知数据源，
        # 供本体感编码器 body_self_ref 消费），执行与反馈同源闭环。
        _areg = self._get_system_action_registry()
        if _areg is not None:
            try:
                _fb = None
                if plan.motion and plan.motion.startswith("grasp"):
                    _r = _areg.execute("wait", duration=0.3)  # 抓取意图：安全等待占位
                    _fb = _r
                    plan.corrections.append({"motion": plan.motion, "executed": "safe_wait"})
                elif plan.action and plan.params and plan.params.get("safe_exec", False):
                    act = plan.action if isinstance(plan.action, str) else "wait"
                    if act in ("wait", "launch", "back", "home"):
                        kw = {}
                        if act == "wait":
                            kw["duration"] = float(plan.params.get("duration", 0.5))
                        elif act == "launch":
                            kw["app"] = str(plan.params.get("app", ""))
                        res = _areg.execute(act, **kw)
                        _fb = res
                        plan.corrections.append(
                            {"motion": act, "executed": "action_registry",
                             "ok": bool(getattr(res, "success", True))})
                # 反馈回流：执行结果 → 运动反馈特征（神经末梢反馈端）
                if _fb is not None:
                    _feed = {
                        "source": "motor",
                        "success": bool(getattr(_fb, "success", True)),
                        "message": str(getattr(_fb, "message", ""))[:120],
                        "motion": plan.motion or getattr(plan, "action", ""),
                    }
                    _fb_list = getattr(cognitive, "motor_feedback", None)
                    if _fb_list is None:
                        _fb_list = []
                        try:
                            cognitive.motor_feedback = _fb_list
                        except Exception as e:
                            logger.warning("_phase_speak_and_act 执行失败: %s", e)
                            _fb_list = None
                    if _fb_list is not None:
                        _fb_list.append(_feed)
                        if len(_fb_list) > 32:
                            cognitive.motor_feedback = _fb_list[-32:]
                        # [P561] 本体感数据源接线：motor_feedback → proprioception_vec（池化）
                        # → 系统实例，e2e 桥 body_self_ref_enhance 消费（sem += proj(body_vec)）
                        try:
                            from common.L5_2_services.orchestrators.integration_orchestrator import (
                                IntegrationOrchestrator,
                            )
                            _sys = IntegrationOrchestrator.get_system()
                            if _sys is not None:
                                _recent = _fb_list[-8:]
                                _ok = sum(1 for f in _recent if f.get("success"))
                                import hashlib
                                _h = hashlib.md5(
                                    str(_recent[-1].get("motion", "")).encode()).digest()
                                _vec = [float(_ok) / max(1, len(_recent)),
                                        float(len(_recent)) / 32.0]
                                _vec += [float(b) / 255.0 for b in _h]
                                _vec += [0.0] * max(0, 64 - len(_vec))
                                _sys.proprioception_vec = _vec[:64]
                        except Exception as e:
                            logger.warning("_phase_speak_and_act 执行失败: %s", e)
            except Exception as e:
                logger.debug("_phase_speak_and_act 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        return plan

    # ── Phase 4: Hear ──

    def _phase_hear(self, perception: PerceptionData,
                     action: ActionPlan, **kwargs) -> FeedbackData:
        feedback = FeedbackData()

        mic = self.registry.get("microphone")
        if mic and hasattr(mic, "listen"):
            try:
                audio = mic.listen(0.5)
                # [P558] 听觉编码器消费：麦克风音频经编码器真实前向 → 感知特征
                _aenc = self._get_system_encoder("audio_encoder")
                if _aenc is not None and audio is not None and len(audio) > 0:
                    mel = _aenc._waveform_to_mel(
                        np.asarray(audio, dtype=np.float32))
                    feat = _aenc(mel.unsqueeze(0)[..., :100])
                    _af = feat.detach().cpu().numpy()
                    perception.audio["features"] = _af.tolist()
                    perception.audio["feature_dim"] = int(_af.size)
                feedback.audio_text = ""
            except Exception as e:
                logger.debug("_phase_hear 执行失败: %s", e)
                import traceback
                get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        if action.force_target:
            feedback.tactile_reading = {
                "surface_roughness": 0.3,
                "hardness": 0.4,
                "contact_force": action.force_target * 0.3,
            }

        try:
            if perception.frame_shape[0] > 0:
                new_result = self.yolo.detect_from_camera()
                if new_result.objects:
                    feedback.visual_change = (
                        len(new_result.objects) != len(
                            perception.yolo_detections))
        except Exception as e:
            logger.debug("_phase_hear 执行失败: %s", e)
            import traceback
            get_logger().debug('skip: %s', traceback.format_exc()[-120:])

        return feedback

    # ── 感官向量构建 ──

    def _build_sensory_vector(self,
                               perception: PerceptionData) -> np.ndarray:
        vec = np.zeros(128, dtype=np.float32)
        idx = 0
        for d in perception.yolo_detections[:5]:
            if idx + 4 < 128:
                vec[idx] = d["confidence"]
                vec[idx + 1] = d.get("area_ratio", 0)
                vec[idx + 2] = d.get("center", (0, 0))[0]
                vec[idx + 3] = d.get("center", (0, 0))[1]
                idx += 4

        if perception.tactile:
            pos = perception.tactile.get("position", (0, 0))
            if idx + 2 < 128:
                vec[idx] = pos[0] / 1000 if pos[0] else 0
                vec[idx + 1] = pos[1] / 1000 if pos[1] else 0
                idx += 2

        return vec
