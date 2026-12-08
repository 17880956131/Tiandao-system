# -*- coding: utf-8 -*-
"""assembler 阶段处理器 — 从 dynamic.py 提取 (P37)"""
from __future__ import annotations

import logging
import numpy as np
from typing import Dict, Any

from common.L2_0_tools.connectors import (
    encode_instances,
    fuse_mean,
    invoke_component,
)
from ._data_models import register_stage_handler

_logger = logging.getLogger("stage_handlers")


class StageHandlerMixin:
    """阶段处理器 Mixin — 提供 11 个阶段 handler 方法"""

    @register_stage_handler("sensory_input")
    def _run_sensory_input_stage(self, instances, state):
        """感觉输入阶段 — 配置驱动（多模态并行采集，yaml invoke 契约驱动）

        关键：如果state中缺少vision/audio原始数据，自动从真实硬件采集
        （摄像头cv2.VideoCapture + 麦克风sounddevice后台流）。
        外部调用者已传入数据时不覆盖（保持API调用/文本聊天场景的输入不变）。
        """
        # ── 自动填充真实硬件数据（如果未由外部传入）──
        sensory_status = {"vision": "missing", "audio": "missing"}
        try:
            from whole_brain.sensory_bridge import auto_fill_sensory_gaps
            sensory_status = auto_fill_sensory_gaps(state, modalities=("vision", "audio"))
        except Exception as e:
            _logger.debug("真实传感器自动采集跳过: %s", e)

        out = self._run_configured_invokes("sensory_input", instances, state)
        # 在out中记录传感器状态（便于调试）
        out["sensory_sources"] = sensory_status
        # 胼胝体传递：感知半球 → 认知半球
        if hasattr(self, '_transmit_inter_region'):
            self._transmit_inter_region(state)
        # 下纵束传递：同侧枕颞直达（视觉 → 记忆/语义），不跨左右半球
        if hasattr(self, '_transmit_inferior_longitudinal'):
            self._transmit_inferior_longitudinal(state)
        # 视觉记忆回看：下纵束产出 → HybridRetriever 真实余弦召回（看到↔想起闭环）
        if hasattr(self, '_retrieve_visual_memory'):
            self._retrieve_visual_memory(state)
        # 视觉语义→认知：下纵束产出 visual_semantic_vector(512) → SemanticBridge 认知矩阵更新
        # P115 方向③：打通"看到 ↔ 认知"链路（L8 优雅降级，disabled 时跳过）
        if hasattr(self, '_update_visual_semantic_cognition'):
            self._update_visual_semantic_cognition(state)
        # 视觉记忆→系统级结构化记忆：下纵束产出 visual_memory_trace → ReflectionLoop 回填
        # P115 方向②：把视觉记忆检索码回填到结构化记忆(goal/action)，上卷"看到↔想起"闭环
        # 到系统级记忆（MemoryRecall 从中读取召回）（L8 优雅降级，disabled 时跳过）
        if hasattr(self, '_writeback_visual_memory'):
            self._writeback_visual_memory(state)
        return out if out else {"note": "感觉输入：多模态并行采集（无 invoke 契约则跳过）"}

    @register_stage_handler("encoding")
    def _run_encoding_stage(self, instances, state):
        """编码阶段：先执行通用encode_instances，再追加YAML invoke契约（如SAM）"""
        result = encode_instances(
            instances=instances,
            state=state,
            dim=64,
            fallback_noise=0.01,
            name_key="_encoder",
        )
        state["encoded"] = result["encoded"]
        out = {"encoded_count": result["encoded_count"]}
        # 追加：执行YAML invoke契约（self_assembling_model等配置了stage=encoding的组件）
        invoke_out = self._run_configured_invokes("encoding", instances, state)
        if invoke_out:
            out.update(invoke_out)
        return out

    def _get_fusion_dim(self) -> int:
        """[P592] 融合全局维（fused 向量维度），原硬编码 64 → 配置化（P363）。

        读 brain_assembler.fusion.dim，缺省 64。液态链 multitau(input_dim=128)
        由路由层 _align_to_component_input_dim 自动 pad 补零对齐，不改此全局约定
        （P586 §3.5：改全局维会波及其它 64 维消费方，最小爆炸半径）。
        """
        try:
            dim = int((self._config.get("brain_assembler", {}) or {})
                      .get("fusion", {}).get("dim", 64))
            return dim if dim > 0 else 64
        except Exception:
            return 64

    @register_stage_handler("fusion")
    def _run_fusion_stage(self, instances, state):
        """融合阶段：先执行通用fuse_mean，再追加YAML invoke契约（如UnifiedNeuralNetwork）"""
        encoded = state.get("encoded", {})
        result = fuse_mean(
            vectors=list(encoded.values()),
            dim=self._get_fusion_dim(),
            fallback_noise=0.01,
        )
        state["fused"] = result["fused"]
        out = {"fused_dim": result["fused_dim"]}
        # 追加：执行YAML invoke契约（unified_neural_network等配置了stage=fusion的组件）
        invoke_out = self._run_configured_invokes("fusion", instances, state)
        if invoke_out:
            out.update(invoke_out)
        return out

    @register_stage_handler("matrix_core")
    def _run_matrix_core_stage(self, instances, state):
        fused_vec = state.get("fused")
        if fused_vec is None:
            # P34-6: 使用可训练默认值替代 np.random.randn
            fused_vec = self._learnable_defaults.fused.detach().cpu().numpy().astype(np.float32)

        core = instances.get("cognitive_matrix_core") or self.get_core()
        if core is None:
            for name, inst in instances.items():
                if hasattr(inst, "update") and hasattr(inst, "get_current_state"):
                    core = inst
                    break

        if core is not None:
            try:
                # 确保 fused_vec 是正确格式
                if not isinstance(fused_vec, np.ndarray):
                    fused_vec = np.asarray(fused_vec, dtype=np.float32)
                feat = fused_vec[:min(self._get_fusion_dim(), len(fused_vec))]

                # ═══ 自指回路注入：把自我模型编码为向量叠加到输入 ═══
                # 让矩阵在处理外部输入的同时"看到"自己上一步的状态
                # 形成 Strange Loop：系统建模自己建模自己
                self_model = state.get("_self_model")
                if self_model is not None and isinstance(self_model, dict):
                    self_vec = self._encode_self_model(self_model, len(feat))
                    # 叠加：外部输入 + 0.3 * 自我表征（自指强度 30%）
                    feat = feat + 0.3 * self_vec.astype(np.float32)

                # ═══ [P575] 液态动态注入：把声明变成消费 ═══
                # cognitive_matrix.yaml input_sources 声明 liquid_output 为输入源，
                # 此处真正接入：液态时序输出作为矩阵输入的一部分（权重 0.3，同自指强度）
                liquid_dyn = state.get("liquid_output")
                if liquid_dyn is not None:
                    try:
                        if hasattr(liquid_dyn, "detach"):
                            ld = liquid_dyn.detach().cpu().numpy()
                        elif isinstance(liquid_dyn, (list, tuple)):
                            ld = np.asarray(liquid_dyn)
                        else:
                            ld = liquid_dyn
                        ld = np.asarray(ld, dtype=np.float32).reshape(-1)
                        if ld.size > 0:
                            feat = feat + 0.3 * ld[:len(feat)]
                    except Exception as e:
                        _logger.debug("_run_matrix_core_stage 操作失败: %s", e)

                core.update(
                    visual_feat=feat,
                    text_feat=feat,
                )
                if hasattr(core, "propagate_wave"):
                    core.propagate_wave(steps=1)
                mat_state = core.get_current_state()
                mat_arr = np.asarray(mat_state, dtype=np.float32)
                coherence = float(np.mean(np.abs(mat_arr)))
                state["matrix_state"] = mat_arr
                state["matrix_coherence"] = coherence
                # 记录自指回路是否生效
                state["self_model_injected"] = self_model is not None
            except Exception as e:
                _logger = logging.getLogger("matrix_core_stage")
                _logger.debug("matrix_core执行异常: %s", e)
                state["matrix_state"] = np.asarray(fused_vec, dtype=np.float32)
                state["matrix_coherence"] = 0.0
                state["self_model_injected"] = False

            # ── 在matrix_state生成后立即调用意识解码器和概念流解码器 ──
            # 放在独立try块中，避免解码器失败影响matrix_state
            # 这样output阶段就能使用concept_text作为语言输出
            try:
                if hasattr(self, '_inject_consciousness_decoder_output'):
                    self._inject_consciousness_decoder_output(state)
                if hasattr(self, '_inject_concept_stream_output'):
                    self._inject_concept_stream_output(state)
            except Exception as e:
                _logger.debug("意识/概念流解码器调用失败: %s", e)
        else:
            state["matrix_state"] = fused_vec
            state["matrix_coherence"] = 0.0
            state["self_model_injected"] = False

        out = {"coherence": state.get("matrix_coherence", 0.0),
                "has_core": core is not None,
                "self_model_injected": state.get("self_model_injected", False)}
        # 追加：执行YAML invoke契约（配置了stage=matrix_core的组件）
        invoke_out = self._run_configured_invokes("matrix_core", instances, state)
        if invoke_out:
            out.update(invoke_out)
        return out

    @register_stage_handler("association")
    def _run_association_stage(self, instances, state):
        """关联阶段 — 完全配置驱动（知识检索/世界模型/内省 invoke 契约来自 yaml）

        已下沉至 fallback 循环；保留此方法仅为向后兼容外部直接调用。
        """
        out = self._run_configured_invokes("association", instances, state)
        # [P750 B1] 空间梯度注意力输出 → 认知矩阵融合：association invoke 已把
        # SpatialGradientAttention.forward 的 dict 写入 state['spatial_grad_attn_out']，
        # 此处接通其设计消费方 CognitiveMatrixCore.fuse_spatial_attention（L8 降级）。
        if hasattr(self, "_inject_spatial_attention_to_core"):
            self._inject_spatial_attention_to_core(state)
        return out if out else {"note": "知识检索/world_model/元认知（并行关联，无 invoke 契约则跳过）"}

    @register_stage_handler("decision")
    def _run_decision_stage(self, instances, state):
        """决策阶段 — 完全配置驱动（保留向后兼容）"""
        out = self._run_configured_invokes("decision", instances, state)
        return out if out else {"note": "决策：价值评估 + 策略选择（无 invoke 契约则跳过）"}

    @register_stage_handler("output")
    def _run_output_stage(self, instances, state):
        """输出阶段 — 先执行invoke契约（KG语言生成器等），再优先用概念流输出覆盖"""
        out = self._run_configured_invokes("output", instances, state)
        # [项①/P577续] 语言链闭环：把四头 forward 产出的 language_latent(logits)
        # 贪心解码为文本，写入 state['language_latent_text']，供 _generate_text_output 消费。
        self._decode_language_latent(state)
        # 如果概念流解码器已生成 concept_text，优先用它作为 language_output
        # 而非 KG 查询的"我没有找到相关信息"
        concept_text = state.get("concept_text", "")
        if concept_text and len(concept_text.strip()) >= 2:
            state["language_output"] = concept_text.strip()
            out["language_output_source"] = "concept_stream"
        else:
            out["language_output_source"] = "kg_generator"
        return out if out else {"note": "无输出组件在活跃脑区中（yaml 未声明 invoke.stage=output）"}

    def _decode_language_latent(self, state: Dict[str, Any]) -> None:
        """[项①/P577续] 语言链 latent→文本 闭环解码。

        四头 Transformer(common_L4_0_engines_language_four_head_transformer) 的
        forward(input_ids) 在 output 阶段经 invoke 契约把 logits(1,T,V) 写入
        state['language_latent']（实际为 (logits,loss,meta) 三元组）。本方法把它
        贪心解码为可读文本：

          - 与 io_input_mixin 输入编码 `ord(c)%32000` 自洽：生成空间掩码到 [0,32000)，
            再 chr(id) 还原字符。掩码避免未训练 lm_head 落到稀有扩展平面/私用区。
          - 权重未训时输出为随机可打印字符（长度=输入字符数），长训后逐字收敛；
            机制通≠文本好，文本质量唯一出路是长训（P577 §五）。

        L8 降级：language_latent 缺失/非张量/异常 → 静默跳过，不影响主链路。
        """
        latent = state.get("language_latent")
        if latent is None:
            return
        try:
            import torch
            # tuple (logits, loss, meta) → 取出 3D logits
            logits = None
            if isinstance(latent, (tuple, list)):
                for part in latent:
                    if hasattr(part, "dim") and part.dim() == 3:
                        logits = part
                        break
            elif hasattr(latent, "dim") and getattr(latent, "dim", lambda: 0)() == 3:
                logits = latent
            if logits is None:
                return
            V = logits.shape[-1]
            active = min(32000, int(V))  # 与 ord(c)%32000 输入编码区对齐
            masked = logits
            if active < V:
                masked = logits.clone()
                masked[..., active:] = float("-inf")
            ids = masked.argmax(dim=-1)[0].tolist()  # (T,)
            chars = []
            for tid in ids:
                if not isinstance(tid, int):
                    continue
                if tid < 0 or tid >= active:
                    continue
                if tid < 0x20 and tid not in (0x09, 0x0A, 0x0D):
                    continue
                try:
                    chars.append(chr(tid))
                except ValueError:
                    continue
            text = "".join(chars).strip()
            if text:
                state["language_latent_text"] = text
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("language_latent 解码降级: %s", e)

    @register_stage_handler("feedback")
    def _run_feedback_stage(self, instances, state):
        """反馈阶段 — 完全配置驱动（保留向后兼容）"""
        out = self._run_configured_invokes("feedback", instances, state)
        return out if out else {"note": "无反馈组件在活跃脑区中（yaml 未声明 invoke.stage=feedback）"}

    @register_stage_handler("amygdala")
    def _run_amygdala_stage(self, instances, state):
        """杏仁核阶段：调用通用 invoke_component 算子"""
        sensory_vec = state.get("fused")
        if sensory_vec is None:
            # P34-6: 使用可训练默认值替代 np.random.randn
            sensory_vec = self._learnable_defaults.fused.detach().cpu().numpy().astype(np.float32)

        # evaluate
        ret_eval = invoke_component(
            instances, "amygdala_emotion_module", "evaluate",
            args=[sensory_vec],
        )
        if not ret_eval["ok"]:
            return {"note": "杏仁核未注入或评估失败"}

        emotion = ret_eval["result"]

        # modulate
        ret_mod = invoke_component(
            instances, "amygdala_emotion_module", "modulate",
        )
        mod = ret_mod["result"] if ret_mod["ok"] else {}

        state["emotion"] = {
            "valence": getattr(emotion, "valence", 0.0),
            "arousal": getattr(emotion, "arousal", 0.0),
            "dominance": getattr(emotion, "dominance", 0.0),
            "label": getattr(emotion, "label", "neutral"),
        }
        state["emotion_modulation"] = mod

        # [Phase 6.5 P1-1] 杏仁核威胁→注意力偏置联动（闭合应激反应）
        # 威胁类情绪（threat/fear/panic/anxiety）提升视觉源权重（威胁优先注意）
        # arousal 越高，偏置越强；valence 越负，偏置越强
        emotion_label = str(getattr(emotion, "label", "neutral")).lower()
        threat_labels = {"threat", "fear", "panic", "anxiety", "anger", "despair"}
        is_threat = emotion_label in threat_labels
        arousal_val = float(getattr(emotion, "arousal", 0.0))
        valence_val = float(getattr(emotion, "valence", 0.0))
        if is_threat:
            # 威胁偏置：基础 0.5 + arousal*0.3 + |valence|*0.2，范围 [0.5, 1.5]
            threat_boost = 0.5 + abs(arousal_val) * 0.3 + abs(valence_val) * 0.2
            threat_boost = min(1.5, max(0.5, threat_boost))
        else:
            # 非威胁时轻微抑制视觉源（让注意力转向内部）
            threat_boost = 1.0 - abs(arousal_val) * 0.1
            threat_boost = max(0.8, min(1.0, threat_boost))
        state["attention_threat_boost"] = float(threat_boost)
        state["is_threat"] = bool(is_threat)

        return {
            "valence": round(getattr(emotion, "valence", 0.0), 3),
            "arousal": round(getattr(emotion, "arousal", 0.0), 3),
            "label": getattr(emotion, "label", "neutral"),
            "plasticity_boost": round(mod.get("plasticity_boost", 0.0), 3) if isinstance(mod, dict) else 0.0,
            "attention_threat_boost": round(threat_boost, 3),
            "is_threat": is_threat,
        }

    @register_stage_handler("cerebellum")
    def _run_cerebellum_stage(self, instances, state):
        """小脑阶段：调用通用 invoke_component 算子"""
        decision_vec = state.get("decision_output", state.get("fused"))
        if decision_vec is None:
            # P34-6: 使用可训练默认值替代 np.random.randn
            decision_vec = self._learnable_defaults.fused.detach().cpu().numpy().astype(np.float32)

        # forward
        ret_fwd = invoke_component(
            instances, "cerebellum_cmac_controller", "forward",
            args=[decision_vec[:64]],
        )
        if not ret_fwd["ok"]:
            return {"note": "小脑未注入或修正失败"}

        pred = ret_fwd["result"]
        predicted_vec = getattr(pred, "predicted", None)
        if predicted_vec is None:
            predicted_vec = pred

        # [P1-B10 联动断点修复] learn 目标=当前实际状态（decision_vec 决策态），
        # 误差=预测 vs 实际（预测器自监督重建）。此前为 decision_vec+噪声拟合
        # （P34-6 可训练默认值 hack）——对决策向量加噪声无信息量，误差修正失真。
        # 如实：单步内无"下一时刻真实"，以当前决策态为监督目标；
        # 真实时序偏差学习（预测 vs 下一时刻）需多步时序，属预引。
        target_vec = decision_vec[:64]

        # correct
        ret_corr = invoke_component(
            instances, "cerebellum_cmac_controller", "correct",
            args=[target_vec],
        )
        corr = ret_corr["result"] if ret_corr["ok"] else None

        # learn
        invoke_component(
            instances, "cerebellum_cmac_controller", "learn",
            args=[decision_vec[:64], target_vec],
        )

        if corr is not None:
            corrected = getattr(corr, "corrected", None)
            if corrected is None:
                corrected = predicted_vec
            error = getattr(corr, "error", 0.0)
            state["cerebellum_corrected"] = corrected
            state["cerebellum_error"] = error
            return {
                "error": round(error, 4),
                "corrected_norm": round(float(np.linalg.norm(corrected)), 2),
            }
        return {"note": "小脑修正完成（无误差信息）"}

    @register_stage_handler("sleep")
    def _run_sleep_stage(self, instances, state):
        """睡眠阶段：调用通用 invoke_component 算子"""

        # store_experience（条件性，失败静默）
        core = self.get_core()
        if core is not None:
            ret_state = invoke_component(
                {"core": core}, "core", "get_current_state",
            )
            mat_state = ret_state["result"] if ret_state["ok"] else None
            if mat_state is not None:
                invoke_component(
                    instances, "sleep_consolidation_system", "store_experience",
                    args=[mat_state[:64], mat_state[:64]],
                )

        # tick
        ret_tick = invoke_component(
            instances, "sleep_consolidation_system", "tick",
        )
        phase = ret_tick["result"] if ret_tick["ok"] else "unknown"

        # get_state_snapshot
        ret_snap = invoke_component(
            instances, "sleep_consolidation_system", "get_state_snapshot",
        )
        snap = ret_snap["result"] if ret_snap["ok"] else {}
        if not isinstance(snap, dict):
            snap = {}

        return {
            "phase": phase,
            "cycle": snap.get("cycle", 0),
            "protected": snap.get("total_replays", 0),
        }
        # 缓存睡眠状态供自主模式切换使用
        self._cached_sleep_state = {
            "phase": phase,
            "cycle": snap.get("cycle", 0),
            "is_sleeping": snap.get("is_sleeping", False),
        }

    def _encode_self_model(self, self_model: Dict[str, Any], dim: int) -> np.ndarray:
        """把自我模型字典编码为固定维度的向量，用于注入矩阵更新。

        这是自指回路的关键：将上一步的自我表征（意识状态、情绪、输出）
        编码为向量，叠加到当前输入，让系统"看到"自己。

        阶段6增强：元意识特征（二阶自指）
        编码特征（11个标量 → 展开为 dim 维）：
        - self_awareness: 自我意识水平 [0, 1]
        - meta_awareness: 元意识水平 [0, 1]
        - meta_meta_awareness: 二阶元意识 [0, 1]
        - awareness_depth: 意识递归深度 [0, 1]
        - eci_delta: 状态变化量 [-1, 1]
        - eci_trend: 趋势 [-1, 1]
        - has_output: 是否有上一步输出 {0, 1}
        - has_consciousness: 是否有意识记录 {0, 1}
        - has_emotion: 是否有情绪记录 {0, 1}
        - history_len: 历史长度归一化 [0, 1]
        - recursion_marker: 递归标志 = meta_awareness * self_awareness
        """
        vec = np.zeros(dim, dtype=np.float32)

        self_awareness = float(self_model.get('self_awareness', 0.0))
        meta_awareness = float(self_model.get('meta_awareness', 0.0))
        meta_meta_awareness = float(self_model.get('meta_meta_awareness', 0.0))
        awareness_depth = float(self_model.get('awareness_depth', 0)) / 3.0
        state_delta = self_model.get('state_delta') or {}
        eci_delta = float(state_delta.get('eci_delta', 0.0))
        eci_trend = float(state_delta.get('eci_trend', 0.0))
        has_output = 1.0 if self_model.get('last_output') else 0.0
        has_consciousness = 1.0 if self_model.get('last_consciousness') else 0.0
        has_emotion = 1.0 if self_model.get('last_emotion') else 0.0
        history_len = min(1.0, len(self_model.get('state_history', [])) / 10.0)
        recursion_marker = meta_awareness * self_awareness

        features = np.array([
            self_awareness,
            meta_awareness,
            meta_meta_awareness,
            awareness_depth,
            np.clip(eci_delta, -1.0, 1.0),
            np.clip(eci_trend, -1.0, 1.0),
            has_output,
            has_consciousness,
            has_emotion,
            history_len,
            recursion_marker,
        ], dtype=np.float32)

        repeat = max(1, dim // len(features))
        for i in range(dim):
            vec[i] = features[min(i // repeat, len(features) - 1)]

        return vec
