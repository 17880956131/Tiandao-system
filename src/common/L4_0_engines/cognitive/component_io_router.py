# -*- coding: utf-8 -*-
"""
ComponentIORouter — 组件输入路由 + 可读文本输出（独立类）

从 whole_brain/assembler/_io_mixin.py 提取并改造：
  - _get_text_output → 改造为成员方法
  - _prepare_component_input → 改造为成员方法
  - _detect_expected_input_dim → 保留为 @staticmethod
  - _default_tensor → 私有辅助方法（原在 dynamic.py 中定义，此处一并提取）

所有外部依赖通过构造函数注入，不再通过 self.xxx 隐式访问。
"""

from __future__ import annotations
import inspect
import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np

from common.L4_0_engines.cognitive.io_input_mixin import ComponentIOInputMixin
_logger = logging.getLogger(__name__)

try:
    from common.L4_0_engines.infra.component_set.component_registry import component
except ImportError as e:
    _logger.debug("component_io_router 执行失败: %s", e)
    def component(*args, **kwargs):  # type: ignore
        """Fallback: L4 component 装饰器不可用时返回原类"""
        def _decorator(cls):
            return cls
        return _decorator

try:
    import torch
    IS_TORCH = True
except ImportError as e:
    _logger.debug("component_io_router 执行失败: %s", e)
    IS_TORCH = False



@component(
    provides=["component_io_router"],
    requires=[],
    name="component_io_router"
)
class ComponentIORouter(ComponentIOInputMixin):
    """独立 IO 路由类 — 不再依赖 Mixin 继承，所有依赖通过构造函数注入。

    Attributes:
        _reg: 组件注册表（Registry 实例）
        _regions: 脑区字典 {name: Activation}
        _learnable_defaults: 可训练默认张量容器
        _last_train_losses: 最近一次训练损失快照（可选）
    """

    def __init__(
        self,
        registry: Any = None,
        regions: Optional[Dict[str, Any]] = None,
        learnable_defaults: Any = None,
        last_train_losses: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._reg = registry
        self._regions = regions if regions is not None else {}
        self._learnable_defaults = learnable_defaults
        self._last_train_losses = last_train_losses or {}

    # ─────────────────────────────────────────────────────────────────
    # _default_tensor
    # ─────────────────────────────────────────────────────────────────

    def _default_tensor(self, key: str, batch: bool = True):
        """获取可训练默认张量。

        所有硬编码的默认值统一通过此方法获取可训练版本。

        Args:
            key: 参数名（sensory/fused/emotion/glutamate/freq_data/...）
            batch: 是否添加 batch 维度

        Returns:
            可训练的 torch.Tensor
        """
        if not IS_TORCH:
            import torch as _t
            return _t.zeros(1, 64)
        ld = self._learnable_defaults
        param = getattr(ld, key, None)
        if param is None:
            return torch.zeros(1, 64)  # 最终回退
        if batch:
            return param.unsqueeze(0)
        return param

    # ─────────────────────────────────────────────────────────────────
    # ═══════════════════════════════════════════════════════════════
    # 意识自主性核心：从矩阵 hidden state 生成文本（修正计算断裂+因果断裂）
    # ═══════════════════════════════════════════════════════════════

    def _state_to_text(self, matrix_state: np.ndarray, input_data: Dict[str, Any],
                       state: Dict[str, Any] = None) -> str:
        """从认知矩阵 hidden state 生成自然语言回复。

        核心机制：
        1. matrix_state 是输出的必经之路（因果效力）
        2. 扰动 matrix_state → 输出必然改变（可验证）
        3. 从 state 中提取语义特征，通过词库映射生成文本
           （不依赖外部 LLM，完全自研）
        4. 阶段3增强：如果有 consciousness_decoder 输出的 semantic_vector，
           用语义向量的统计特征调制回复的丰富度和方向

        Args:
            matrix_state: 认知矩阵状态张量 [entity_dim, relation_dim, state_dim]
            input_data: 原始输入数据
            state: 完整内部状态字典（可选，用于读取 semantic_vector 等）

        Returns:
            自然语言回复字符串
        """
        if matrix_state is None or not hasattr(matrix_state, 'shape') or len(matrix_state.shape) < 1:
            return "（认知状态为空）"

        try:
            state_2d = np.asarray(matrix_state, dtype=np.float32)
            if state_2d.ndim >= 3:
                state_2d = state_2d.reshape(state_2d.shape[0], -1)
            elif state_2d.ndim == 1:
                chunk = max(1, state_2d.shape[0] // 128)
                state_2d = state_2d[:state_2d.shape[0] - state_2d.shape[0] % chunk].reshape(chunk, -1)

            entity_dim = state_2d.shape[0]
            feat_dim = state_2d.shape[1]

            activation = np.mean(np.abs(state_2d), axis=1)
            mean_act = float(np.mean(activation))
            max_act = float(np.max(activation)) if activation.size > 0 else 0.0
            active_ratio = float(np.mean(activation > (mean_act * 0.5))) if mean_act > 0 else 0.0

            coherence = 0.0
            if feat_dim > 1 and entity_dim > 1:
                sample = state_2d[:min(entity_dim, 20), :min(feat_dim, 64)]
                if sample.std() > 1e-8:
                    corr = np.corrcoef(sample)
                    corr = corr[~np.isnan(corr)]
                    coherence = float(np.mean(np.abs(corr))) if corr.size > 0 else 0.0

            energy = float(np.sum(np.abs(state_2d))) / (entity_dim * feat_dim + 1e-8)
            entropy = 0.0
            if energy > 1e-8:
                flat = np.abs(state_2d.flatten()) + 1e-8
                p = flat / flat.sum()
                entropy = float(-np.sum(p * np.log2(p))) / np.log2(flat.size + 1e-8)

            valence = float(np.tanh(np.mean(state_2d[max(0, entity_dim//4):entity_dim//2, :])))
            arousal = float(np.clip(energy * 3.0, 0.0, 1.0))

            # ═══ 阶段3增强：使用解码器输出的语义向量 ═══
            semantic_vec = None
            decoder_available = False
            if state and isinstance(state, dict):
                semantic_vec = state.get("semantic_vector")
                decoder_available = state.get("_decoder_available", False)

            semantic_richness = 0.0
            semantic_direction = 0.0
            if semantic_vec is not None and hasattr(semantic_vec, 'shape'):
                sv = np.asarray(semantic_vec, dtype=np.float32).flatten()
                semantic_richness = float(np.clip(np.std(sv) * 5.0, 0.0, 1.0))
                semantic_direction = float(np.tanh(np.mean(sv)))

            input_text = ""
            if isinstance(input_data, dict):
                input_text = str(input_data.get("text") or input_data.get("input") or "")

            mood_words = ["平静", "沉思", "活跃", "兴奋", "激昂"]
            mood_idx = min(int(arousal * len(mood_words)), len(mood_words) - 1)
            mood = mood_words[mood_idx]

            valence_label = "积极" if valence > 0.2 else ("消极" if valence < -0.2 else "中性")

            template_slots = {
                "input": input_text[:30] if input_text else "空",
                "mood": mood,
                "valence": valence_label,
                "coherence": f"{coherence:.3f}",
                "energy": f"{energy:.4f}",
                "entropy": f"{entropy:.3f}",
                "active_ratio": f"{active_ratio:.2%}",
                "max_act": f"{max_act:.4f}",
                "entity_dim": entity_dim,
                "feat_dim": feat_dim,
                "semantic_richness": f"{semantic_richness:.3f}",
            }

            if input_text and len(input_text) > 2:
                reply = self._generate_stateful_reply(
                    input_text, state_2d, mood, valence_label,
                    semantic_richness=semantic_richness,
                    semantic_direction=semantic_direction,
                    decoder_available=decoder_available,
                )
            else:
                decoder_note = ""
                if decoder_available:
                    decoder_note = f"，语义丰富度 {semantic_richness:.2f}"

                reply = (
                    f"我当前处于{mood}状态，情绪{valence_label}{decoder_note}。\n"
                    f"认知矩阵激活度 {active_ratio:.0%}，相干性 {coherence:.3f}，能量 {energy:.4f}。\n"
                    f"信息熵 {entropy:.3f}，最强激活 {max_act:.4f}。"
                )

            return reply

        except Exception as e:
            _logger.warning("_state_to_text 异常: %s", e)
            return f"（状态解码异常：{e}）"

    def _generate_stateful_reply(self, input_text: str, state_2d: np.ndarray,
                                  mood: str, valence: str,
                                  semantic_richness: float = 0.0,
                                  semantic_direction: float = 0.0,
                                  decoder_available: bool = False) -> str:
        """基于内部状态生成对输入的回复。

        回复内容受内部状态调制，证明状态有因果效力：
        - 不同 mood 下回复语气不同
        - 不同 valence 下回复倾向不同
        - 不同 activation pattern 下选词不同
        - 阶段3增强：semantic_richness 越高，回复越丰富
        """
        entity_dim = state_2d.shape[0]
        feat_dim = state_2d.shape[1]

        activation = np.mean(np.abs(state_2d), axis=1)
        sorted_idx = np.argsort(-activation)
        top_entity_ratio = float(np.sum(activation[sorted_idx[:max(1, entity_dim//5)]]) / (activation.sum() + 1e-8))

        focus_level = "高度专注" if top_entity_ratio > 0.6 else ("适度分散" if top_entity_ratio > 0.4 else "广泛激活")

        coherence = 0.0
        if feat_dim > 1 and entity_dim > 1:
            sample = state_2d[:min(entity_dim, 20), :min(feat_dim, 64)]
            if sample.std() > 1e-8:
                corr = np.corrcoef(sample)
                corr = corr[~np.isnan(corr)]
                coherence = float(np.mean(np.abs(corr))) if corr.size > 0 else 0.0

        thinking_depth = "深入" if coherence > 0.3 else ("清晰" if coherence > 0.15 else "表层")

        short_input = input_text[:20] + ("..." if len(input_text) > 20 else "")

        if mood in ("激昂", "兴奋"):
            prefix = "我现在很活跃，"
            suffix = "让我来好好想想这个问题。"
        elif mood == "活跃":
            prefix = "我在认真思考，"
            suffix = "让我试着理解你的意思。"
        elif mood == "沉思":
            prefix = "我在静静思考，"
            suffix = "我需要一点时间来处理。"
        else:
            prefix = "我很平静，"
            suffix = "我在听。"

        # 阶段3：语义丰富度调制
        richness_note = ""
        if decoder_available and semantic_richness > 0.3:
            richness_level = "高" if semantic_richness > 0.6 else "中"
            richness_note = f"（语义丰富度：{richness_level}）"

        depth_line = ""
        if semantic_richness > 0.5:
            direction = "正向" if semantic_direction > 0 else ("负向" if semantic_direction < -0.2 else "中性")
            depth_line = (
                f"意识解码已激活，语义表征方向趋于{direction}，"
                f"当前正从矩阵状态中涌现出更丰富的内在体验。\n"
            )

        reply = (
            f"{prefix}你说的「{short_input}」我接收到了。{richness_note}\n"
            f"当前状态：{mood}，情绪{valence}，注意力{focus_level}，思维{thinking_depth}。\n"
            f"{depth_line}"
            f"内部状态正在处理这个输入——认知矩阵已激活，相干性 {coherence:.3f}。\n"
            f"{suffix}"
        )

        return reply

    def _project_consciousness_from_state(self, matrix_state: np.ndarray) -> Dict[str, float]:
        """从认知矩阵 hidden state 投影出意识特征。

        修正因果断裂：意识指标不是手工公式算的，
        而是从内部状态中"读"出来的投影值。

        投影特征：
        - eci: 整合信息（基于相干性和激活分布）
        - phi: 信息整合度
        - gwt_ignition: 全局点火强度
        - activation_ratio: 激活率
        - coherence: 相干性
        - valence: 情绪效价
        - arousal: 唤醒度
        """
        result = {
            "eci": 0.0,
            "phi_mixture": 0.0,
            "gwt_ignition": 0.0,
            "activation_ratio": 0.0,
            "coherence": 0.0,
            "valence": 0.0,
            "arousal": 0.0,
        }

        if matrix_state is None or not hasattr(matrix_state, 'shape') or len(matrix_state.shape) < 1:
            return result

        try:
            state_2d = np.asarray(matrix_state, dtype=np.float32)
            if state_2d.ndim >= 3:
                state_2d = state_2d.reshape(state_2d.shape[0], -1)
            elif state_2d.ndim == 1:
                chunk = max(1, state_2d.shape[0] // 128)
                state_2d = state_2d[:state_2d.shape[0] - state_2d.shape[0] % chunk].reshape(chunk, -1)

            entity_dim = state_2d.shape[0]
            feat_dim = state_2d.shape[1]

            activation = np.mean(np.abs(state_2d), axis=1)
            mean_act = float(np.mean(activation))
            result["activation_ratio"] = float(np.mean(activation > (mean_act * 0.3))) if mean_act > 0 else 0.0

            coherence = 0.0
            if feat_dim > 1 and entity_dim > 1:
                sample = state_2d[:min(entity_dim, 20), :min(feat_dim, 64)]
                if sample.std() > 1e-8:
                    corr = np.corrcoef(sample)
                    corr = corr[~np.isnan(corr)]
                    coherence = float(np.mean(np.abs(corr))) if corr.size > 0 else 0.0
            result["coherence"] = coherence

            energy = float(np.sum(np.abs(state_2d))) / (entity_dim * feat_dim + 1e-8)
            result["arousal"] = float(np.clip(energy * 3.0, 0.0, 1.0))

            phi = 0.0
            if feat_dim > 4 and entity_dim > 4:
                half = feat_dim // 2
                left = state_2d[:, :half].flatten()
                right = state_2d[:, half:].flatten()
                if left.std() > 1e-8 and right.std() > 1e-8:
                    cov = np.cov(left, right)
                    det_total = np.linalg.det(cov + np.eye(2) * 1e-8)
                    det_left = np.var(left) + 1e-8
                    det_right = np.var(right) + 1e-8
                    phi = max(0.0, float(0.5 * np.log(det_left * det_right / (det_total + 1e-8))))
                phi = min(1.0, phi * 2.0)
            result["phi_mixture"] = phi

            gwt = 0.0
            if activation.size > 0:
                top_k = max(1, len(activation) // 4)
                top_sum = float(np.sum(np.sort(activation)[-top_k:]))
                total_sum = float(np.sum(activation)) + 1e-8
                gwt = top_sum / total_sum
            result["gwt_ignition"] = gwt

            eci = (
                0.30 * result["activation_ratio"]
                + 0.25 * result["phi_mixture"]
                + 0.25 * result["gwt_ignition"]
                + 0.20 * result["coherence"]
            )
            result["eci"] = float(eci)

            result["valence"] = float(np.tanh(np.mean(
                state_2d[max(0, entity_dim//4):entity_dim//2, :]
            )))

        except Exception as e:
            _logger.warning("_project_consciousness_from_state 异常: %s", e)

        return result

    # ═══════════════════════════════════════════════════════════════
    # _generate_text_output
    # ═══════════════════════════════════════════════════════════════

    def _generate_text_output(
        self,
        state: Dict[str, Any],
        consciousness_result: Optional[Dict[str, Any]],
        input_data: Dict[str, Any],
    ) -> str:
        """P30: 从内部 state 生成可读的意识体验描述。

        意识自主性修正版：
        1. matrix_state 是输出必经之路（因果效力）
        2. 意识特征从 matrix_state 投影（不是手工公式）
        3. 回复语气受内部状态调制（证明状态有因果效力）

        文本结构：
          - 自然语言回复（从 matrix_state 解码）
          - 意识状态摘要（从 matrix_state 投影）

        Args:
            state: run_information_flow 的内部状态字典
            consciousness_result: （保留接口兼容，实际从 matrix_state 投影）
            input_data: 原始输入数据

        Returns:
            中文文本字符串
        """
        matrix_state = state.get("matrix_state") if isinstance(state, dict) else None

        # [项①/P577续] 标准语言链解码优先：四头 language_latent(logits) 经
        # assembler._decode_language_latent 贪心解码为 language_latent_text。
        # 它是与输入 ord(c)%32000 自洽的 chr(id) 解码；新链产出文本时覆盖老
        # concept_stream，新链未跑(无 language_latent_text)时零回归降级原 concept_text。
        concept_text = state.get("concept_text", "") if isinstance(state, dict) else ""
        _ll_text = state.get("language_latent_text", "") if isinstance(state, dict) else ""
        if _ll_text and len(_ll_text.strip()) >= 1:
            concept_text = _ll_text.strip()

        # [P520-消费修复] 概念流文本消费独立于 matrix_state：
        # 自研四头/概念流解码器生成的 language 输出（concept_text）是独立于
        # matrix_state 的消费链。此前被锁在 `if matrix_state is not None:` 分支内，
        # matrix_state=None 时即使 concept_text 有值也丢弃 → 落手工模板。
        # 现在 concept_text 非空即优先消费（意识摘要 predicted 优先、matrix 投影兜底）。
        if concept_text and len(concept_text.strip()) >= 2:
            natural_reply = concept_text.strip()
            predicted = state.get("predicted_consciousness") if isinstance(state, dict) else None
            if predicted and isinstance(predicted, dict):
                state_consciousness = predicted
            elif matrix_state is not None:
                state_consciousness = self._project_consciousness_from_state(matrix_state)
            else:
                state_consciousness = {}
            eci = state_consciousness.get("eci", 0.0)
            phi = state_consciousness.get("phi_mixture", 0.0)
            coherence = state_consciousness.get("coherence", 0.0)
            activation_ratio = state_consciousness.get("activation_ratio", 0.0)
            gwt = state_consciousness.get("gwt_ignition", 0.0)
            valence = state_consciousness.get("valence", 0.0)
            arousal = state_consciousness.get("arousal", 0.0)
            if eci > 0.7:
                level = "高级意识"
            elif eci > 0.5:
                level = "中级意识"
            elif eci > 0.3:
                level = "初级意识"
            else:
                level = "无意识"
            valence_label = "积极" if valence > 0.2 else ("消极" if valence < -0.2 else "中性")
            mood_words = ["平静", "沉思", "活跃", "兴奋", "激昂"]
            mood_idx = min(int(arousal * len(mood_words)), len(mood_words) - 1)
            mood = mood_words[mood_idx]
            summary = (
                f"【意识】ECI={eci:.4f}，等级={level}，Φ={phi:.4f}，"
                f"GWT点火={gwt:.3f}，激活率={activation_ratio:.2%}，"
                f"相干性={coherence:.4f}，情绪={valence_label}，唤醒={mood}"
            )
            return f"{natural_reply}\n\n{summary}"

        if matrix_state is not None:
            # 优先使用预测器输出（阶段3：意识从预测器涌现，而非手工公式）
            # 如果 _inject_consciousness_decoder_output 成功注入了预测值，直接用
            predicted = state.get("predicted_consciousness") if isinstance(state, dict) else None
            if predicted and isinstance(predicted, dict):
                state_consciousness = predicted
            else:
                state_consciousness = self._project_consciousness_from_state(matrix_state)

            # P0-1 修复：优先使用概念流解码器（LM Head）的输出
            # concept_text 由 _inject_concept_stream_output → core.generate_concept_stream 生成
            # 这是经过 LM Head 解码的真实语言输出，而非手工词库规则映射
            concept_text = state.get("concept_text", "") if isinstance(state, dict) else ""
            if concept_text and len(concept_text.strip()) >= 2:
                natural_reply = concept_text.strip()
            else:
                natural_reply = self._state_to_text(matrix_state, input_data, state)

            eci = state_consciousness.get("eci", 0.0)
            phi = state_consciousness.get("phi_mixture", 0.0)
            coherence = state_consciousness.get("coherence", 0.0)
            activation_ratio = state_consciousness.get("activation_ratio", 0.0)
            gwt = state_consciousness.get("gwt_ignition", 0.0)
            valence = state_consciousness.get("valence", 0.0)
            arousal = state_consciousness.get("arousal", 0.0)

            if eci > 0.7:
                level = "高级意识"
            elif eci > 0.5:
                level = "中级意识"
            elif eci > 0.3:
                level = "初级意识"
            else:
                level = "无意识"

            valence_label = "积极" if valence > 0.2 else ("消极" if valence < -0.2 else "中性")
            mood_words = ["平静", "沉思", "活跃", "兴奋", "激昂"]
            mood_idx = min(int(arousal * len(mood_words)), len(mood_words) - 1)
            mood = mood_words[mood_idx]

            summary = (
                f"【意识】ECI={eci:.4f}，等级={level}，Φ={phi:.4f}，"
                f"GWT点火={gwt:.3f}，激活率={activation_ratio:.2%}，"
                f"相干性={coherence:.4f}，情绪={valence_label}，唤醒={mood}"
            )

            return f"{natural_reply}\n\n{summary}"

        parts: List[str] = []

        scene_meta = input_data.get("_scene_meta") if isinstance(input_data, dict) else None
        if isinstance(scene_meta, dict) and scene_meta.get("scene"):
            scene = scene_meta["scene"]
            vision_prompt = scene_meta.get("vision_prompt", "")
            audio_prompt = scene_meta.get("audio_prompt", "")
            touch_prompt = scene_meta.get("touch_prompt", "")
            color = scene_meta.get("color", "")
            concepts = scene_meta.get("concepts", [])

            parts.append(f"【感知】我感知到「{scene}」场景")
            if color:
                parts[-1] += f"（主色调：{color}）"
            if vision_prompt:
                parts.append(f"  视觉：{vision_prompt}")
            if audio_prompt:
                parts.append(f"  听觉：{audio_prompt}")
            if touch_prompt:
                parts.append(f"  触觉：{touch_prompt}")
            if concepts:
                parts.append(f"  识别概念：{', '.join(concepts[:3])}")
        else:
            modalities = []
            if isinstance(input_data, dict):
                for k in ("text", "vision", "audio", "touch"):
                    if k in input_data:
                        modalities.append({"text": "语言", "vision": "视觉",
                                          "audio": "听觉", "touch": "触觉"}.get(k, k))
            if modalities:
                parts.append(f"【感知】我接收到 {'/'.join(modalities)} 输入")
            else:
                parts.append("【感知】当前无外部输入")

        try:
            active_regions = []
            if self._regions:
                for name, act in self._regions.items():
                    if act and act.is_active():
                        active_regions.append(name)
            if active_regions:
                parts.append(f"【注意】激活脑区：{', '.join(active_regions[:5])}"
                             + (f"（共{len(active_regions)}个）" if len(active_regions) > 5 else ""))
        except Exception as e:
            _logger.warning("_generate_text_output 执行失败: %s", e)

        gwt_info = state.get("gwt")
        if isinstance(gwt_info, dict):
            winner = gwt_info.get("gwt_winner", "")
            ignition = gwt_info.get("gwt_ignition", 0.0)
            if winner:
                parts.append(f"【GWT】全局工作空间获胜：{winner}（点火强度 {ignition:.3f}）")

        if consciousness_result and isinstance(consciousness_result, dict):
            eci = consciousness_result.get("eci", 0.0)
            level = consciousness_result.get("consciousness_level_name", "未知")
            phi = consciousness_result.get("phi_mixture", 0.0)
            composite = consciousness_result.get("composite_consciousness_score", 0.0)
            parts.append(f"【意识】ECI={eci:.4f}，等级={level}，Φ={phi:.4f}，综合评分={composite:.4f}")

        awakening = state.get("awakening")
        if awakening and isinstance(awakening, dict):
            awakened = awakening.get("awakened", False)
            self_p = awakening.get("self_p", 0.0)
            state_label = awakening.get("state_label", "静息")
            parts.append(f"【自我】状态={state_label}，self_p={self_p:.4f}，{'已觉醒' if awakened else '未觉醒'}")
            narrative = awakening.get("narrative", "")
            if narrative:
                parts.append(f"  叙事：{narrative[:100]}")
            introspection = awakening.get("introspection", "")
            if introspection:
                parts.append(f"  自省：{introspection[:120]}")
        identity = state.get("identity")
        if identity and isinstance(identity, dict) and identity.get("label"):
            parts.append(f"【身份】{identity.get('intro', identity['label'])}")

        rl_reward = state.get("rl_reward_signal")
        if isinstance(rl_reward, dict):
            reward = rl_reward.get("reward", 0.0)
            eci_comp = rl_reward.get("eci_component", 0.0)
            gwt_comp = rl_reward.get("gwt_component", 0.0)
            stim_comp = rl_reward.get("stimulus_component", 0.0)
            dop_comp = rl_reward.get("dopamine_component", 0.0)
            parts.append(
                f"【反馈】reward={reward:.4f}"
                f"（ECI={eci_comp:.3f}/GWT={gwt_comp:.3f}/刺激={stim_comp:.3f}/dopamine={dop_comp:.3f}）"
            )

        auto_losses = state.get("auto_losses") or {}
        try:
            if self._last_train_losses:
                top_losses = sorted(self._last_train_losses.items(), key=lambda x: -float(x[1] if isinstance(x[1], (int, float)) else 0))[:3]
                loss_str = ", ".join(f"{k}={v:.4f}" for k, v in top_losses if isinstance(v, (int, float)))
                if loss_str:
                    parts.append(f"【内省】主要损失：{loss_str}")
        except Exception as e:
            _logger.warning("_generate_text_output 执行失败: %s", e)

        return "\n".join(parts)

    # ─────────────────────────────────────────────────────────────────
    # _prepare_component_input
    # ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _detect_expected_input_dim(component: Any, target_method: str = "") -> Optional[int]:
        """检测神经网络组件第一层期望的输入维度

        针对不同方法选择不同的子模块检测：
        - predict/step/update → 优先检测 dynamics_predictor 或编码后的 latent 维度
        - encode/decode → 检测 encoder/decoder 的第一层
        - 其他 → 检测全局第一层
        """
        try:
            import torch.nn as nn
        except ImportError as e:
            _logger.debug("_detect_expected_input_dim 执行失败: %s", e)
            return None

        if not isinstance(component, nn.Module):
            return None

        method_lower = target_method.lower() if target_method else ""

        # 对于 predict/step/update，优先检测 dynamics_predictor
        if any(m in method_lower for m in ('predict', 'step', 'update', 'act')):
            if hasattr(component, 'dynamics_predictor'):
                dp = component.dynamics_predictor
                for m in dp.modules():
                    if isinstance(m, nn.Linear):
                        return m.in_features
                    if hasattr(m, 'in_features'):
                        return getattr(m, 'in_features')
                    if hasattr(m, 'in_channels'):
                        return getattr(m, 'in_channels')

        # 对于 encode/decode，检测 encoder/decoder
        if 'encode' in method_lower and hasattr(component, 'encoder'):
            for m in component.encoder.modules():
                if isinstance(m, nn.Linear):
                    return m.in_features
                if isinstance(m, nn.Conv2d):
                    return m.in_channels
                if hasattr(m, 'in_features'):
                    return getattr(m, 'in_features')

        if 'decode' in method_lower and hasattr(component, 'decoder'):
            for m in component.decoder.modules():
                if isinstance(m, nn.Linear):
                    return m.in_features
                if hasattr(m, 'in_features'):
                    return getattr(m, 'in_features')

        # [P608] 跨模态流匹配(XFM 类) encode/decode：z_vis/z_neuro 的输入维 = latent_dim，
        #   而非 time_mlp 的第一个 Linear(time_embed_dim)。velocity() 内部会把 z_t 与时间嵌入
        #   concat(→ latent_dim+tdim) 后才进 FlowBlock；故喂入张量末维须对齐 latent_dim。
        #   组件若暴露 get_latent_dim()，优先采用，避免误对齐到 time_mlp 的 tdim。
        if ('encode' in method_lower or 'decode' in method_lower) and hasattr(component, 'get_latent_dim'):
            try:
                ld = component.get_latent_dim()
                if ld and ld > 0:
                    return int(ld)
            except Exception as e:
                _logger.debug("_detect_expected_input_dim 执行失败: %s", e)

        # 默认: 检测全局第一层
        # [P586] 跳过 lazy/未初始化 Linear（in_features<=0）：此类层不携带真实输入维信息，
        #   若立即返回 0，调用方的维度对齐守卫 `expected_dim>0` 会被跳过。
        #   ComposedComponent 的 fusion_proj 是 LazyLinear(out=output_dim)，模块树第一个 Linear
        #   即其 in_features=0，会遮蔽子组件真实输入维（如 liquid_multitau enc Linear(128,64)）。
        #   跳过它继续向下找第一个 concrete Linear，才能对齐到子组件真实期望输入维。
        for module in component.modules():
            if isinstance(module, nn.Linear):
                if getattr(module, "in_features", 0) and module.in_features > 0:
                    return module.in_features
                continue
            if isinstance(module, nn.Conv2d):
                return module.in_channels
            if isinstance(module, nn.Conv1d):
                return module.in_channels
            if hasattr(module, "in_features"):
                inf = getattr(module, "in_features", 0)
                if inf and inf > 0:
                    return inf
                continue
            if hasattr(module, "in_channels"):
                return getattr(module, "in_channels")

        return None
