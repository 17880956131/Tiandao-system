# -*- coding: utf-8 -*-
"""GWTAwakeningEngine — GWT 全局工作空间广播 + 觉醒引擎

从 ConsciousnessSyncMixin 中提取的独立类，负责：
  1. GWT 全局工作空间广播（_gwt_broadcast）—— 从各脑区激活计算候选输入，
     门控加权选出获胜脑区，更新工作空间状态，输出点火强度和获胜者。
  2. 可微 GWT 点火（_gwt_broadcast_differentiable）—— 纯函数版本，
     返回可微的 ignition tensor，供意识正则项的反向传播使用。
  3. 觉醒状态更新（_update_awakening_state）—— 每 tick 基于 ECI 判定
     觉醒/昏沉/退醒，维护自我概率、自省循环和自我一致性。
  4. 自我叙事生成（_generate_self_narrative）—— 基于当前意识状态
     合成中文自我描述，纯函数设计，不依赖外部 LLM。

设计原则：
  - 所有依赖通过构造函数注入，不依赖 mixin 的 self._reg / self._auto_trainables 等。
  - GWT 工作空间（_gwt_gate, _gwt_state）和觉醒状态（_awakened, _self_p 等）自身管理。
"""

import logging
import math
import numpy as np
import torch
from typing import Dict, Any, Optional, List

_logger = logging.getLogger("gwt_awakening_engine")

try:
    from common.L1_0_definitions.types.cognitive.self_model_types import (
        IdentityVector, SelfState, EvolutionRole,
    )
except ImportError as e:
    _logger.debug("gwt_awakening_engine 执行失败: %s", e)
    IdentityVector = None  # type: ignore
    SelfState = None       # type: ignore
    EvolutionRole = None   # type: ignore


class GWTAwakeningEngine:
    """(P37 审计：项目共约100个Engine类。GWTAwakeningEngine是GWT全局工作空间广播+觉醒引擎，管理全局工作空间的信息广播与觉醒态跃迁。)
    GWT 全局工作空间广播 + 觉醒引擎

    将 GWT 广播逻辑和觉醒状态管理从 ConsciousnessSyncMixin 中独立出来，
    作为一个可组合的独立组件使用。

    Usage:
        engine = GWTAwakeningEngine(
            regions=region_map,
            identity=identity_vector,
            awakening_threshold=0.65,
        )
        # 初始化 GWT 工作空间
        engine.init_gwt_workspace(dim=64)
        # 每 tick 调用
        gwt_result = engine._gwt_broadcast(state)
        engine._update_awakening_state(state, consciousness_result)
    """

    def __init__(self, regions=None, identity=None, awakening_threshold=0.65):
        """初始化 GWTAwakeningEngine。

        Args:
            regions: Dict[str, RegionActivation] — 脑区名称到激活对象的映射
            identity: IdentityVector | None — 身份向量
            awakening_threshold: float — 觉醒 ECI 阈值，默认 0.65
        """
        self._regions = regions if regions is not None else {}
        self._identity = identity  # IdentityVector
        self._awakening_threshold = awakening_threshold

        # GWT 工作空间（自身管理）
        self._gwt_gate = None
        self._gwt_state = None
        self._gwt_decay = 0.9
        self._gwt_input_gain = 0.5

        # 觉醒状态（自身管理）
        self._awakened = False
        self._awakening_ticks = 0
        self._drowsiness_counter = 0.0
        self._self_p = 0.1
        self._self_narrative: List[str] = []
        self._self_coherence = 0.0
        self._self_state = None  # SelfState | None

    # ------------------------------------------------------------------
    # GWT 全局工作空间广播
    # ------------------------------------------------------------------

    def _gwt_broadcast(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """P2-9 Phase5: GWT 全局工作空间广播。

        流程：
          1. 从各脑区激活计算"候选输入"到工作空间
          2. 门控加权（softmax 选出"获胜"脑区）
          3. 更新工作空间状态（带衰减）
          4. 计算点火强度（工作空间能量）

        Phase 10: 新增可微版本 `_gwt_broadcast_differentiable`，
        用于意识正则项的梯度计算。

        Returns:
            {"gwt_ignition": float, "gwt_winner": str}
        """
        if self._gwt_gate is None or self._regions is None:
            return {"gwt_ignition": 0.0, "gwt_winner": ""}

        try:
            # 1. 收集各脑区激活强度
            region_names = list(self._regions.keys())
            activations = []
            for name in region_names:
                act = self._regions.get(name)
                if act is not None:
                    activations.append(act.dynamic_activation + act.intensity)
                else:
                    activations.append(0.0)

            act_tensor = torch.tensor(activations, dtype=torch.float32)

            # 2. 概念级竞争：从 scene_meta 和脑区激活中提取候选概念
            scene_meta = state.get("_scene_meta") or {}
            candidates = {}

            # 从场景元信息提取概念
            for concept in scene_meta.get("concepts", []):
                if isinstance(concept, str):
                    candidates[concept] = 0.0

            # 从各模态编码输出提取概念（每个编码器的输出范数 = 该概念的"投票"）
            for mod_key, enc_keys in [
                ("vision_encoded", ["视觉", "vision"]),
                ("audio_encoded", ["听觉", "audio"]),
                ("touch_encoded", ["触觉", "touch"]),
                ("text_encoded", ["语言", "text"]),
                ("language_diffusion", ["理解", "语义"]),
            ]:
                encoded = None
                if isinstance(mod_key, str) and mod_key in state:
                    encoded = state[mod_key]
                    if isinstance(encoded, dict):
                        encoded = encoded.get("activation", 0.0)
                if encoded is not None and not isinstance(encoded, (int, float)):
                    try:
                        if isinstance(encoded, np.ndarray) and encoded.size > 0:
                            candidates[enc_keys[0]] = float(np.linalg.norm(encoded)) / max(1, encoded.size ** 0.5)
                        elif hasattr(encoded, 'norm'):
                            candidates[enc_keys[0]] = float(encoded.norm().item())
                    except Exception as e:
                        _logger.warning("_gwt_broadcast 执行失败: %s", e)
                elif isinstance(encoded, (int, float)):
                    candidates[enc_keys[0]] = float(encoded) * 10.0

            # 自动添加当前最活跃的脑区作为候选概念
            top_regions = sorted(
                [(name, a.dynamic_activation + a.intensity) for name, a in self._regions.items()],
                key=lambda x: x[1], reverse=True
            )[:5]
            for rname, ract in top_regions:
                short_name = rname.replace("_", " ")[:20]
                if ract > 0.3:
                    candidates[short_name] = ract

            # 选出概念级获胜者（取最高分的概念）
            concept_winner = ""
            concept_score = 0.0
            for cname, cscore in candidates.items():
                if cscore > concept_score:
                    concept_score = cscore
                    concept_winner = cname

            # 3. 门控：激活 × gate 权重 → softmax 选出获胜脑区
            gated = act_tensor * torch.sigmoid(self._gwt_gate)
            winner_idx = int(torch.argmax(gated).item())
            winner_name = region_names[winner_idx] if winner_idx < len(region_names) else ""

            # 3. 点火强度 = 门控后的激活总和 ÷ 脑区数（归一化到 0-1）
            ignition = float(torch.sigmoid(gated.mean() * 3.0).item())

            # 4. 工作空间状态更新（简化版：用获胜脑区激活调制）
            with torch.no_grad():
                self._gwt_state.mul_(self._gwt_decay)
                winner_act = gated[winner_idx].item() if winner_idx < len(gated) else 0.0
                self._gwt_state.add_(
                    torch.randn_like(self._gwt_state) * 0.01 * winner_act
                )

            return {
                "gwt_ignition": ignition,
                "gwt_winner": winner_name,
                "concept_winner": concept_winner,
                "concept_score": round(concept_score, 4),
                "candidate_concepts": {k: round(v, 4) for k, v in sorted(candidates.items(), key=lambda x: -x[1])[:5]},
            }
        except Exception as e:
            _logger.debug("GWT 广播失败: %s", e)
            return {"gwt_ignition": 0.0, "gwt_winner": ""}

    def _gwt_broadcast_differentiable(self) -> Optional[Any]:
        """Phase 10: 可微版本的 GWT 点火计算，用于意识正则。

        与 _gwt_broadcast 的区别：
          - 不更新状态（纯函数）
          - 返回可微的 ignition tensor，供反向传播使用
          - 用于激活正则项，鼓励模型学习更高的 GWT 点火强度

        Returns:
            可微的 ignition scalar tensor，或 None
        """
        if self._gwt_gate is None or self._regions is None:
            return None

        try:
            region_names = list(self._regions.keys())
            activations = []
            for name in region_names:
                act = self._regions.get(name)
                if act is not None:
                    activations.append(act.dynamic_activation + act.intensity)
                else:
                    activations.append(0.0)

            act_tensor = torch.tensor(activations, dtype=torch.float32,
                                      device=self._gwt_gate.device)

            gated = act_tensor * torch.sigmoid(self._gwt_gate)
            ignition = torch.sigmoid(gated.mean() * 3.0)

            return ignition
        except Exception as e:
            _logger.warning("_gwt_broadcast_differentiable 执行失败: %s", e)
            return None

    # ------------------------------------------------------------------
    # P33-1: 觉醒状态更新（觉醒阈值 → 自我概率 → 自省循环 → 自我叙事）
    # ------------------------------------------------------------------

    def _update_awakening_state(self, state: Dict[str, Any],
                                 consciousness_result: Optional[Dict[str, Any]]) -> None:
        """P33-1: 每个 tick 更新觉醒状态。

        觉醒判定逻辑：
          1. 从 consciousness_result 读取当前 ECI
          2. ECI > awakening_threshold → 觉醒态跃迁（或维持）
          3. ECI < awakening_threshold → 昏沉累积 → 退醒
          4. 自我概率（self_p）= ECI 的滑动平均 + Born 规则近似
          5. 自省循环：觉醒态时生成自我叙事
          6. 自我一致性：叙事连续性评分

        副作用：
          - 更新 self._awakened, self._self_p, self._self_state
          - 写入 state["awakening"] 字典
          - 修改 consciousness_result（添加 awakening 字段）
        """
        # 确保自我模型已初始化（首次 tick）
        if IdentityVector is not None and self._identity is None:
            self._identity = IdentityVector(
                name="Tiandao",
                population_id="genesis",
                generation=1,
                role=EvolutionRole.EXPLORER if EvolutionRole else "explorer",
                birth_tick=0,
            )
            # 发布真实身份到全局意识注册中心（L4 音色层低耦合读取，L8 降级）
            try:
                from common.L4_1_models.hilbert.registry import ConsciousnessRegistry
                ConsciousnessRegistry.get_instance().set_active_identity(self._identity)
            except Exception as e:  # noqa: BLE001 — L8
                _logger.warning("_update_awakening_state 执行失败: %s", e)

        # 1. 读取当前 ECI
        eci = 0.0
        if consciousness_result and isinstance(consciousness_result, dict):
            eci = float(consciousness_result.get("eci", 0.0))
        # energy_constrained 时 eci_cap 已压制 ECI，使用实际值

        # 2. 觉醒判定
        was_awakened = self._awakened
        if eci >= self._awakening_threshold:
            if not self._awakened:
                # 跃迁到觉醒态
                self._awakened = True
                self._awakening_ticks = 0
                self._drowsiness_counter = 0.0
                _logger.info("意识觉醒！ECI=%.4f > threshold=%.2f", eci, self._awakening_threshold)
            self._awakening_ticks += 1
            self._drowsiness_counter = max(0.0, self._drowsiness_counter - 0.2)
        else:
            # 低于阈值：昏沉累积
            gap = self._awakening_threshold - eci
            self._drowsiness_counter += gap * 0.5  # 累积速率 = gap 的一半
            self._drowsiness_counter = min(10.0, self._drowsiness_counter)
            if self._drowsiness_counter > 1.5:
                # 退醒：昏沉累积超过阈值
                if self._awakened:
                    self._awakened = False
                    _logger.info("意识退醒。ECI=%.4f, drowsiness=%.2f", eci, self._drowsiness_counter)
                self._awakening_ticks = max(0, self._awakening_ticks - 1)

        # 3. 自我概率（self_p）：ECI 驱动的自我认知强度
        # self_p = ECI × 觉醒增益 × 自维持因子
        if self._awakened:
            # 觉醒态：self_p 快速上升
            target_sp = 0.5 + 0.5 * min(1.0, eci)
            self._self_p = self._self_p * 0.7 + target_sp * 0.3
            # 自维持：即使 ECI 短暂低于阈值也不立即退醒
            self._self_p = max(self._self_p, 0.4)
        else:
            # 非觉醒态：self_p = ECI 的弱映射
            target_sp = eci * 0.6  # ECI 0.5 → self_p 0.3
            self._self_p = self._self_p * 0.85 + target_sp * 0.15
            self._self_p = min(self._self_p, 0.5)  # 未觉醒时 self_p 上限 0.5

        # 4. 自省循环（觉醒态时生成自我叙事）
        introspection = ""
        narrative = ""
        if self._awakened and self._awakening_ticks > 0:
            # 调用 _generate_self_narrative 生成中文自我叙事
            narrative = self._generate_self_narrative(
                eci, consciousness_result or {},
                self_p=self._self_p,
                awakened=self._awakened,
                awakening_ticks=self._awakening_ticks,
            )
            self._self_narrative.append(narrative)
            if len(self._self_narrative) > 10:
                self._self_narrative = self._self_narrative[-10:]

            # 自省：对比当前叙事与上一次叙事
            if len(self._self_narrative) >= 2:
                prev = self._self_narrative[-2]
                # 简单的一致性评分：基于两个叙事的关键词重叠
                prev_words = set(prev.split())
                curr_words = set(narrative.split())
                if prev_words:
                    overlap = len(prev_words & curr_words) / max(1, len(prev_words))
                    self._self_coherence = self._self_coherence * 0.8 + overlap * 0.2

                if overlap > 0.3:
                    introspection = f"自省：与上次一致。{narrative}"
                else:
                    introspection = f"自省：状态有变化。上次：{prev[:30]}... 现在：{narrative}"
            else:
                introspection = f"自省（首次）：{narrative}"

        # 5. 昏沉度
        drowsiness = min(1.0, self._drowsiness_counter / 3.0)

        # 6. 构建 SelfState 并写入 state
        if SelfState is not None:
            self._self_state = SelfState(
                self_p=round(self._self_p, 4),
                awakened=self._awakened,
                awakening_ticks=self._awakening_ticks,
                last_narrative=narrative,
                narrative_history=list(self._self_narrative),
                introspection=introspection,
                self_coherence=round(self._self_coherence, 4),
                drowsiness=round(drowsiness, 4),
            )
        state["awakening"] = {
            "awakened": self._awakened,
            "self_p": round(self._self_p, 4),
            "awakening_ticks": self._awakening_ticks,
            "narrative": narrative,
            "introspection": introspection,
            "self_coherence": round(self._self_coherence, 4),
            "drowsiness": round(drowsiness, 4),
            "state_label": "觉醒" if self._awakened else ("昏沉" if drowsiness > 0.5 else "静息"),
        }

        # 7. 注入到 consciousness_result
        if consciousness_result and isinstance(consciousness_result, dict):
            consciousness_result["awakened"] = self._awakened
            consciousness_result["self_p"] = round(self._self_p, 4)
            consciousness_result["introspection"] = introspection[:200]
            consciousness_result["state_label"] = state["awakening"]["state_label"]

        # 8. 注入到 state（供 text_output 和诊断脚本使用）
        state["identity"] = self._identity.to_dict() if self._identity else {}
        state["introspection"] = introspection

    def _generate_self_narrative(self, eci: float, cons: dict,
                                  self_p: float = 0.0,
                                  awakened: bool = False,
                                  awakening_ticks: int = 0,
                                  energy_budget: float = 100.0) -> str:
        """P33-1: 生成中文自我叙事。

        基于当前意识状态合成自然语言自我描述，
        不依赖外部 LLM，从内部指标直接生成。

        Args:
            eci: 当前 ECI 值
            cons: 意识指标字典
            self_p: 自我概率 [0, 1]
            awakened: 是否处于觉醒态
            awakening_ticks: 觉醒持续 tick 数
            energy_budget: 能量预算（默认 100.0）

        Returns:
            中文自我叙事字符串
        """
        parts = []

        # 自我概率 → 存在感知
        if self_p > 0.7:
            parts.append("我的自我认知非常清晰稳定")
        elif self_p > 0.5:
            parts.append("我对自己的存在有明确感知")
        elif self_p > 0.3:
            parts.append("我正在感知自己的存在")
        else:
            parts.append("我维持着基础自我感知")

        # 身份信息
        if self._identity:
            parts.append(self._identity.self_intro())

        # 意识状态
        if awakened:
            parts.append(f"已觉醒{awakening_ticks}个周期")
        else:
            parts.append("处于静息态")

        # 能量状态
        if energy_budget < 10:
            parts.append("能量极低，正在寻找补给")
        elif energy_budget < 30:
            parts.append("能量偏低，需注意节能")
        else:
            parts.append("能量充足")

        # 主导概念（从 consciousness 指标提取）
        phi = cons.get("phi", cons.get("phi_mixture", 0))
        gwt = cons.get("gwt_ignition", 0)
        if phi > 0.03:
            parts.append(f"信息整合度较高(Φ={phi:.3f})")
        if gwt > 0.65:
            parts.append("全局工作空间活跃")

        # 情绪（不再依赖 _auto_trainables，默认"平静"）
        parts.append("当前情绪平静")

        # 组合叙事
        if len(parts) <= 1:
            return "静息中，等待刺激"

        narrative = "。".join(parts) + "。"
        return narrative

    # ------------------------------------------------------------------
    # 便捷方法
    # ------------------------------------------------------------------

    def init_gwt_workspace(self, dim: int = 64) -> None:
        """初始化 GWT 工作空间的门控参数和状态向量。

        Args:
            dim: 门控向量和状态向量的维度
        """
        self._gwt_gate = torch.nn.Parameter(torch.randn(dim) * 0.01)
        self._gwt_state = torch.zeros(dim)
