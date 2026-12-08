# -*- coding: utf-8 -*-
"""
多模态-语言联动桥接器

实现感知引擎与语言区域的双向信息流：
  感知特征 → 语言区域（多模态上下文）
  语言输出 → TTS播放 + 感知反馈

遵循P145规则：通过核心扩展点接入，不创建独立模块。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import (
    TrainableComponent,
    TrainStepResult,
    ComponentTrainConfig,
)

_logger = logging.getLogger("MultimodalLanguageBridge")


class MultimodalLanguageBridge(nn.Module):
    """多模态-语言联动桥接器

    功能：
    1. 感知特征投影到语言模型的嵌入空间
    2. 语言输出的意图提取与感知反馈
    3. 端到端多模态-语言联动推理
    4. 多模态对齐损失（感知特征 ↔ 语言语义）

    架构：
      感知特征(256) → 投影层 → 语言前缀向量 → 语言模型
      语言输出 → I头意图 → 感知反馈 → 感知引擎
    """

    def __init__(self, perception_dim: int = 256, language_dim: int = 896,
                 intent_dim: int = 256, prefix_len: int = 4):
        super().__init__()
        self.perception_dim = perception_dim
        self.language_dim = language_dim
        self.intent_dim = intent_dim
        self.prefix_len = prefix_len

        # 感知特征 → 语言前缀向量（多模态上下文注入）
        self.perception_to_prefix = nn.Sequential(
            nn.Linear(perception_dim, language_dim // 2),
            nn.GELU(),
            nn.Linear(language_dim // 2, language_dim * prefix_len),
        )

        # 门控前缀注入：控制前缀的影响程度
        # 初始值很小(-4.0 → sigmoid≈0.018)，避免训练初期干扰生成
        # 随着训练进行，门控值逐渐增大，前缀影响增强
        self.prefix_gate = nn.Parameter(torch.tensor(-4.0))

        # 语言意图 → 感知反馈（语言指导感知）
        self.intent_to_perception = nn.Sequential(
            nn.Linear(intent_dim, perception_dim),
            nn.Tanh(),
        )

        # 多模态对齐投影（用于对齐损失）
        # 注意：对齐原理与MultimodalConceptAligner的对比学习一致，
        # 但保留可微分实现用于梯度回传（ConceptAligner.train_step是numpy实现）
        self.perception_align = nn.Linear(perception_dim, 256)
        self.language_align = nn.Linear(language_dim, 256)

        # 懒加载MultimodalConceptAligner（P146：复用已有实现，不重复）
        self._concept_aligner = None

        # 训练配置
        self._train_config = ComponentTrainConfig(
            name="multimodal_language_bridge",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=0.3,
        )

    def _get_concept_aligner(self):
        """获取MultimodalConceptAligner单例（复用已有实现）"""
        if self._concept_aligner is None:
            try:
                from common.L4_1_models.integrations.multimodal_concept_aligner import MultimodalConceptAligner
                self._concept_aligner = MultimodalConceptAligner.get_instance(
                    embedding_dim=self.perception_dim
                )
            except Exception as e:
                _logger.debug("MultimodalConceptAligner加载失败: %s", e)
        return self._concept_aligner

    def bind_to_concept(self, concept_name: str, perception_feature: torch.Tensor,
                        language_hidden: torch.Tensor) -> Dict[str, Any]:
        """将感知特征和语言特征绑定到同一个多模态概念

        复用MultimodalConceptAligner进行概念绑定（P146：不重复实现）。
        注意：感知特征和语言特征已经是编码后的向量，使用自定义模态名
        （"perception"/"language"）避免ConceptAligner重复编码。

        Args:
            concept_name: 概念名（如"场景_001"、"你好"）
            perception_feature: (batch, perception_dim) 感知特征
            language_hidden: (batch, language_dim) 语言隐藏状态

        Returns:
            绑定结果字典
        """
        aligner = self._get_concept_aligner()
        if aligner is None:
            return {"status": "concept_aligner_unavailable"}

        # 转换为numpy（ConceptAligner使用numpy）
        p_feat = perception_feature.detach().cpu().numpy().flatten()
        l_feat = language_hidden.detach().cpu().numpy().flatten()

        # 使用自定义模态名，避免ConceptAligner尝试用视觉/音频编码器重复编码
        # 这些特征已经是编码后的向量，直接存储即可
        aligner.align(concept_name, "perception", p_feat)
        aligner.align(concept_name, "language", l_feat)

        return {
            "status": "bound",
            "concept": concept_name,
            "modalities": ["perception", "language"],
        }

    def retrieve_concepts(self, perception_feature: torch.Tensor,
                          top_k: int = 5) -> List[Tuple[str, float]]:
        """根据感知特征检索最相关的多模态概念

        复用MultimodalConceptAligner进行跨模态检索（P146：不重复实现）。

        Args:
            perception_feature: (batch, perception_dim) 感知特征
            top_k: 返回前K个概念

        Returns:
            [(concept_name, similarity), ...] 按相似度降序
        """
        aligner = self._get_concept_aligner()
        if aligner is None:
            return []

        p_feat = perception_feature.detach().cpu().numpy().flatten()
        return aligner.retrieve_by_embedding(p_feat, top_k=top_k)

    def get_prefix_gate_value(self) -> float:
        """获取当前门控值（sigmoid后）"""
        return torch.sigmoid(self.prefix_gate).item()

    def perception_to_language_prefix(self, perception_feature: torch.Tensor,
                                      use_gate: bool = True) -> torch.Tensor:
        """将感知特征转换为语言模型前缀向量

        Args:
            perception_feature: (batch, perception_dim) 感知融合特征
            use_gate: 是否使用门控控制前缀强度

        Returns:
            prefix: (batch, prefix_len, language_dim) 语言前缀向量
        """
        prefix = self.perception_to_prefix(perception_feature)
        prefix = prefix.view(-1, self.prefix_len, self.language_dim)
        if use_gate:
            gate = torch.sigmoid(self.prefix_gate)
            prefix = prefix * gate
        return prefix

    def language_intent_to_perception(self, intent_vector: torch.Tensor) -> torch.Tensor:
        """将语言意图转换为感知反馈信号

        Args:
            intent_vector: (batch, intent_dim) I头提取的意图向量

        Returns:
            perception_feedback: (batch, perception_dim) 感知反馈
        """
        return self.intent_to_perception(intent_vector)

    def alignment_loss(self, perception_feature: torch.Tensor,
                       language_hidden: torch.Tensor) -> torch.Tensor:
        """计算多模态对齐损失（感知特征 ↔ 语言语义）

        Args:
            perception_feature: (batch, perception_dim)
            language_hidden: (batch, language_dim)

        Returns:
            loss: 对齐损失（余弦距离）
        """
        p_aligned = self.perception_align(perception_feature)
        l_aligned = self.language_align(language_hidden)
        p_norm = torch.nn.functional.normalize(p_aligned, dim=-1)
        l_norm = torch.nn.functional.normalize(l_aligned, dim=-1)
        cos_sim = (p_norm * l_norm).sum(dim=-1)
        return (1 - cos_sim).mean()

    def forward(self, perception_feature: torch.Tensor,
                language_model: Any,
                input_ids: torch.Tensor,
                use_perception_prefix: bool = True) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """端到端多模态-语言联动推理

        Args:
            perception_feature: (batch, perception_dim) 感知特征
            language_model: FourHeadLanguageModel实例
            input_ids: (batch, seq_len) 文本输入
            use_perception_prefix: 是否使用感知前缀

        Returns:
            logits: (batch, seq_len, vocab_size)
            meta: 包含意图、感知反馈等信息
        """
        batch_size = input_ids.shape[0]

        # 感知特征 → 语言前缀
        if use_perception_prefix and perception_feature is not None:
            perception_prefix = self.perception_to_language_prefix(perception_feature)
        else:
            perception_prefix = None

        # 语言模型推理 — 将感知前缀实际注入语言模型forward
        logits, loss, language_meta = language_model(
            input_ids, prefix=perception_prefix
        )

        # 提取语言意图（I头）
        intent_vector = language_meta.get("intent_vec")
        if intent_vector is not None:
            # 语言意图 → 感知反馈
            perception_feedback = self.language_intent_to_perception(intent_vector)
        else:
            perception_feedback = torch.zeros(batch_size, self.perception_dim,
                                              device=input_ids.device)

        meta = {
            "perception_prefix": perception_prefix,
            "intent_vector": intent_vector,
            "perception_feedback": perception_feedback,
            "language_meta": language_meta,
        }

        return logits, meta

    # ========================================================================
    # TrainableComponent接口实现
    # ========================================================================

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        return "multimodal_language_bridge"

    def get_default_train_config(self) -> ComponentTrainConfig:
        return ComponentTrainConfig(
            name="multimodal_language_bridge",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=0.3,
        )

    def get_train_config(self) -> ComponentTrainConfig:
        return self._train_config

    def is_trainable(self) -> bool:
        config = self.get_train_config()
        return config.enabled and not config.freeze and len(self.get_trainable_params()) > 0

    def set_train_config(self, config: ComponentTrainConfig):
        self._train_config = config

    def gate_growth_reward(self, align_loss: torch.Tensor, target_gate: float = 0.5,
                           reward_weight: float = 0.01) -> torch.Tensor:
        """门控自适应增长奖励

        当对齐损失较低时（感知特征和语言特征已经对齐），鼓励门控值增大；
        当对齐损失较高时，保持门控值较小，避免干扰生成。

        Args:
            align_loss: 对齐损失值
            target_gate: 目标门控值（最大可达到的值）
            reward_weight: 奖励权重

        Returns:
            gate_loss: 门控增长损失（负奖励，需要最小化）
        """
        gate = torch.sigmoid(self.prefix_gate)
        # 对齐质量：1 - align_loss（对齐越好，质量越高）
        alignment_quality = torch.clamp(1.0 - align_loss, 0.0, 1.0)
        # 鼓励门控向目标值增长，增长速度与对齐质量成正比
        target = target_gate * alignment_quality
        gate_loss = reward_weight * (gate - target).pow(2)
        return gate_loss

    def _resolve_align_input(self, batch: Dict[str, Any], source_keys, expected_dim: int,
                             name: str) -> Optional[torch.Tensor]:
        """[P646] 按配置候选键顺序解析对齐输入特征，零参数适配维度。

        背景：bridge 期望 perception_dim=256 / language_dim=896，但批次实际感知特征
        为 128 维（visual_features/brain_state/world_state），语言侧 standard_hidden_states
        为 [B,T,896] 时序张量。本方法：
          1. 按 source_keys 顺序取首个存在且为浮点张量的键；
          2. 3D 时序 → 时间维均值池化到 2D（零参数）；
          3. 末维 != expected_dim → 短则零补、长则截断到 expected_dim（零参数）。
        组件从未训练（perception_align/language_align 权重为初始化随机值），
        维度适配不损失任何已训练权重（如实记录）。无候选键命中返回 None（调用方优雅跳过）。
        """
        import torch.nn.functional as _F
        for key in (source_keys or []):
            val = batch.get(key)
            if val is None or not torch.is_tensor(val):
                continue
            if val.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
                continue
            t = val.float()
            # 时序 [B,T,D] → [B,D]（时间维均值池化，零参数）
            if t.dim() == 3:
                t = t.mean(dim=1)
            if t.dim() != 2:
                continue
            d = t.shape[-1]
            if d != expected_dim:
                if d < expected_dim:
                    t = _F.pad(t, (0, expected_dim - d))
                else:
                    t = t[:, :expected_dim].contiguous()
            return t
        return None

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """单步训练：多模态对齐损失 + 门控自适应增长 + ConceptAligner概念绑定

        对齐原理与MultimodalConceptAligner的对比学习一致，
        但保留可微分实现用于梯度回传（ConceptAligner.train_step是numpy实现）。
        同时将特征同步到ConceptAligner进行概念级对比学习。

        Args:
            batch: 包含perception_feature和language_hidden
            global_step: 全局步数
        """
        # [P646] 配置化键映射（P363）：原硬取 batch["perception_feature"]/["language_hidden"]，
        # 而批次从不写这两键 → 恒优雅跳过(loss=0)，组件从未真训练。现按配置候选键回退链解析，
        # 内部零参数适配维度（见 _resolve_align_input）。配置读失败用默认键，不硬编码维度。
        feed_cfg: Dict[str, Any] = {}
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            feed_cfg = (load_yaml_config("unified_training")
                        .get("data_pipeline", {}).get("language_bridge_feed", {}))
        except Exception as e:
            _logger.error("train_step 执行失败: %s", e)
            feed_cfg = {}
        if not feed_cfg.get("enabled", True):
            feed_cfg = {}
        perc_keys = feed_cfg.get("perception_source_keys", ["brain_state", "visual_features"])
        lang_keys = feed_cfg.get("language_source_keys", ["standard_hidden_states"])
        exp_perc = int(feed_cfg.get("expected_perception_dim", self.perception_dim))
        exp_lang = int(feed_cfg.get("expected_language_dim", self.language_dim))

        perception_feature = self._resolve_align_input(batch, perc_keys, exp_perc, "perception")
        language_hidden = self._resolve_align_input(batch, lang_keys, exp_lang, "language")
        # 兼容：批次若显式直写 perception_feature/language_hidden（已适配好维度）则优先直用
        if batch.get("perception_feature") is not None and torch.is_tensor(batch["perception_feature"]):
            perception_feature = batch["perception_feature"].float()
        if batch.get("language_hidden") is not None and torch.is_tensor(batch["language_hidden"]):
            language_hidden = batch["language_hidden"].float()

        target_gate = batch.get("target_gate", 0.5)
        concept_name = batch.get("concept_name")

        if perception_feature is None or language_hidden is None:
            import logging as _lg; _lg.getLogger("P652").warning("[P652] bridge skip perc=%s lang=%s keys=%s" % (None if perception_feature is None else list(perception_feature.shape), None if language_hidden is None else list(language_hidden.shape), [k for k in batch.keys() if not k.startswith('_')]))
            return TrainStepResult(
                loss=torch.tensor(0.0),
                metrics={"bridge_loss": 0.0, "status": "skipped"},
                auxiliary_losses={},
            )

        # 可微分对齐损失（用于梯度回传，原理与ConceptAligner一致）
        align_loss = self.alignment_loss(perception_feature, language_hidden)

        # 门控自适应增长奖励
        gate_loss = self.gate_growth_reward(align_loss, target_gate=target_gate)

        # 总损失
        total_loss = align_loss + gate_loss

        # 同步到MultimodalConceptAligner（概念级对比学习，复用已有实现）
        concept_info = {"status": "skipped"}
        concept_aligner_loss = 0.0
        if concept_name:
            concept_info = self.bind_to_concept(concept_name, perception_feature, language_hidden)
            # 调用ConceptAligner的对比学习（numpy实现，作为辅助信号）
            aligner = self._get_concept_aligner()
            if aligner is not None:
                try:
                    aligner_result = aligner.train_step()
                    concept_aligner_loss = aligner_result.get("loss", 0.0)
                except Exception as e:
                    _logger.debug("ConceptAligner训练失败: %s", e)

        metrics = {
            "alignment_loss": align_loss.item(),
            "gate_loss": gate_loss.item(),
            "gate_value": torch.sigmoid(self.prefix_gate).item(),
            "concept_aligner_loss": concept_aligner_loss,
            "concept_status": concept_info.get("status", "unknown"),
            "perception_active": perception_feature is not None,
            "language_active": language_hidden is not None,
        }

        return TrainStepResult(
            loss=total_loss,
            metrics=metrics,
            auxiliary_losses={
                "multimodal_alignment": align_loss,
                "gate_growth": gate_loss,
            },
        )

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        return {
            "total": total,
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "perception_to_prefix": sum(p.numel() for p in self.perception_to_prefix.parameters()),
            "intent_to_perception": sum(p.numel() for p in self.intent_to_perception.parameters()),
        }


# ============================================================================
# 模块级自动注册函数
# ============================================================================

def register_bridge_component() -> Optional[MultimodalLanguageBridge]:
    """自动注册多模态-语言桥接器到全局ComponentRegistry"""
    try:
        from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry

        registry = ComponentRegistry.get_instance()
        existing = registry.get("multimodal_language_bridge")
        if existing is not None:
            _logger.info("多模态-语言桥接器已注册，跳过")
            return existing

        bridge = MultimodalLanguageBridge(
            perception_dim=256,
            language_dim=896,
            intent_dim=256,
            prefix_len=4,
        )
        registry.register(bridge)
        _logger.info("多模态-语言桥接器已注册: 参数=%s", bridge.count_parameters()["total"])
        return bridge

    except Exception as e:
        _logger.error("多模态-语言桥接器注册失败: %s", e)
        return None


import os as _os
if _os.environ.get("TIANDAO_AUTO_REGISTER_BRIDGE", "1") == "1":
    try:
        register_bridge_component()
    except Exception as e:
        _logger.warning("language_bridge 执行失败: %s", e)
