# -*- coding: utf-8 -*-
"""
海马体模块 (Hippocampus Module) — 记忆脑区

解剖学对应：海马体 (Hippocampus) + 内嗅皮层 (Entorhinal Cortex)
功能：
  - 短期记忆 (Working Memory / Episodic Buffer)：快速编码当前情景
  - 长期记忆 (Semantic Memory)：慢速巩固后的稳定知识
  - 记忆巩固 (Consolidation)：睡眠/静息期回放，情景记忆→语义知识
  - 模式补全 (Pattern Completion)：CA3递归网络，部分线索激活完整记忆

复用已有实现：
  - neural/brain_core.py 中的 HippocampusConsolidator
  - L4_0_engines/memory/ 中的记忆精炼工具

P145规范：实现TrainableComponent接口，接入WholeBrainTrainingEngine
"""
from __future__ import annotations
from common.L4_1_models.memory.hippocampus_trainable_mixin import HippocampusTrainableMixin

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from common.L3_0_base.base.trainer.trainable_component import (
    ComponentTrainConfig,
    TrainStepResult,
)

logger = logging.getLogger(__name__)


class HippocampusModule(HippocampusTrainableMixin, nn.Module):
    """
    海马体记忆模块 — 全脑模型的记忆脑区

    三层记忆结构：
      1. 感觉登记 (Sensory Register)：极短期，原始感知特征 (<1秒)
      2. 短期记忆 (Short-Term / Episodic)：最近N个情景的概念快照
      3. 长期记忆 (Long-Term / Semantic)：巩固后的稳定知识权重

    训练机制：
      - 前向：接收当前脑区激活，存储为情景记忆
      - 巩固：定期回放情景记忆，提取共同模式，写入长期记忆
      - 损失：新模式发现奖励 + 记忆重构损失
    """

    def __init__(
        self,
        input_dim: int = 256,
        episodic_buffer_size: int = 20,
        consolidate_every: int = 5,
        working_memory_size: int = 8,
        temporal_history_enabled: bool = True,
        history_capacity: int = 64,
        supersede_threshold: float = 0.05,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.episodic_buffer_size = episodic_buffer_size
        self.consolidate_every = consolidate_every
        self.working_memory_size = working_memory_size
        # [P85x] 时序记忆历史（P363 配置化）：取代-失效语义——概念被显著更新时
        # 旧值入历史存档而非直接覆盖（对齐 Graphiti 有效性窗口思想；经历不可篡改）
        self.temporal_history_enabled = temporal_history_enabled
        self.history_capacity = history_capacity
        self.supersede_threshold = supersede_threshold

        # ─── 短期记忆：工作记忆 (Working Memory) ───
        # 最近N个时间步的脑区激活状态
        self.working_memory: List[torch.Tensor] = []

        # ─── 情景记忆缓冲 (Episodic Buffer) ───
        # 保存概念权重快照，用于后续巩固
        self.episodic_buffer: List[Dict[str, float]] = []
        # [P262] 经验快照（state 张量，与概念缓冲同步 FIFO）——
        # 供海马整合器做经验回放（CA3 重建学习真实经验，而非实时状态）
        self.episodic_states: List[torch.Tensor] = []

        # ─── 长期记忆：巩固后的语义知识 ───
        self.consolidated: Dict[str, float] = {}
        # [P85x] 时序历史存档：concept -> [{weight, step, superseded_by}]——被取代的旧值
        # 保留在这里（不删除）；溯源元数据 consolidated_meta 记录最近更新步/取代计数
        self.consolidated_history: Dict[str, List[Dict[str, float]]] = {}
        self.consolidated_meta: Dict[str, Dict[str, Any]] = {}

        # [P254] 训练组件初始化（记忆重构投影）
        self._init_hippocampus_trainable()

        # ─── CA3 递归网络 (模式补全) ───
        # 模拟海马体CA3区的递归连接，支持模式补全
        self.ca3_recurrent = nn.Linear(input_dim, input_dim, bias=False)
        nn.init.eye_(self.ca3_recurrent.weight)  # 初始恒等，便于模式补全

        # ─── 记忆编码网络 ───
        # 将感知特征编码为概念权重分布
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.GELU(),
            nn.Linear(input_dim // 2, 32),  # 32个概念槽位
            nn.Softmax(dim=-1),
        )

        # ─── 记忆重构网络 ───
        # 从巩固后的语义知识重构原始感知特征（用于计算重构损失）
        self.decoder = nn.Sequential(
            nn.Linear(32, input_dim // 2),
            nn.GELU(),
            nn.Linear(input_dim // 2, input_dim),
        )

        # ─── 训练计数器 ───
        self._step = 0
        self._last_consolidation = -1

        # ─── 训练配置 (P145 TrainableComponent) ───
        self._train_config = ComponentTrainConfig(
            name="hippocampus_memory",
            enabled=True,
            learning_rate=1e-4,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=0.2,
            train_every_n_steps=1,
        )

    # ==================================================================
    # 记忆存储与检索
    # ==================================================================

    def store(self, brain_state: torch.Tensor) -> Dict[str, Any]:
        """
        存储当前脑区状态到短期记忆

        Args:
            brain_state: (batch, input_dim) 当前脑区激活

        Returns:
            存储结果字典
        """
        if brain_state.dim() == 1:
            brain_state = brain_state.unsqueeze(0)

        # 1. 存入工作记忆
        self.working_memory.append(brain_state.detach().clone())
        if len(self.working_memory) > self.working_memory_size:
            self.working_memory.pop(0)

        # 2. 编码为概念权重，存入情景记忆
        concept_weights = self.encoder(brain_state)  # (batch, 32)
        concepts = {}
        for i in range(concept_weights.size(-1)):
            w = float(concept_weights[0, i].item())
            if w > 0.02:  # 只存储显著激活的概念
                concepts[f"concept_{i:02d}"] = w

        self.episodic_buffer.append(concepts)
        if len(self.episodic_buffer) > self.episodic_buffer_size:
            self.episodic_buffer.pop(0)

        # [P262] 同步保存经验 state 快照（与概念缓冲同一 FIFO 纪律）
        self.episodic_states.append(brain_state[0].detach().clone())
        if len(self.episodic_states) > self.episodic_buffer_size:
            self.episodic_states.pop(0)

        return {
            "working_memory_size": len(self.working_memory),
            "episodic_buffer_size": len(self.episodic_buffer),
            "active_concepts": len(concepts),
            "top_concepts": sorted(concepts.items(), key=lambda x: -x[1])[:5],
        }

    def retrieve(
        self,
        query: torch.Tensor,
        top_k: int = 5,
        mode: str = "hybrid",
    ) -> List[Tuple[str, float]]:
        """
        根据查询检索长期记忆中的相关概念

        Args:
            query: (batch, input_dim) 查询特征
            top_k: 返回前K个概念
            mode: 检索模式——"semantic"=纯语义相似（原行为）；
                  "hybrid"=语义 + 关键词 + 时间加权（[P85x] 混合检索增强）

        Returns:
            [(concept_name, weight), ...] 按权重降序
        """
        if not self.consolidated:
            return []

        # 编码查询为概念分布
        concept_weights = self.encoder(query)  # (batch, 32)

        # 语义分：与巩固后的记忆做相似度匹配
        scores = {}
        for concept, weight in self.consolidated.items():
            try:
                idx = int(concept.split("_")[1])
                if idx < concept_weights.size(-1):
                    query_w = float(concept_weights[0, idx].item())
                    scores[concept] = query_w * weight
            except (ValueError, IndexError) as e:
                logger.warning("retrieve 执行失败: %s", e)
                continue

        if mode == "hybrid":
            # [P85x] 混合检索：语义*0.6 + 关键词*0.25 + 时间加权*0.15
            # 关键词分：查询概念分布 top3 直接匹配
            top_indices = concept_weights[0].topk(min(3, concept_weights.size(-1))).indices.tolist()
            keyword_hits = {f"concept_{i:02d}": 1.0 for i in top_indices}
            # 时间加权：最近更新的概念权重更高（recency boost）
            max_step = max(
                (self.consolidated_meta.get(c, {}).get("last_step", 0) for c in self.consolidated),
                default=0,
            )
            hybrid = {}
            for concept, sem_score in scores.items():
                kw = keyword_hits.get(concept, 0.0)
                meta_step = self.consolidated_meta.get(concept, {}).get("last_step", 0)
                recency = meta_step / max_step if max_step > 0 else 0.0
                hybrid[concept] = sem_score * 0.6 + kw * 0.25 + recency * 0.15
            scores = hybrid

        return sorted(scores.items(), key=lambda x: -x[1])[:top_k]

    def pattern_completion(self, partial_input: torch.Tensor) -> torch.Tensor:
        """
        CA3模式补全：从部分输入恢复完整记忆

        模拟海马体CA3区的递归网络，通过自联想记忆
        从残缺的线索中恢复完整的记忆模式。

        Args:
            partial_input: (batch, input_dim) 部分输入（可能有mask）

        Returns:
            补全后的完整特征
        """
        # CA3递归：多次迭代，每次将输出反馈到输入
        x = partial_input
        for _ in range(3):  # 3次递归迭代
            x = self.ca3_recurrent(x)
            x = torch.tanh(x)
        return x

    # ==================================================================
    # 记忆巩固 (Consolidation)
    # ==================================================================

    def consolidate(self, force: bool = False) -> Dict[str, Any]:
        """
        记忆巩固：将情景记忆回放并整合为长期语义知识

        生物学依据：
          - 清醒期：海马体快速编码情景记忆
          - 睡眠/静息期：海马体→新皮层回放，巩固为语义知识
          - CA1/CA3形成递归网络做模式补全

        Args:
            force: 是否强制巩固（忽略间隔）

        Returns:
            巩固结果字典
        """
        self._step += 1

        if not force and (self._step - self._last_consolidation) < self.consolidate_every:
            return {
                "new_semantic": {},
                "n_episodes": 0,
                "novel_patterns": 0,
                "total_consolidated": len(self.consolidated),
                "status": "skipped",
            }

        if len(self.episodic_buffer) < 2:
            return {
                "new_semantic": {},
                "n_episodes": len(self.episodic_buffer),
                "novel_patterns": 0,
                "total_consolidated": len(self.consolidated),
                "status": "insufficient_episodes",
            }

        # ─── 跨情景整合：统计所有情景中共同出现的概念 ───
        cooccurrence: Dict[str, float] = {}
        n_episodes = len(self.episodic_buffer)

        for episode in self.episodic_buffer:
            for concept, w in episode.items():
                if w < 0.01:  # 从0.05降低，适应低激活模式
                    continue
                cooccurrence[concept] = cooccurrence.get(concept, 0.0) + w

        # 归一化（除以情景数）
        for k in cooccurrence:
            cooccurrence[k] /= max(1.0, float(n_episodes))

        # ─── 将稳定出现的概念加入长期记忆 ───
        new_semantic: Dict[str, float] = {}
        novel_patterns = 0
        for concept, avg_w in cooccurrence.items():
            if avg_w >= 0.01:  # 稳定出现阈值（降低到0.01，适应低激活模式）
                prev = self.consolidated.get(concept, 0.0)
                # 指数移动平均：旧记忆*0.9 + 新证据*0.1
                new_val = prev * 0.9 + avg_w * 0.1
                # [P85x] 取代-失效语义：显著变化时旧值入历史存档（不删除，可回溯）
                if (
                    self.temporal_history_enabled
                    and concept in self.consolidated
                    and abs(new_val - prev) >= self.supersede_threshold
                ):
                    hist = self.consolidated_history.setdefault(concept, [])
                    hist.append({
                        "weight": prev,
                        "step": self._step,
                        "superseded_by": new_val,
                    })
                    if len(hist) > self.history_capacity:
                        hist.pop(0)  # 容量上限（FIFO，保留最近版本）
                    # 溯源元数据：取代计数 +1
                    meta = self.consolidated_meta.setdefault(
                        concept, {"last_step": self._step, "supersede_count": 0, "episode_id": None}
                    )
                    meta["supersede_count"] = meta.get("supersede_count", 0) + 1
                self.consolidated[concept] = new_val
                # [P85x] 溯源：记录最近更新步
                self.consolidated_meta.setdefault(
                    concept, {"last_step": self._step, "supersede_count": 0, "episode_id": None}
                )["last_step"] = self._step
                if prev < 0.05:
                    novel_patterns += 1
                new_semantic[concept] = new_val

        self._last_consolidation = self._step

        return {
            "new_semantic": new_semantic,
            "n_episodes": n_episodes,
            "novel_patterns": novel_patterns,
            "total_consolidated": len(self.consolidated),
            "status": "consolidated",
        }

    # ==================================================================
    # 前向传播
    # ==================================================================

    def forward(self, brain_state: torch.Tensor) -> Dict[str, Any]:
        """
        前向传播：存储当前状态 + 尝试巩固 + 返回记忆信号

        Args:
            brain_state: (batch, input_dim) 当前脑区激活

        Returns:
            包含记忆信号和重构特征的字典
        """
        # 1. 存储到短期记忆
        store_result = self.store(brain_state)

        # 2. 尝试巩固
        consolidate_result = self.consolidate(force=False)

        # 3. 模式补全：从当前状态恢复更完整的记忆
        completed = self.pattern_completion(brain_state)

        # 4. 从巩固后的记忆重构特征（用于计算重构损失）
        if self.consolidated:
            # 构建巩固后的概念向量
            concept_vec = torch.zeros(1, 32, device=brain_state.device)
            for concept, weight in self.consolidated.items():
                try:
                    idx = int(concept.split("_")[1])
                    if idx < 32:
                        concept_vec[0, idx] = weight
                except (ValueError, IndexError) as e:
                    logger.warning("forward 执行失败: %s", e)
                    continue
            reconstructed = self.decoder(concept_vec)
        else:
            reconstructed = brain_state.clone()

        return {
            "completed_state": completed,
            "reconstructed": reconstructed,
            "store_result": store_result,
            "consolidate_result": consolidate_result,
        }

    # ==================================================================
    # P145 TrainableComponent 接口
    # ==================================================================

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取可训练参数列表"""
        return [p for p in self.parameters() if p.requires_grad]

    def get_component_name(self) -> str:
        """获取组件名称"""
        return "hippocampus_memory"

    def get_default_train_config(self):
        """[P368] TrainableComponent 接口：返回默认训练配置"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(name=self.get_component_name())


    def get_train_config(self) -> ComponentTrainConfig:
        """获取训练配置"""
        return self._train_config

    def is_trainable(self) -> bool:
        """是否可训练"""
        return self._train_config.enabled and not self._train_config.freeze

    def train_step(self, batch: Dict[str, Any], global_step: int) -> TrainStepResult:
        """[P254] 统一图契约训练步（转发 Mixin train_step_unified；
        旧实现/键不匹配被 L8 跳过，已对齐为 TrainStepResult）"""
        return self.train_step_unified(batch, global_step)
    def get_memory_summary(self) -> Dict[str, Any]:
        """获取记忆系统状态摘要"""
        return {
            "working_memory_size": len(self.working_memory),
            "episodic_buffer_size": len(self.episodic_buffer),
            "consolidated_concepts": len(self.consolidated),
            # [P85x] 时序历史统计：被取代入档的概念版本总数 + 有溯源元数据的概念数
            "history_versions": sum(len(v) for v in self.consolidated_history.values()),
            "history_concepts": len(self.consolidated_history),
            "traceable_concepts": sum(
                1 for m in self.consolidated_meta.values() if m.get("last_step", 0) > 0
            ),
            "top_consolidated": sorted(
                self.consolidated.items(), key=lambda x: -x[1]
            )[:10],
            "ca3_weight_norm": float(self.ca3_recurrent.weight.norm().item()),
            "step": self._step,
        }


# ==================================================================
# 组件注册函数
# ==================================================================

def register_hippocampus_component(
    input_dim: int = 256,
    episodic_buffer_size: int = 20,
    consolidate_every: int = 5,
) -> HippocampusModule:
    """
    创建并注册海马体记忆组件到全脑训练引擎

    Args:
        input_dim: 输入特征维度
        episodic_buffer_size: 情景记忆缓冲大小
        consolidate_every: 每N步巩固一次

    Returns:
        HippocampusModule实例
    """
    from common.L3_0_base.base.trainer.trainable_component import ComponentRegistry

    component = HippocampusModule(
        input_dim=input_dim,
        episodic_buffer_size=episodic_buffer_size,
        consolidate_every=consolidate_every,
    )

    registry = ComponentRegistry.get_instance()
    registry.register(component)
    logger.info(
        "海马体记忆组件已注册: input_dim=%d, episodic_buffer=%d, consolidate_every=%d",
        input_dim,
        episodic_buffer_size,
        consolidate_every,
    )

    return component

    def get_state(self, batch_size: int = 2) -> "torch.Tensor":
        """[P177] 返回脑区状态嵌入（用于认知意识矩阵多源输入/全局工作空间）"""
        import torch
        if not hasattr(self, "_state_embedding") or self._state_embedding is None:
            device = next(self.parameters()).device if any(True for _ in self.parameters()) else "cpu"
            self._state_embedding = torch.nn.Parameter(
                torch.randn(1, 256, device=device) * 0.02
            )
        return self._state_embedding.expand(batch_size, -1)