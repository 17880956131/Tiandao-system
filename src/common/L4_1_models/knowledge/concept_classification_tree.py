# -*- coding: utf-8 -*-
"""概念分类树组件 — ConceptClassificationTree

定位（P441 补充）：知识脑区是"平面存储"（LocalKnowledgeStore 嵌入+检索），
无概念层级关系；kg/ 目录无概念图谱实现。本组件提供：
  - 概念节点 is_a / part_of 层级（分类树配置数据输入）
  - 跨模态概念绑定：概念 → 多模态嵌入（文本/视觉/听觉）
  - train_step 概念对齐损失：上下位概念嵌入距离约束（is_a 近于兄弟）

约束：P373 五项接口；train_step 缺失输入零损失降级；概念图只读结构。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger("ConceptClassificationTree")


class ConceptNode:
    """分类树概念节点"""
    def __init__(self, concept_id: str, name: str = "",
                 parent_id: Optional[str] = None, level: int = 0):
        self.concept_id = concept_id
        self.name = name or concept_id
        self.parent_id = parent_id
        self.level = int(level)
        self.children: List[str] = []
        self.relations: Dict[str, List[str]] = {}  # relation -> [target_ids]
        self.modality_embeddings: Dict[str, torch.Tensor] = {}

    def add_relation(self, relation: str, target_id: str) -> None:
        if relation not in self.relations:
            self.relations[relation] = []
        if target_id not in self.relations[relation]:
            self.relations[relation].append(target_id)


class ConceptClassificationTree(nn.Module):
    """概念分类树（知识脑区层级结构补充）

    结构：concept_id → ConceptNode，支持 is_a（上下位）/ part_of（组成）层级。
    训练：父-子嵌入距离应小于兄弟距离（层次对比损失）。
    推理：get_path / get_children / classify_feature。
    """

    def __init__(self, input_dim: int = 128, proj_dim: int = 64,
                 max_concepts: int = 4096):
        super().__init__()
        self.input_dim = int(input_dim)
        self.proj_dim = int(proj_dim)
        self.max_concepts = int(max_concepts)
        self._nodes: Dict[str, ConceptNode] = {}
        self._root_id: Optional[str] = None
        self._concept_proj = nn.Linear(input_dim, proj_dim)
        self._stats = {"concept_count": 0, "relation_count": 0,
                       "trained_steps": 0}

    # ── P373 五接口 ──
    def get_component_name(self) -> str:
        return "concept_classification_tree"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(), enabled=True,
            learning_rate=1e-4, weight_decay=1e-5, freeze=False,
            grad_clip=1.0, loss_weight=1.0,
        )

    def get_default_train_config(self):
        """[P441] 协议4方法契约：默认训练配置"""
        return self.get_train_config()

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        emb = batch.get("concept_embeddings")
        parents = batch.get("concept_parents")
        if emb is None or parents is None or emb.numel() == 0:
            dev = self._first_dev()
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "missing_concept_input"})
        proj = F.normalize(self._concept_proj(emb), dim=-1)
        n = proj.shape[0]
        if n < 2:
            dev = proj.device
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "single_concept"})
        # 层次对比：子节点应接近父节点、远离非父节点
        parent_idx = parents.to(proj.device).long().reshape(-1)
        child = proj
        parent = proj[parent_idx]
        sim_parent = F.cosine_similarity(child, parent, dim=-1)
        # 随机负样本：非父节点
        rand_idx = torch.randint(0, n, (n,), device=proj.device)
        rand_idx = torch.where(rand_idx == parent_idx,
                               (rand_idx + 1) % n, rand_idx)
        sim_neg = F.cosine_similarity(child, proj[rand_idx], dim=-1)
        loss = F.relu(1.0 - sim_parent + sim_neg).mean()
        self._stats["trained_steps"] += 1
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.detach()),
                     "concepts": len(self._nodes)})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    # ── 概念树构建 ──
    def add_concept(self, concept_id: str, name: str = "",
                    parent_id: Optional[str] = None) -> str:
        """添加概念节点（可指定父节点，自动建立 is_a 层级）"""
        if len(self._nodes) >= self.max_concepts:
            return ""
        cid = str(concept_id)
        if cid not in self._nodes:
            level = 0
            if parent_id and parent_id in self._nodes:
                level = self._nodes[parent_id].level + 1
            self._nodes[cid] = ConceptNode(
                concept_id=cid, name=name, parent_id=parent_id, level=level)
            if parent_id and parent_id in self._nodes:
                self._nodes[parent_id].children.append(cid)
                self._nodes[parent_id].add_relation("is_a", cid)
                self._stats["relation_count"] += 1
            if self._root_id is None:
                self._root_id = cid
            self._stats["concept_count"] = len(self._nodes)
        return cid

    def add_relation(self, source_id: str, relation: str,
                     target_id: str) -> bool:
        """添加概念间关系（如 part_of / related_to）"""
        if source_id not in self._nodes or target_id not in self._nodes:
            return False
        self._nodes[source_id].add_relation(str(relation), str(target_id))
        self._stats["relation_count"] += 1
        return True

    def bind_modality(self, concept_id: str, modality: str,
                      embedding: torch.Tensor) -> bool:
        """绑定概念的多模态嵌入（文本/视觉/听觉）"""
        if concept_id not in self._nodes:
            return False
        self._nodes[concept_id].modality_embeddings[str(modality)] = \
            embedding.detach().cpu()
        return True

    # ── 推理接口 ──
    def get_path(self, concept_id: str) -> List[str]:
        """获取从根到叶的层级路径"""
        path: List[str] = []
        cid: Optional[str] = str(concept_id)
        visited = set()
        while cid and cid in self._nodes and cid not in visited:
            path.append(cid)
            visited.add(cid)
            cid = self._nodes[cid].parent_id
        return path[::-1]

    def get_children(self, concept_id: str) -> List[str]:
        return list(self._nodes.get(str(concept_id), ConceptNode("")).children)

    def get_related(self, concept_id: str,
                    relation: str) -> List[str]:
        node = self._nodes.get(str(concept_id))
        if node is None:
            return []
        return list(node.relations.get(str(relation), []))

    def classify_feature(self, feature: torch.Tensor,
                         top_k: int = 3) -> List[str]:
        """按特征相似度将输入归类到最接近的概念（含层级加权）"""
        if not self._nodes or feature.numel() == 0:
            return []
        feat = F.normalize(self._concept_proj(feature.float()), dim=-1)
        scores: List[tuple] = []
        with torch.no_grad():
            for cid, node in self._nodes.items():
                emb = node.modality_embeddings.get("visual")
                if emb is None:
                    emb = node.modality_embeddings.get("text")
                if emb is None:
                    continue
                emb_t = F.normalize(
                    self._concept_proj(emb.float().to(feat.device)), dim=-1)
                sim = float(F.cosine_similarity(feat, emb_t, dim=-1))
                # 层级加权：父节点轻微加成（泛化优先）
                scores.append((cid, sim + 0.02 * node.level))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [cid for cid, _ in scores[: max(1, int(top_k))]]

    def serialize(self) -> Dict[str, Any]:
        """序列化概念树（供知识脑区持久化）"""
        return {
            "root_id": self._root_id,
            "nodes": [
                {"concept_id": nd.concept_id, "name": nd.name,
                 "parent_id": nd.parent_id, "level": nd.level,
                 "children": nd.children, "relations": nd.relations}
                for nd in self._nodes.values()
            ],
            "stats": dict(self._stats),
        }

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)
