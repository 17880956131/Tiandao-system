# -*- coding: utf-8 -*-
r"""
概念投影引擎 — 意识空间 ↔ 世界模型 的双向投影

核心思想:
  当意识空间 (Hilbert) 中出现一个概念"苹果", 它只是一个离散的基矢 |苹果⟩.
  系统真正理解这个概念需要:

    1. 概念提取: 从 Born 概率分布中抽取 Top 概念
       P(苹果) = |⟨苹果|ψ⟩|²  → 若 > 阈值 → 触发投影

    2. 属性扩展 (从知识库 / 训练数据 / 先验):
       苹果 → {颜色: 红/绿, 形状: 圆, 用途: 吃, 可持: 是,
              手感: 硬/光滑, 味道: 酸甜, 质地: 脆}

    3. 投影到世界模型:
       为 "苹果" 创建一个实体模型 (ObjectModel)
         - 3D 形状估计
         - 物理属性 (重量/大小/材料)
         - 语义属性 (类别→水果, 类别→食物)
         - 交互方式 (可握/可吃/可抛)

    4. 时序建模:
       苹果(t₀) → 被拿起(t₁) → 被吃(t₂) → 核(t₃)
       这四个状态组成一个时序的"苹果认知链"

    5. 反向注入意识空间:
       ObjectModel(苹果) → 重新编码为新的基矢组合
       |ψ'⟩ = α_苹果|苹果⟩ + α_红|红⟩ + α_圆|圆⟩ + α_水果|水果⟩ + α_酸甜|酸甜⟩
       → 重新注入 Hilbert 空间

  这个过程形成了一个闭环:
     Hilbert 认知 → 概念抽取 → 世界建模 → 属性扩展 → 时序推理 → 反注入 Hilbert

 在代码上, 我们实现为:
   ConceptProjector.recognize_and_project(Hilbert, threshold)
   → List[ProjectedConcept] 每个包含世界模型实体 + 属性
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
import json
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field

import numpy as np

from common.L1_0_definitions.types.cognitive.concept_projector_types import (
    ConceptAttribute,
    TemporalState,
)

logger = logging.getLogger("ConceptProjector")


@dataclass
class ProjectedConcept:
    """
    从 Hilbert 空间投影到世界模型的完整概念实体。

    生命周期:
        born  → 从 Hilbert Born 分布被检测到
        grow → 属性扩展 → 时序建模
        mature → 反向注入 Hilbert
    """
    name: str
    born_strength: float  # 初始 Born 概率
    category: str = "未知"

    attributes: List[ConceptAttribute] = field(default_factory=list)
    temporal_chain: List[TemporalState] = field(default_factory=list)

    hilbert_injection_weights: Dict[str, float] = field(default_factory=dict)
    # 例: {"红": 0.25, "圆": 0.18, "水果": 0.15, "可吃": 0.12, "甜": 0.08}

    born_time: float = field(default_factory=time.time)
    last_update_time: float = field(default_factory=time.time)
    lifetime: int = 100  # 此概念在世界模型中的"生命周期"
    age: int = 0

    def is_mature(self) -> bool:
        """是否已经完成投影、属性扩展、时序建模 → 可注入 Hilbert"""
        return len(self.attributes) >= 2 and len(self.temporal_chain) >= 2

    def describe(self) -> str:
        attr_str = ", ".join(f"{a.name}={a.value}" for a in self.attributes[:5])
        return f"{self.name}({self.category}, P={self.born_strength:.2f}, [{attr_str}])"


# ── 内置"先验知识库" ─────────────────────────────────────
# 这是启动系统前预置的一个小型概念数据库, 当某个概念被检测时,
# 系统会在这里查找已知属性, 以启动建模。
# 每次新学的属性会被追加到运行时字典中。

DEFAULT_CONCEPT_KNOWLEDGE: Dict[str, Dict[str, Any]] = {
    # 水果
    "苹果": {
        "category": "水果",
        "attributes": [
            ("颜色", "红色", 0.9),
            ("颜色", "绿色", 0.7),
            ("颜色", "黄色", 0.4),
            ("形状", "圆形", 0.95),
            ("质地", "光滑", 0.85),
            ("口感", "脆甜", 0.8),
            ("味道", "酸甜", 0.9),
            ("用途", "可吃", 1.0),
            ("类别", "水果", 1.0),
            ("类别", "食物", 0.95),
        ],
        "temporal": [
            (0, "完整", 1.0, ["完整", "红色", "圆形"]),
            (1, "手拿", 0.8, ["可握", "触觉:光滑"]),
            (2, "被咬", 0.7, ["白色", "甜酸"]),
            (3, "吃完", 0.5, ["果核", "圆形变小"]),
            (4, "果核", 0.3, ["果核", "不可吃"]),
        ],
    },
    "香蕉": {
        "category": "水果",
        "attributes": [
            ("颜色", "黄色", 0.9),
            ("颜色", "绿色", 0.3),
            ("形状", "弯曲", 0.85),
            ("口感", "软甜", 0.8),
            ("用途", "可吃", 1.0),
            ("类别", "水果", 1.0),
        ],
        "temporal": [
            (0, "完整", 1.0, ["黄色", "弯曲"]),
            (1, "剥皮", 0.8, ["白色", "软"]),
            (2, "吃", 0.7, ["甜"]),
            (3, "皮", 0.3, ["空皮", "不可吃"]),
        ],
    },

    # 日常物体
    "椅子": {
        "category": "家具",
        "attributes": [
            ("形状", "方形", 0.7),
            ("形状", "有靠背", 0.8),
            ("用途", "坐", 1.0),
            ("类别", "家具", 1.0),
            ("颜色", "棕色", 0.4),
            ("颜色", "黑色", 0.4),
            ("材料", "木头", 0.5),
            ("材料", "塑料", 0.4),
            ("材料", "金属", 0.3),
        ],
        "temporal": [
            (0, "空", 1.0, ["椅子", "直立"]),
            (1, "有人坐", 0.9, ["坐", "椅子"]),
            (2, "被推", 0.6, ["移动", "噪音"]),
        ],
    },
    "手机": {
        "category": "电子设备",
        "attributes": [
            ("形状", "矩形", 0.95),
            ("大小", "手持", 0.9),
            ("用途", "通讯", 0.9),
            ("用途", "娱乐", 0.7),
            ("类别", "电子设备", 1.0),
            ("屏幕", "有", 1.0),
        ],
        "temporal": [
            (0, "静止", 1.0, ["手机", "屏幕"]),
            (1, "被握", 0.9, ["手持", "亮屏"]),
            (2, "使用中", 0.8, ["按键", "亮屏", "注意力"]),
            (3, "充电", 0.5, ["插线", "低功耗"]),
        ],
    },

    # 感知概念
    "红": {
        "category": "颜色",
        "attributes": [("视觉属性", "波长", 0.8), ("视觉", "红色", 1.0)],
        "temporal": [],
    },
    "亮": {
        "category": "感知",
        "attributes": [("视觉", "明亮", 1.0), ("感觉", "温暖", 0.5)],
        "temporal": [],
    },
    "暗": {
        "category": "感知",
        "attributes": [("视觉", "黑暗", 1.0), ("感觉", "冷", 0.5)],
        "temporal": [],
    },
    "声音": {
        "category": "感知",
        "attributes": [("听觉", "声音", 1.0), ("振动", "存在", 0.8)],
        "temporal": [],
    },
    "动": {
        "category": "动作",
        "attributes": [("视觉", "变化", 1.0), ("状态", "不静止", 1.0)],
        "temporal": [],
    },
    "静止": {
        "category": "状态",
        "attributes": [("视觉", "无变化", 1.0), ("状态", "静止", 1.0)],
        "temporal": [],
    },

    # 元认知概念 (好奇心系统产生)
    "好奇": {
        "category": "元认知",
        "attributes": [("状态", "关注", 0.9), ("趋势", "想探索", 0.85)],
        "temporal": [],
    },
    "新": {
        "category": "元认知",
        "attributes": [("状态", "新出现", 1.0), ("趋势", "探索", 0.7)],
        "temporal": [],
    },
    "发现": {
        "category": "元认知",
        "attributes": [("状态", "发现", 1.0), ("动作", "关注", 0.8)],
        "temporal": [],
    },

    # 语言概念
    "你好": {
        "category": "语言",
        "attributes": [("语言", "问候", 1.0), ("含义", "打招呼", 0.95)],
        "temporal": [],
    },
    "谢谢": {
        "category": "语言",
        "attributes": [("语言", "感谢", 1.0), ("情感", "礼貌", 0.9)],
        "temporal": [],
    },
}

# 概念间关系图谱 → 用于扩展
CONCEPT_RELATIONS: Dict[str, List[Tuple[str, float]]] = {
    "苹果": [("红", 0.5), ("水果", 0.4), ("甜", 0.4), ("食物", 0.35), ("绿色", 0.2), ("圆形", 0.3)],
    "香蕉": [("黄色", 0.5), ("水果", 0.4), ("甜", 0.4), ("长", 0.25)],
    "椅子": [("坐", 0.6), ("家具", 0.5), ("木质", 0.3)],
    "手机": [("电子", 0.6), ("屏幕", 0.5), ("通讯", 0.4)],
    "好奇": [("探索", 0.5), ("新", 0.4), ("发现", 0.4)],
    "发现": [("新", 0.5), ("好奇", 0.4), ("探索", 0.3)],
}


class ConceptProjector(BaseModule):
    """
    概念投影引擎:
        Hilbert 空间态矢 → 检测主导概念 → 世界模型建模 → 反向注入 Hilbert

    核心工作流:
        1. recognize_from_hilbert(H)  → 从 Born 分布找到主导概念
        2. project_to_world_model(concepts)  → 为每个概念创建 ProjectedConcept (属性+时序)
        3. inject_back_to_hilbert(concepts, H)  → 将世界模型中的属性/时序重新编码为叠加态

    用例:
        cp = ConceptProjector()
        concepts = cp.recognize_from_hilbert(hilbert)
        projected = cp.project_to_world_model(concepts)
        cp.inject_back_to_hilbert(projected, hilbert)
        # 现在 hilbert 中不仅有原始"苹果", 还有"红/圆/甜/水果..."
    """

    def __init__(self,
                 threshold: float = 0.05,
                 max_concepts: int = 5):
        self.threshold = threshold
        self.max_concepts = max_concepts
        self._knowledge = dict(DEFAULT_CONCEPT_KNOWLEDGE)
        self._relations = dict(CONCEPT_RELATIONS)
        self._active_concepts: Dict[str, ProjectedConcept] = {}
        self._history: List[ProjectedConcept] = []
        self._total_projections = 0

    # ── 步骤 1: 从 Hilbert 空间识别概念 ───────────

    def recognize_from_hilbert(self, H) -> List[Tuple[str, float]]:
        """
        从 HilbertConsciousnessSpace 的 Born 概率分布中抽取 Top 概念。

        Returns: [(概念名, Born 概率), ...]
        """
        if H is None or not hasattr(H, 'born_probabilities'):
            return []

        born = H.born_probabilities()
        concepts = []
        for name, prob in born.items():
            if prob >= self.threshold:
                # 跳过旧的 dim_N 概念 (只是数字标签)
                if name.startswith('dim_') or name.startswith('vis_'):
                    continue
                concepts.append((name, float(prob)))

        concepts.sort(key=lambda x: -x[1])
        return concepts[:self.max_concepts]

    # ── 步骤 2: 投影到世界模型 (属性扩展 + 时序) ──

    def project_to_world_model(self,
                                concepts: List[Tuple[str, float]]
                                ) -> List[ProjectedConcept]:
        """
        为识别出的每个概念创建一个 ProjectedConcept 实体，
        包含它的属性集 + 时序状态链。
        """
        projected = []
        for name, strength in concepts:
            pc = self._build_concept_entity(name, strength)
            projected.append(pc)
            self._active_concepts[name] = pc

        # 关联概念扩展: 检查已激活概念间的关系 → 自动扩展
        for pc in projected:
            self._expand_by_relations(pc)

        self._total_projections += len(projected)
        logger.info(
            f"投影: {len(projected)} 个概念 → 世界模型 "
            f"(总投影={self._total_projections})"
        )
        return projected

    def _build_concept_entity(self, name: str, strength: float) -> ProjectedConcept:
        """为单个概念构建实体"""
        pc = ProjectedConcept(name=name, born_strength=strength)

        # A. 从知识库查属性
        if name in self._knowledge:
            entry = self._knowledge[name]
            pc.category = entry.get('category', '未知')
            for attr in entry.get('attributes', []):
                if len(attr) >= 3:
                    pc.attributes.append(ConceptAttribute(
                        name=attr[0], value=str(attr[1]), confidence=float(attr[2]),
                        source="default",
                    ))
                elif len(attr) == 2:
                    pc.attributes.append(ConceptAttribute(
                        name=attr[0], value=str(attr[1]), confidence=0.7,
                        source="default",
                    ))
            # B. 时序链
            for t_state in entry.get('temporal', []):
                if len(t_state) >= 3:
                    ts = TemporalState(
                        t=int(t_state[0]),
                        state=str(t_state[1]),
                        weight=float(t_state[2]),
                        active_attributes=list(t_state[3]) if len(t_state) > 3 else [],
                    )
                    pc.temporal_chain.append(ts)

        # C. 概念的 Hilbert 注入权重 — 把属性转换回概念权重
        #    主导概念占 35%, 每个属性占 5-15%
        weights: Dict[str, float] = {name: 0.35}
        total_attr = 0.0
        for a in pc.attributes:
            key = a.value if a.value not in weights else f"{a.name}={a.value}"
            w = 0.08 * a.confidence
            weights[key] = weights.get(key, 0.0) + w
            total_attr += w

        # 归一化到总和 1.0
        w_sum = sum(weights.values())
        if w_sum > 0:
            weights = {k: v / w_sum for k, v in weights.items()}
        pc.hilbert_injection_weights = weights

        return pc

    def _expand_by_relations(self, pc: ProjectedConcept):
        """通过概念关系图谱做扩展 — 发现"苹果"后, 自动关联"红色/甜/水果"等概念"""
        if pc.name in self._relations:
            for related_name, rel_weight in self._relations[pc.name]:
                pc.hilbert_injection_weights[related_name] = \
                    pc.hilbert_injection_weights.get(related_name, 0) + rel_weight * 0.15

    # ── 步骤 3: 从世界模型反注入 Hilbert ───────

    def inject_back_to_hilbert(self,
                                projected: List[ProjectedConcept],
                                H) -> Dict[str, float]:
        """
        将世界模型中所有概念的属性 → 合并为一个叠加态权重字典
        并通过 H.encode_superposition() 注入 Hilbert 空间。

        返回实际注入的概念 → 权重映射
        """
        if not projected:
            return {}

        merged: Dict[str, float] = {}
        for pc in projected:
            for concept, w in pc.hilbert_injection_weights.items():
                merged[concept] = merged.get(concept, 0) + w * (0.5 + 0.5 * pc.born_strength)

        # 归一化
        w_sum = sum(merged.values())
        if w_sum > 0:
            merged = {k: v / w_sum for k, v in merged.items()}

        # 注入 Hilbert 空间 (与现有状态叠加, 不覆盖)
        if hasattr(H, 'encode_superposition') and merged:
            H.encode_superposition(merged)

        logger.info(
            f"反注入: {len(projected)} 个概念 → Hilbert 空间 "
            f"(概念扩展为 {len(merged)} 个相关概念)"
        )
        return merged

    # ── 综合工作流: 一步完成识别+投影+反注入 ─

    def run_projection_cycle(self, H) -> Dict[str, Any]:
        """
        完整投影循环 — 主要供 orch 调用:
            1. Hilbert → 抽取主导概念
            2. → 世界模型: 为每个概念扩展属性+时序
            3. → Hilbert: 反注入
        """
        result = {
            'recognized': [],
            'projected': [],
            'injected_weights': {},
        }

        concepts = self.recognize_from_hilbert(H)
        result['recognized'] = concepts

        if concepts:
            projected = self.project_to_world_model(concepts)
            result['projected'] = [(p.name, p.category, len(p.attributes)) for p in projected]
            injected = self.inject_back_to_hilbert(projected, H)
            result['injected_weights'] = dict(sorted(injected.items(), key=lambda x: -x[1])[:10])

        return result

    # ── 学习/记忆: 把新学属性追加到知识库 ──

    def learn_attribute(self, concept_name: str, attr_name: str, attr_value: str,
                        confidence: float = 0.7):
        """运行时追加学到的属性 — 积累经验"""
        if concept_name not in self._knowledge:
            self._knowledge[concept_name] = {
                "category": "学习",
                "attributes": [],
                "temporal": [],
            }
        self._knowledge[concept_name]["attributes"].append(
            (attr_name, attr_value, confidence)
        )
        logger.info(f"学到: {concept_name}.{attr_name} = {attr_value} (conf={confidence})")

    # ── 状态报告 ─────────────────────────────

    def report(self) -> Dict[str, Any]:
        return {
            'total_projections': self._total_projections,
            'total_known_concepts': len(self._knowledge),
            'total_relations': len(self._relations),
            'active_concepts': list(self._active_concepts.keys())[:20],
        }

    def describe_projection(self, name: str) -> str:
        """对某个概念的世界模型做文字描述 — 便于调试"""
        if name not in self._active_concepts:
            return f"(未投影) {name}"
        pc = self._active_concepts[name]

        lines = [f"[{pc.name}] <{pc.category}>  Born={pc.born_strength:.2f}"]
        for a in pc.attributes[:10]:
            lines.append(f"   · {a.name}: {a.value} (conf={a.confidence:.2f})")
        if pc.temporal_chain:
            lines.append("   ─ 时序链:")
            for ts in pc.temporal_chain:
                lines.append(f"     t={ts.t}: {ts.state} (w={ts.weight:.2f})")
        if pc.hilbert_injection_weights:
            lines.append("   ─ Hilbert 反注入权重:")
            sorted_w = sorted(pc.hilbert_injection_weights.items(), key=lambda x: -x[1])
            for k, v in sorted_w[:10]:
                lines.append(f"     |{k}⟩ → {v:.3f}")
        return "\n".join(lines)

    # ── 概念关系图的动态构建 ──────────────────

    def build_concept_graph(self, threshold: float = 0.05) -> Dict[str, Any]:
        """
        构建当前世界模型中的概念关系图 (便于可视化和分析)
        """
        nodes: Set[str] = set()
        edges: List[Tuple[str, str, float]] = []

        for name, pc in self._active_concepts.items():
            nodes.add(name)
            nodes.update(pc.hilbert_injection_weights.keys())
            for related, w in self._relations.get(name, []):
                if w >= threshold:
                    edges.append((name, related, w))

        return {
            'nodes': sorted(nodes),
            'edges': edges,
            'node_count': len(nodes),
            'edge_count': len(edges),
        }

    def to_geometry(self) -> Dict[str, Any]:
        concepts_data = []
        for name, pc in self._active_concepts.items():
            concepts_data.append({
                'name': pc.name,
                'category': pc.category,
                'born_strength': pc.born_strength,
                'age': pc.age,
                'mature': pc.is_mature(),
                'attribute_count': len(pc.attributes),
                'temporal_count': len(pc.temporal_chain),
                'injection_weight_sum': sum(pc.hilbert_injection_weights.values()),
            })

        graph_data = self.build_concept_graph()

        category_stats = {}
        for pc in self._active_concepts.values():
            cat = pc.category
            if cat not in category_stats:
                category_stats[cat] = {'count': 0, 'total_strength': 0.0}
            category_stats[cat]['count'] += 1
            category_stats[cat]['total_strength'] += pc.born_strength

        geometry_data = {
            'active_concepts': concepts_data,
            'concept_graph': graph_data,
            'category_distribution': category_stats,
            'knowledge_stats': {
                'total_known': len(self._knowledge),
                'total_projections': self._total_projections,
                'total_relations': len(self._relations),
            },
        }
        return geometry_data
