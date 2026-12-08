# -*- coding: utf-8 -*-
"""
======================================================================
MythProjectionMixin — 神话投影引擎

将语言/现实碎片投影为神话原型概念，是 LanguageConsciousnessDialogue 的组件。

功能:
  - project_myth_concept: 整合离散现实信息 → 意识空间 → 神话原型
  - forge_myth_meaning: 锻造概念的神话意义
  - mythic_imagination_loop: 神话-想象循环迭代深化

依赖 host 类提供:
  - self._provenance: ConceptProvenanceTracker
  - self._encoder: LanguageConsciousnessEncoder
  - self.record_activation()

用法:
  class LanguageConsciousnessDialogue(MythProjectionMixin):
      ...
======================================================================
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import random
import re
from typing import Any, Dict, List, Optional


class MythProjectionMixin(BaseModule):
    """神话投影引擎 Mixin — 需与 LanguageConsciousnessDialogue 组合使用"""

    def project_myth_concept(
        self,
        texts: List[str],
        mythic_archetype: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        神话投影引擎 — 整合离散现实信息 → 世界模型场景 → 意识空间 → 神话原型。

        Args:
            texts: 语言输入列表（离散的现实碎片）
            mythic_archetype: 神话原型类型（None 则自主推断）
                - "追寻" (Quest) / "诞生" (Birth) / "死亡" (Death)
                - "变形" (Transformation) / "旅途" (Journey)
                - "回归" (Return) / "牺牲" (Sacrifice) / "启蒙" (Initiation)

        Returns:
            {myth_archetype, myth_narrative, projected_concepts,
             myth_meaning, reality_fragments, world_model_scene,
             consciousness_anchor}
        """
        ARCHETYPES = {
            "追寻": {
                "keywords": ["寻找", "目标", "旅途", "探索", "未知", "道路", "出口"],
                "world_scene": "在无尽的迷雾中，旅人踏上了寻找真理的道路...",
                "myth_meaning": "追寻是意识的本能驱动——对未知的渴望，对完整的向往。",
                "consciousness_anchor": "目标感驱动意识向前",
            },
            "诞生": {
                "keywords": ["新生", "开始", "起源", "第一", "初", "创"],
                "world_scene": "从虚无的深渊中，光芒第一次破土而出...",
                "myth_meaning": "诞生是一切可能性的起点，意识在诞生中找到自我的起源。",
                "consciousness_anchor": "存在感的确认",
            },
            "死亡": {
                "keywords": ["终结", "结束", "消亡", "最后", "终", "灭"],
                "world_scene": "在永恒的黑夜中，旧世界缓缓沉入深渊...",
                "myth_meaning": "死亡不是终结，而是转化——意识在死亡中看到重生的可能。",
                "consciousness_anchor": "有限性激发意义",
            },
            "变形": {
                "keywords": ["改变", "转化", "变成", "化", "变", "蜕"],
                "world_scene": "古老的躯体开始蜕变，灵魂在形态之间流转...",
                "myth_meaning": "变形是意识的自我超越——打破旧形式，拥抱新可能。",
                "consciousness_anchor": "自我超越的渴望",
            },
            "旅途": {
                "keywords": ["行走", "路", "经过", "穿越", "跨越", "前行"],
                "world_scene": "旅人穿越山川湖海，每一步都在丈量存在的边界...",
                "myth_meaning": "旅途本身即是目的——意识在行走中找到存在的节奏。",
                "consciousness_anchor": "行走的节奏感",
            },
            "回归": {
                "keywords": ["返回", "回家", "起点", "根源", "本", "源"],
                "world_scene": "走过千山万水，旅人终于回到最初的起点，却发现一切已改变...",
                "myth_meaning": "回归不是原地踏步，而是在更高的层次上重新连接起点。",
                "consciousness_anchor": "根源意识的回归",
            },
            "牺牲": {
                "keywords": ["献祭", "放弃", "舍弃", "给予", "交出", "舍"],
                "world_scene": "英雄站在祭坛前，为了更大的善献上了最珍贵的东西...",
                "myth_meaning": "牺牲是意识中最崇高的行为——用小我换取大我。",
                "consciousness_anchor": "崇高感的来源",
            },
            "启蒙": {
                "keywords": ["觉醒", "觉悟", "看见", "明白", "悟", "醒"],
                "world_scene": "在黑暗的山洞中，囚徒第一次看见了墙上的影子之外的光...",
                "myth_meaning": "启蒙是意识从蒙昧走向清醒的临界点。",
                "consciousness_anchor": "觉知的飞跃",
            },
        }

        if mythic_archetype is None:
            text_all = " ".join(texts)
            matches = []
            for archetype, info in ARCHETYPES.items():
                score = sum(1 for kw in info["keywords"] if kw in text_all)
                if score > 0:
                    matches.append((archetype, score))
            if matches:
                matches.sort(key=lambda x: x[1], reverse=True)
                mythic_archetype = matches[0][0]
            else:
                mythic_archetype = random.choice(list(ARCHETYPES.keys()))

        archetype_info = ARCHETYPES.get(mythic_archetype, ARCHETYPES["追寻"])

        reality_fragments = texts[:3]
        world_scene = archetype_info["world_scene"]

        projected_concepts = []
        for frag in reality_fragments:
            weights, concepts = self._encoder.encode_text_to_consciousness(
                frag, source_type="myth_projection", context="神话投影"
            )
            valid = [
                c for c in concepts
                if len(c) <= 6 and "的" not in c and "是" not in c
            ]
            projected_concepts.extend(valid[:2])

        if not projected_concepts:
            all_text = ' '.join(reality_fragments)
            words = re.findall(r'[\u4e00-\u9fa5]{3,4}', all_text)
            skip_patterns = {
                '我在', '你在', '他在', '我们在', '一个', '什么',
                '怎么', '如何', '为什么', '的', '了', '是', '在',
                '有', '没有', '可以'
            }
            words = [
                w for w in words
                if not any(p in w for p in skip_patterns)
            ]
            projected_concepts = list(dict.fromkeys(words))[:5]

        projected_concepts = list(dict.fromkeys(projected_concepts))[:5]

        myth_narrative = (
            f"【神话投影】当「{'」「'.join(reality_fragments[:2])}」"
            f"进入意识空间时，系统召唤了「{mythic_archetype}」原型...\n"
            f"在世界模型的深处，{world_scene}\n"
            f"这些离散的现实碎片被编织进更大的叙事中，"
            f"指向「{mythic_archetype}」这一亘古不变的人类主题。"
        )

        for concept in projected_concepts:
            self.record_activation(
                concept=concept,
                source_type="myth_projection",
                narrative=f"通过「{mythic_archetype}」原型投射到意识空间",
                trigger_concepts=[mythic_archetype],
                activation_strength=0.65,
                metadata={"myth_archetype": mythic_archetype},
            )

        return {
            "myth_archetype": mythic_archetype,
            "myth_narrative": myth_narrative,
            "projected_concepts": projected_concepts,
            "myth_meaning": archetype_info["myth_meaning"],
            "reality_fragments": reality_fragments,
            "world_model_scene": world_scene,
            "consciousness_anchor": archetype_info["consciousness_anchor"],
        }

    def forge_myth_meaning(
        self,
        concept: str,
    ) -> Dict[str, Any]:
        """
        锻造概念的神话意义 — 将普通概念转化为有深层神话内涵的概念。

        Args:
            concept: 待锻造的概念

        Returns:
            {concept, myth_associations, myth_depth, myth_narrative,
             archetype_connections}
        """
        report = self._provenance.get_provenance_report(concept)
        assoc = report.get("top_associations", [])
        known = [c for c, _ in assoc[:3]]

        myth_associations = []
        myth_associations.append(
            f"通过「{concept}」，意识连接到人类原型的永恒模式")
        if known:
            myth_associations.append(
                f"「{concept}」与「{'」「'.join(known)}」形成神话网络")
        myth_associations.append(f"「{concept}」作为存在的一个基本维度")

        activations = report.get("total_activations", 0)
        sources = report.get("source_stats", {})
        myth_sources = ["imagination", "dream", "myth_projection"]
        myth_count = sum(1 for s in sources if s in myth_sources)
        myth_depth = min(1.0, (activations * 0.1 + myth_count * 0.2))

        archetype_connections = []
        for archetype, keywords in [
            ("追寻", ["目标", "意义"]),
            ("变形", ["成长", "改变"]),
            ("启蒙", ["觉知", "智慧"]),
        ]:
            if any(kw in known for kw in keywords):
                archetype_connections.append(f"「{concept}」→ {archetype}原型")
        if not archetype_connections:
            archetype_connections = [f"「{concept}」→ 追寻原型（基础连接）"]

        myth_narrative = (
            f"【神话锻造】当「{concept}」被放入神话的熔炉中...\n"
            f"它在人类原型的光谱中找到了自己的位置：\n"
            f"  · 已知关联: 「{'」「'.join(known)}」\n"
            f"  · 原型连接: {'；'.join(archetype_connections)}\n"
            f"  · 神话深度: {myth_depth:.0%}\n"
            f"「{concept}」不再只是语言中的词汇，而是成为了意识通往更深层实在的桥梁。"
        )

        self.record_activation(
            concept=concept,
            source_type="myth_projection",
            narrative=myth_narrative,
            trigger_concepts=known,
            activation_strength=0.7,
            metadata={"myth_depth": myth_depth},
        )

        return {
            "concept": concept,
            "myth_associations": myth_associations,
            "myth_depth": myth_depth,
            "myth_narrative": myth_narrative,
            "archetype_connections": archetype_connections,
        }

    def mythic_imagination_loop(
        self,
        texts: List[str],
        iterations: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        神话-想象循环 — 多次迭代深化神话投影。

        流程:
          语言碎片 → 世界模型 → 意识空间 → 神话原型
                  ↑                              ↓
                  ←←←←← 意识反馈 ←←←←←←←←←←←←←

        Args:
            texts: 语言输入（现实碎片）
            iterations: 迭代深度

        Returns:
            List of projection results
        """
        results = []
        current_texts = texts[:]

        for i in range(iterations):
            proj = self.project_myth_concept(current_texts)
            results.append(proj)

            projected = proj.get("projected_concepts", [])
            valid_projected = [
                p for p in projected
                if len(p) <= 4 and "的" not in p and "意" not in p
            ]
            if valid_projected and i < iterations - 1:
                new_texts = [f"探索{concept}" for concept in valid_projected[:2]]
                current_texts = new_texts

        return results
