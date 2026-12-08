# -*- coding: utf-8 -*-
"""
======================================================================
LanguageConsciousnessDialogue — 语言-意识对话系统

完整的"系统说出自己想法"的接口。组合了概念溯源、双向编码、对齐训练、
好奇探索和神话投影等能力。

用法:
    dialogue = LanguageConsciousnessDialogue()
    dialogue.record_activation("苹果", "video_learning",
        narrative="我的注意力集中在「苹果」和「红色」上...")
    report = dialogue.query_why_think("苹果")
    print(report["why_think_about_it"])
    # 神话投影
    proj = dialogue.project_myth_concept(["探索未知", "行走在路上"])
======================================================================
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from common.L4_0_engines.cognitive.language.consciousness.language.consciousness.provenance import (
    ConceptProvenanceTracker,
)
from common.L4_0_engines.cognitive.language.consciousness.language.consciousness.encoder import (
    AlignmentSample,
    BidirectionalAlignmentTrainer,
    LanguageConsciousnessEncoder,
)
from common.L4_0_engines.cognitive.language.consciousness.language.consciousness.myth import (
    MythProjectionMixin,
)


class LanguageConsciousnessDialogue(MythProjectionMixin):
    """
    语言-意识对话系统 — 完整的"系统说出自己想法"的接口。

    能力:
      - record_activation: 记录概念激活事件
      - think_about: 让系统思考文本
      - query_why_think: 查询溯源信息
      - train_alignment: 运行对齐训练
      - describe_concept: 描述概念完整信息
      - autonomous_exploration: 自主好奇心探索
      - get_curiosity_state: 获取好奇心状态
      - project_myth_concept: 神话投影 (来自 MythProjectionMixin)
      - forge_myth_meaning: 锻造神话意义 (来自 MythProjectionMixin)
      - mythic_imagination_loop: 神话-想象循环 (来自 MythProjectionMixin)
    """

    def __init__(self):
        self._provenance = ConceptProvenanceTracker()
        self._encoder = LanguageConsciousnessEncoder(
            provenance_tracker=self._provenance)
        self._trainer = BidirectionalAlignmentTrainer(self._encoder)

    def record_activation(
        self,
        concept: str,
        source_type: str,
        narrative: str = "",
        trigger_concepts: Optional[List[str]] = None,
        activation_strength: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._provenance.record_activation(
            concept=concept,
            source_type=source_type,
            context="",
            trigger_concepts=trigger_concepts or [],
            activation_strength=activation_strength,
            narrative=narrative,
            metadata=metadata,
        )

    def think_about(self, text: str, source_type: str = "reasoning") -> str:
        """让系统思考一段文本: 语言 → 意识态 → 叙事反馈"""
        weights, concepts = self._encoder.encode_text_to_consciousness(
            text, source_type=source_type, context="用户思考"
        )
        narrative = self._encoder.encode_hilbert_to_narrative(
            weights, source=source_type
        )
        return narrative

    def query_why_think(self, concept: str) -> Dict[str, Any]:
        """查询为什么想到某个概念"""
        return self._provenance.get_provenance_report(concept)

    def train_alignment(self, samples: List[AlignmentSample]) -> Dict[str, Any]:
        """运行对齐训练"""
        return self._trainer.run_training_epoch(samples)

    def describe_concept(self, concept: str) -> str:
        """描述一个概念的完整信息"""
        report = self._provenance.get_provenance_report(concept)
        lines = []
        lines.append(f"═══ 「{concept}」概念溯源报告 ═══")
        lines.append(f"总激活次数: {report['total_activations']}")
        lines.append(f"首次出现: {report['first_seen']}")
        lines.append(f"主要来源: {report['dominant_source']}")
        lines.append("")
        lines.append("【为什么想到它】")
        lines.append(report["why_think_about_it"])
        lines.append("")
        lines.append("【它代表什么（多维意义）】")
        for rep in report.get("what_does_it_represent", []):
            lines.append(f"  · {rep['dimension']}维度: {rep['description']}")
            lines.append(f"    证据: {rep['evidence']}")
        if not report.get("what_does_it_represent"):
            lines.append("  (暂无多维意义数据)")
        lines.append("")
        lines.append("【历史意义评分】")
        for k, v in report.get("historical_significance", {}).items():
            lines.append(f"  {k}: {v}")
        lines.append("")
        lines.append("【演化叙事】")
        lines.append(report.get("evolution_narrative", "(无)"))
        lines.append("")
        lines.append("【关联概念 TOP5】")
        for concept_id, count in report.get("top_associations", [])[:5]:
            lines.append(f"  · {concept_id} (共现 {count} 次)")
        return "\n".join(lines)

    def autonomous_exploration(
        self,
        focus_concept: Optional[str] = None,
        depth: int = 3,
        mode: str = "curiosity",
    ) -> Dict[str, Any]:
        """
        自主探索引擎 — 系统的"好奇心"驱动探索。

        Args:
            focus_concept: 聚焦概念，None 则基于当前状态自主选择
            depth: 探索深度（递归层数）
            mode: "curiosity" / "intention" / "association"

        Returns:
            {exploration_goal, questions, target_concepts,
             exploration_narrative, novelty_score}
        """
        if focus_concept is None:
            all_concepts = self._provenance.get_all_concepts()
            candidates = []
            for concept in all_concepts:
                report = self._provenance.get_provenance_report(concept)
                activations = report.get("total_activations", 0)
                assoc = report.get("top_associations", [])
                assoc_count = len(assoc)
                if activations <= 2 and assoc_count >= 1:
                    candidates.append(
                        (concept, assoc_count / (activations + 0.5)))
            if candidates:
                candidates.sort(key=lambda x: x[1], reverse=True)
                focus_concept = candidates[0][0]

        if focus_concept is None:
            return {
                "exploration_goal": "系统尚未建立概念网络，需要先积累感知数据",
                "questions": [
                    "我的第一个感知是什么？",
                    "我最初注意到的对象是什么？"
                ],
                "target_concepts": [],
                "exploration_narrative": (
                    "系统处于初始状态，没有足够的概念数据支撑自主探索。"
                    "需要先通过感知、学习或想象建立基础概念网络。"
                ),
                "novelty_score": 1.0,
            }

        report = self._provenance.get_provenance_report(focus_concept)
        assoc = report.get("top_associations", [])
        known_concepts = [c for c, _ in assoc[:5]]
        known_concepts.append(focus_concept)

        all_concepts = set(self._provenance.get_all_concepts())
        unknown_concepts = [c for c in all_concepts if c not in known_concepts]
        novelty = len(unknown_concepts) / (len(all_concepts) + 1)

        questions = []
        exploration_narrative = ""

        if mode == "curiosity":
            exploration_goal = f"对「{focus_concept}及其未知关联」的探索"
            questions = [
                f"「{focus_concept}」的本质是什么？",
                f"「{focus_concept}」和「{unknown_concepts[0] if unknown_concepts else '未知领域'}」有什么潜在联系？",
                f"如果「{focus_concept}」不存在，世界会有什么不同？",
                f"「{focus_concept}」让我想起了什么？",
            ]
            exploration_narrative = (
                f"[自主探索] 系统对「{focus_concept}」产生了好奇心。"
                f"已知它与 {known_concepts} 有关联，"
                f"但还有 {len(unknown_concepts)} 个未知概念等待探索。"
                f"探索欲望驱动系统向未知领域进发..."
            )

        elif mode == "intention":
            exploration_goal = f"围绕「{focus_concept}」的意向性深挖"
            questions = [
                f"我为什么需要「{focus_concept}」？",
                f"「{focus_concept}」如何帮助我实现目标？",
                f"「{focus_concept}」的代价和收益是什么？",
                f"我对「{focus_concept}」的真实感受是什么？",
            ]
            exploration_narrative = (
                f"[自主探索] 系统围绕「{focus_concept}」进行意向性思考。"
                f"这是一种目标导向的探索，质疑「{focus_concept}」的意义和价值..."
            )

        elif mode == "association":
            exploration_goal = f"从「{focus_concept}」出发的关联扩散"
            if unknown_concepts:
                next_expand = unknown_concepts[0]
                questions = [
                    f"「{focus_concept}」和「{next_expand}」之间是否存在桥梁概念？",
                    f"通过「{next_expand}」能到达哪些新领域？",
                    f"有没有被忽略的「{focus_concept}」←→「{next_expand}」联系？",
                ]
                exploration_narrative = (
                    f"[自主探索] 系统从「{focus_concept}」出发，"
                    f"向「{next_expand}」方向扩散。"
                    f"通过关联扩散，系统试图构建更完整的概念图谱..."
                )
            else:
                questions = [
                    f"「{focus_concept}」是否还有未被发现的自我关联？"
                ]
                exploration_narrative = (
                    f"[自主探索] 「{focus_concept}」的关联网络已较完整，"
                    f"探索进入自指循环..."
                )

        self.record_activation(
            concept=focus_concept,
            source_type="autonomous_exploration",
            narrative=exploration_narrative,
            trigger_concepts=known_concepts,
            activation_strength=0.6 + novelty * 0.3,
            metadata={"mode": mode, "depth": depth, "novelty": novelty},
        )

        return {
            "exploration_goal": exploration_goal,
            "questions": questions,
            "target_concepts": known_concepts + unknown_concepts[:3],
            "exploration_narrative": exploration_narrative,
            "novelty_score": novelty,
            "focus_concept": focus_concept,
        }

    def get_curiosity_state(self) -> Dict[str, Any]:
        """
        获取系统当前的好奇心状态。

        Returns:
            {total_concepts, total_explorations, curiosity_level,
             underexplored_concepts, exploration_modes}
        """
        stats = self._provenance.get_statistics()
        all_concepts = self._provenance.get_all_concepts()

        underexplored = []
        for concept in all_concepts:
            report = self._provenance.get_provenance_report(concept)
            activations = report.get("total_activations", 0)
            novelty = 1.0 / (activations + 1.0)
            if activations <= 3:
                underexplored.append((concept, novelty))

        underexplored.sort(key=lambda x: x[1], reverse=True)

        curiosity = min(
            1.0, len(underexplored) / (len(all_concepts) + 1) * 1.5)

        return {
            "total_concepts": len(all_concepts),
            "total_explorations": stats.get("total_events", 0),
            "curiosity_level": curiosity,
            "underexplored_concepts": underexplored[:10],
            "exploration_modes": ["curiosity", "intention", "association"],
        }
