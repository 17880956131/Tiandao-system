# -*- coding: utf-8 -*-
import time
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, field
from enum import Enum
import logging

from common.L3_0_base import BaseModule


class ConfidenceLevel(Enum):
    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class TimeExpression(Enum):
    VERY_RECENT = "very_recent"
    RECENT = "recent"
    MODERATE = "moderate"
    OLD = "old"
    VERY_OLD = "very_old"
    UNKNOWN = "unknown"


class ResponseTone(Enum):
    CONFIDENT = "confident"
    CAUTIOUS = "cautious"
    HESITANT = "hesitant"
    EXPLORATORY = "exploratory"
    EDUCATIONAL = "educational"
    CONCISE = "concise"


@dataclass
class CitationRef:
    source_url: str = ""
    pub_time: float = 0.0
    know_time: float = 0.0
    confidence: float = 0.5
    event_id: str = ""
    evidence_text: str = ""


@dataclass
class ComposedResponse:
    main_text: str
    metacognitive_notes: List[str] = field(default_factory=list)
    time_notes: List[str] = field(default_factory=list)
    citations: List[CitationRef] = field(default_factory=list)
    related_slices: List[str] = field(default_factory=list)
    tone: ResponseTone = ResponseTone.CONFIDENT
    confidence_level: ConfidenceLevel = ConfidenceLevel.MEDIUM
    needs_update: bool = False
    introspection_hint: str = ""
    full_structured: Dict[str, Any] = field(default_factory=dict)


class ResponseComposer(BaseModule):
    """
    响应编排器 — 将认知状态转化为带元认知标记的自然语言

    输出结构：
    ┌──────────────────────────────────────────┐
    │  [元认知标记]  （确定程度、语气）          │
    │  [时间限定]    （"截至2024年..."）         │
    │  [主体内容]    （知识图谱三元组 → 自然语言） │
    │  [历史参考]    （"你上次提到..."）          │
    │  [来源引用]    （URL、时间、置信度）         │
    │  [自省提示]    （"这个知识已过时，建议更新"） │
    └──────────────────────────────────────────┘
    """

    def __init__(self):
        super().__init__(name='ResponseComposer')
        self._predicate_grammar = self._build_predicate_grammar()

    @staticmethod
    def _build_predicate_grammar() -> Dict[str, str]:
        return {
            "is": "{subj}是一种{obj}",
            "IsA": "{subj}是一种{obj}",
            "属于": "{subj}属于{obj}的范畴",
            "首都": "{subj}的首都是{obj}",
            "capital": "{subj}的首都是{obj}",
            "位于": "{subj}位于{obj}",
            "located_in": "{subj}位于{obj}",
            "人口": "{subj}的人口约为{obj}",
            "population": "{subj}的人口约为{obj}",
            "面积": "{subj}的面积约为{obj}",
            "area": "{subj}的面积约为{obj}",
            "颜色": "{subj}的颜色是{obj}",
            "color": "{subj}的颜色是{obj}",
            "味道": "{subj}的味道是{obj}",
            "taste": "{subj}的味道是{obj}",
            "形状": "{subj}的形状呈{obj}形",
            "shape": "{subj}的形状呈{obj}形",
            "大小": "{subj}的大小约为{obj}",
            "size": "{subj}的大小约为{obj}",
            "重量": "{subj}的重量约为{obj}",
            "高度": "{subj}的高度约为{obj}",
            "深度": "{subj}的深度约为{obj}",
            "速度": "{subj}的速度约为{obj}",
            "温度": "{subj}的温度约为{obj}",
            "价格": "{subj}的价格约为{obj}",
            "年龄": "{subj}的年龄约为{obj}",
            "语言": "{subj}的官方语言是{obj}",
            "language": "{subj}的官方语言是{obj}",
            "货币": "{subj}的货币是{obj}",
            "currency": "{subj}的货币是{obj}",
            "has": "{subj}具有{obj}",
            "拥有": "{subj}拥有{obj}",
            "包含": "{subj}包含{obj}",
            "contains": "{subj}包含{obj}",
            "related_to": "{subj}与{obj}密切相关",
            "关联": "{subj}与{obj}相关联",
            "similar_to": "{subj}与{obj}相似",
            "相反": "{subj}与{obj}相反",
            "依赖": "{subj}依赖于{obj}",
            "影响": "{subj}会影响{obj}",
            "导致": "{subj}会导致{obj}",
            "cause": "{subj}是{obj}的原因",
            "组成": "{subj}由{obj}组成",
            "用途": "{subj}的用途是{obj}",
            "功能": "{subj}的功能是{obj}",
            "特点": "{subj}的特点是{obj}",
            "定义": "{subj}的定义是{obj}",
            "属性": "{subj}的{obj}",
            "发现于": "{subj}发现于{obj}",
            "发明": "{subj}由{obj}发明",
            "作者": "{subj}的作者是{obj}",
            "出版": "{subj}出版于{obj}年",
            "发生": "{subj}发生在{obj}",
            "出现": "{subj}出现在{obj}",
            "开始": "{subj}开始于{obj}",
            "结束": "{subj}结束于{obj}",
            "创建": "{subj}创建于{obj}",
            "来自": "{subj}来自{obj}",
            "国籍": "{subj}的国籍是{obj}",
            "职业": "{subj}的职业是{obj}",
            "作品": "{subj}的代表作品是{obj}",
            "配偶": "{subj}的配偶是{obj}",
            "父母": "{subj}的父母是{obj}",
            "子类": "{subj}是{obj}的子类",
            "实例": "{subj}是{obj}的一个实例",
            "部分": "{subj}是{obj}的一部分",
            "材料": "{subj}的材料是{obj}",
            "地点": "{subj}位于{obj}",
            "时间": "{subj}的时间是{obj}",
            "数量": "{subj}的数量为{obj}",
            "频率": "{subj}的频率为{obj}",
            "百分比": "{subj}占比{obj}",
            "排名": "{subj}排名第{obj}位",
            "隶属于": "{subj}隶属于{obj}",
            "管辖": "{subj}由{obj}管辖",
            "象征": "{subj}象征{obj}",
            "代表": "{subj}代表{obj}",
            "意义": "{subj}的意义是{obj}",
            "起源": "{subj}起源于{obj}",
            "演变": "{subj}由{obj}演变而来",
            "文化": "{subj}的文化特征为{obj}",
            "宗教": "{subj}的宗教信仰为{obj}",
            "季节": "{subj}发生在{obj}季",
            "气候": "{subj}的气候为{obj}",
            "生态": "{subj}的生态环境为{obj}",
            "分类": "{subj}的分类为{obj}",
            "领域": "{subj}属于{obj}领域",
            "学科": "{subj}属于{obj}学科",
            "方法": "{subj}的方法是{obj}",
            "理论": "{subj}的理论基础是{obj}",
            "应用": "{subj}的应用领域包括{obj}",
            "优势": "{subj}的优势在于{obj}",
            "劣势": "{subj}的劣势在于{obj}",
            "风险": "{subj}的风险为{obj}",
            "收益": "{subj}的收益为{obj}",
            "成本": "{subj}的成本为{obj}",
            "效率": "{subj}的效率为{obj}",
            "质量": "{subj}的质量为{obj}",
            "可靠性": "{subj}的可靠性为{obj}",
            "满意度": "{subj}的满意度为{obj}",
            "占比": "{subj}占{obj}",
            "增长率": "{subj}的增长率为{obj}",
            "排名": "{subj}排名{obj}",
        }

    def compose(
        self,
        facts: List[Dict[str, Any]],
        cognitive_state: Optional[Dict[str, Any]] = None,
        time_context: Optional[Dict[str, Any]] = None,
        related_experiences: Optional[List[Dict[str, Any]]] = None,
        user_query: str = "",
    ) -> ComposedResponse:
        state = cognitive_state or {}
        tctx = time_context or {}
        experiences = related_experiences or []

        energy = state.get("energy", 0.7)
        avg_confidence = self._average_confidence(facts)
        tone = self._determine_tone(energy, avg_confidence, facts)
        conf_level = self._determine_confidence_level(avg_confidence, facts)

        meta = self._build_metacognitive_notes(state, conf_level, tone)
        time_notes = self._build_time_notes(facts, tctx)
        main = self._build_main_text(facts, state, tctx, user_query)
        history = self._build_history_references(experiences)
        citations = self._extract_citations(facts)
        needs_update = self._check_needs_update(facts, tctx)
        hints = self._build_introspection_hints(facts, needs_update, conf_level)

        full_body_parts = meta + [main]
        if time_notes:
            full_body_parts.extend(time_notes)
        if history:
            full_body_parts.append(history)
        if hints:
            full_body_parts.append(hints)

        return ComposedResponse(
            main_text=main,
            metacognitive_notes=meta,
            time_notes=time_notes,
            citations=citations,
            related_slices=[e.get("slice_id", "") for e in experiences],
            tone=tone,
            confidence_level=conf_level,
            needs_update=needs_update,
            introspection_hint=hints,
            full_structured={
                "body": "\n".join(full_body_parts),
                "meta": {
                    "tone": tone.value,
                    "confidence": conf_level.value,
                    "energy": energy,
                    "needs_update": needs_update,
                },
                "facts": facts,
                "time_context": tctx,
                "citations": [{"url": c.source_url, "confidence": c.confidence} for c in citations],
                "experiences_referenced": len(experiences),
            },
        )

    def compose_fact_response(
        self,
        subject: str,
        predicate: str,
        value: str,
        confidence: float = 0.5,
        know_time: float = 0.0,
        pub_time: float = 0.0,
        source_url: str = "",
        energy: float = 0.7,
    ) -> Dict[str, Any]:
        facts = [{
            "subj": subject, "pred": predicate, "obj": value,
            "conf": confidence, "know_time": know_time, "pub_time": pub_time,
            "url": source_url,
        }]
        response = self.compose(
            facts=facts,
            cognitive_state={"energy": energy},
        )
        return response.full_structured

    def compose_uncertain_response(
        self,
        topic: str,
        reason: str = "knowledge_gap",
        alternatives: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        meta = [f"我不太确定关于「{topic}」的准确信息。"]
        if reason == "knowledge_gap":
            meta.append("我目前的知识库中没有相关的确切数据。")
        elif reason == "stale_knowledge":
            meta.append("我掌握的信息可能已经过时。")
        elif reason == "low_confidence":
            meta.append("信息来源可信度较低。")

        body = f"关于「{topic}」，我暂时无法给出确切的答案。"

        if alternatives:
            alt_text = "，".join(alternatives[:3])
            body += f" 可能的线索包括：{alt_text}。"

        body += " 如果你需要，我可以联网查询更准确的信息。"

        return {
            "body": "\n".join(meta + [body]),
            "meta": {
                "tone": ResponseTone.CAUTIOUS.value,
                "confidence": ConfidenceLevel.LOW.value,
                "needs_update": reason in ("stale_knowledge", "low_confidence"),
                "suggest_web_query": True,
            },
            "uncertainty_reason": reason,
        }

    def compose_evolution_response(
        self,
        concept: str,
        before_summary: str,
        after_summary: str,
        time_delta_days: float = 0.0,
    ) -> Dict[str, Any]:
        delta_text = f"{time_delta_days:.0f}天前" if time_delta_days > 0 else "之前"

        body = (
            f"关于「{concept}」，我的认知在{delta_text}有所演变。"
            f"\n• **{delta_text}**：{before_summary}"
            f"\n• **现在**：{after_summary}"
        )

        return {
            "body": body,
            "meta": {
                "tone": ResponseTone.EDUCATIONAL.value,
                "confidence": ConfidenceLevel.MEDIUM.value,
                "evolution_concept": concept,
                "time_delta_days": time_delta_days,
            },
        }

    def _average_confidence(self, facts: List[Dict[str, Any]]) -> float:
        confs = [f.get("conf", 0.5) for f in facts]
        return sum(confs) / max(len(confs), 1) if confs else 0.5

    def _determine_tone(
        self, energy: float, avg_confidence: float, facts: List[Dict[str, Any]]
    ) -> ResponseTone:
        if len(facts) == 0:
            return ResponseTone.HESITANT
        if avg_confidence > 0.8 and energy > 0.6:
            return ResponseTone.CONFIDENT
        if avg_confidence < 0.4:
            return ResponseTone.HESITANT
        if energy < 0.3:
            return ResponseTone.CONCISE
        if avg_confidence < 0.6:
            return ResponseTone.CAUTIOUS
        return ResponseTone.CONFIDENT

    def _determine_confidence_level(
        self, avg_confidence: float, facts: List[Dict[str, Any]]
    ) -> ConfidenceLevel:
        if not facts:
            return ConfidenceLevel.VERY_LOW
        n = len(facts)
        high_conf = sum(1 for f in facts if f.get("conf", 0) > 0.7)
        if n >= 3 and high_conf >= n * 0.7:
            return ConfidenceLevel.HIGH
        if avg_confidence > 0.8:
            return ConfidenceLevel.VERY_HIGH
        if avg_confidence > 0.6:
            return ConfidenceLevel.MEDIUM
        if avg_confidence > 0.3:
            return ConfidenceLevel.LOW
        return ConfidenceLevel.VERY_LOW

    def _build_metacognitive_notes(
        self,
        state: Dict[str, Any],
        conf_level: ConfidenceLevel,
        tone: ResponseTone,
    ) -> List[str]:
        notes = []

        if conf_level == ConfidenceLevel.VERY_HIGH:
            pass
        elif conf_level == ConfidenceLevel.HIGH:
            pass
        elif conf_level == ConfidenceLevel.MEDIUM:
            notes.append("（中等确定度）")
        elif conf_level == ConfidenceLevel.LOW:
            notes.append("（不太确定）")
        else:
            notes.append("（非常不确定，建议验证）")

        if state.get("active_learning_triggered", False):
            notes.append("（我触发了主动学习，正在补充相关知识）")

        if state.get("adaptation_signal", 0) > 0.5:
            notes.append("（我正在调整学习策略以适应新信息）")

        return notes

    def _build_time_notes(
        self,
        facts: List[Dict[str, Any]],
        tctx: Dict[str, Any],
    ) -> List[str]:
        notes = []
        now = time.time()

        pub_times = [f.get("pub_time", 0) for f in facts if f.get("pub_time", 0) > 0]
        know_times = [f.get("know_time", 0) for f in facts if f.get("know_time", 0) > 0]

        if pub_times:
            latest_pub = max(pub_times)
            age_days = (now - latest_pub) / 86400 if latest_pub else 0
            if age_days < 1:
                pass
            elif age_days < 7:
                notes.append(f"（数据发布于{age_days:.0f}天前）")
            elif age_days < 90:
                notes.append(f"（数据发布于{age_days/30:.1f}个月前）")
            else:
                notes.append(f"数据发布于{age_days/365:.0f}年前，可能已过时")

        if know_times:
            latest_know = max(know_times)
            age_days = (now - latest_know) / 86400 if latest_know else 0
            if age_days > 90 and not pub_times:
                notes.append(f"（相关知识最早收录于{age_days/30:.0f}个月前）")

        return notes

    def _build_main_text(
        self,
        facts: List[Dict[str, Any]],
        state: Dict[str, Any],
        tctx: Dict[str, Any],
        user_query: str,
    ) -> str:
        if not facts:
            return f"关于「{user_query[:50]}」，我没有找到相关信息。"

        lines = []
        for fact in facts[:8]:
            subj = fact.get("subj", "")
            pred = fact.get("pred", "")
            obj = fact.get("obj", "")

            template = self._predicate_grammar.get(pred)
            if template:
                lines.append("• " + template.format(subj=subj, obj=obj))
            elif pred in ("属性", "attribute"):
                lines.append(f"• {subj}的{pred}")
            else:
                lines.append(f"• {subj} — {pred} —> {obj}")

        return "\n".join(lines) if lines else f"关于「{user_query[:50]}」，我获得了相关信息但暂时无法完整表述。"

    def format_inference_result(self, inference_result: Any) -> str:
        if inference_result is None:
            return ""

        parts = [inference_result.conclusion]

        if hasattr(inference_result, 'supporting_facts') and inference_result.supporting_facts:
            supporting = []
            for fact in inference_result.supporting_facts[:3]:
                if isinstance(fact, dict) and "entity" in fact:
                    attrs = fact.get("attributes", {})
                    if attrs:
                        attr_text = "、".join(
                            self._predicate_grammar.get(k, f"{k}:{v}").format(subj=fact['entity'], obj=v)
                            for k, v in list(attrs.items())[:3]
                        )
                        supporting.append(attr_text)
            if supporting:
                parts.append("支持依据：" + "；".join(supporting))

        if hasattr(inference_result, 'confidence'):
            conf = inference_result.confidence
            if conf < 0.4:
                parts.append("（以上推理置信度较低，建议核实）")
            elif conf < 0.6:
                parts.append("（以上推理供参考）")

        return "\n".join(parts)

    def _build_history_references(
        self, experiences: List[Dict[str, Any]]
    ) -> str:
        if not experiences:
            return ""

        parts = []
        for exp in experiences[:3]:
            label = exp.get("label", exp.get("summary", ""))
            if label:
                parts.append(f"• 参考历史：{label}")

        if parts:
            return "\n".join(parts)
        return ""

    def _extract_citations(self, facts: List[Dict[str, Any]]) -> List[CitationRef]:
        refs = []
        seen = set()
        for f in facts:
            url = f.get("url", "")
            if url and url not in seen:
                seen.add(url)
                refs.append(CitationRef(
                    source_url=url,
                    pub_time=f.get("pub_time", 0),
                    know_time=f.get("know_time", 0),
                    confidence=f.get("conf", 0.5),
                    event_id=f.get("event_id", ""),
                    evidence_text=f.get("evidence", "")[:200],
                ))
        return refs

    def _check_needs_update(
        self, facts: List[Dict[str, Any]], tctx: Dict[str, Any]
    ) -> bool:
        now = time.time()
        for f in facts:
            pub = f.get("pub_time", 0)
            know = f.get("know_time", 0)
            age = (now - max(pub, know)) / 86400
            if age > 30 and f.get("conf", 0) < 0.7:
                return True
        if tctx.get("validity") in ("stale", "outdated"):
            return True
        return False

    def _build_introspection_hints(
        self,
        facts: List[Dict[str, Any]],
        needs_update: bool,
        conf_level: ConfidenceLevel,
    ) -> str:
        hints = []
        if needs_update:
            hints.append("如果需要最新数据，我可以联网查询。")
        if conf_level in (ConfidenceLevel.LOW, ConfidenceLevel.VERY_LOW):
            hints.append("我建议从更多来源交叉验证这些信息。")
        if conf_level == ConfidenceLevel.VERY_LOW and not needs_update:
            hints.append("这些知识可能需要更新或纠正。")
        return "。".join(hints) + "。" if hints else ""


__all__ = [
    "ConfidenceLevel",
    "ResponseTone",
    "CitationRef",
    "ComposedResponse",
    "ResponseComposer",
]
