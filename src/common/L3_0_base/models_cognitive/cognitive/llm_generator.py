# -*- coding: utf-8 -*-
import time
import logging
from typing import Dict, Optional, Any, List

from common.L3_0_base import BaseModule

from ..response_composer import (
    ResponseComposer, ComposedResponse, ConfidenceLevel,
)
from ..llama.engine import LlamaCppEngine


class CognitivePromptBuilder:
    """
    认知提示构建器 — 将内部认知状态转化为 LLM prompt

    五段式 prompt 结构:
    ┌─────────────────────────────────────────────┐
    │ [系统指令]   你是谁，你的回答规范              │
    │ [认知状态]   当前能量/确定度/成熟度/惯性      │
    │ [知识事实]   从知识图谱检索到的三元组          │
    │ [时间坐标]   T_know / T_pub / T_learn        │
    │ [用户问题]   用户原始提问                      │
    │ [输出指令]   "请用自然语言回答，注明来源和置信度" │
    └─────────────────────────────────────────────┘
    """

    @staticmethod
    def build_system_prompt() -> str:
        return (
            "你是一个有认知自知能力的 AI 助手，名为「天道」。\n\n"
            "回答规范：\n"
            "1. 基于下方提供的「知识事实」回答，不编造信息。\n"
            "2. 标注信息的确定程度——如果置信度高就说「我确定」，低就说「不太确定」。\n"
            "3. 标注知识的时效性——如果数据较旧，提示用户「可能已过时」。\n"
            "4. 当多个来源给出不同答案时，列出各来源说法，并说明你倾向哪个。\n"
            "5. 如果你确实不知道，诚实说「我目前没有相关信息」，不要编造。\n"
            "6. 用简洁、自然的中文回答。\n"
        )

    def build(
        self,
        user_query: str,
        kg_facts: List[Dict[str, Any]],
        cognitive_state: Optional[Dict[str, Any]] = None,
        time_context: Optional[Dict[str, Any]] = None,
        source_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        sections = []

        sections.append(self._build_cognitive_section(cognitive_state or {}))
        sections.append(self._build_knowledge_section(kg_facts))

        if time_context:
            sections.append(self._build_time_section(time_context))

        if source_info:
            sections.append(self._build_source_section(source_info))

        sections.append(self._build_query_section(user_query))

        return "\n\n".join(sections)

    def _build_cognitive_section(self, state: Dict[str, Any]) -> str:
        lines = ["## 认知状态"]

        energy = state.get("energy", 0.7)
        energy_desc = "精力充沛" if energy > 0.7 else "状态正常" if energy > 0.4 else "有些疲倦"
        lines.append(f"- 当前精力: {energy_desc} ({energy:.0%})")

        attn = state.get("attention_concepts", [])
        if attn:
            lines.append(f"- 注意力聚焦: {', '.join(attn[:5])}")

        maturity = state.get("maturity_score", 0)
        if maturity > 0:
            lines.append(f"- 知识成熟度: {maturity:.0%}")

        phase = state.get("gradient_phase", "")
        if phase:
            lines.append(f"- 学习阶段: {phase}")

        return "\n".join(lines)

    def _build_knowledge_section(self, facts: List[Dict[str, Any]]) -> str:
        if not facts:
            return "## 知识事实\n（暂无相关知识）"

        lines = ["## 知识事实"]
        for i, fact in enumerate(facts[:10], 1):
            subj = fact.get("subj", fact.get("subject", "?"))
            pred = fact.get("pred", fact.get("predicate", "?"))
            obj = fact.get("obj", fact.get("object", "?"))
            conf = fact.get("conf", fact.get("confidence", 0.5))
            url = fact.get("url", "")
            pub_t = fact.get("pub_time", 0)

            ts_str = ""
            if pub_t > 0:
                age_days = (time.time() - pub_t) / 86400
                if age_days > 365:
                    ts_str = f" [发布于{age_days/365:.0f}年前]"
                elif age_days > 30:
                    ts_str = f" [发布于{age_days/30:.0f}个月前]"

            url_str = f" (来源: {url[:50]})" if url else ""
            lines.append(f"{i}. {subj} {pred} {obj} | 置信度: {conf:.0%}{ts_str}{url_str}")

        return "\n".join(lines)

    def _build_time_section(self, tctx: Dict[str, Any]) -> str:
        lines = ["## 时间信息"]
        validity = tctx.get("validity", "unknown")
        age = tctx.get("age_days", 0)
        if validity == "stale" or validity == "outdated":
            lines.append(f"- 该知识可能已过时（时效性评级: {validity}）")
        if age > 0:
            lines.append(f"- 知识年龄约 {age:.0f} 天")
        return "\n".join(lines)

    def _build_source_section(self, src: Dict[str, Any]) -> str:
        lines = ["## 来源信息"]
        if src.get("conflicts"):
            lines.append("- 存在版本冲突，各来源分别标注")
        if src.get("trace"):
            for entity, info in src["trace"].items():
                lines.append(f"- {entity}: {info.get('source_count', 0)} 个来源，平均置信度 {info.get('confidence', 0):.0%}")
        return "\n".join(lines)

    def _build_query_section(self, query: str) -> str:
        return f"## 用户问题\n{query}\n\n请基于以上信息用自然语言回答。如果信息不足或存在矛盾，请明确说明。"


class CognitiveLLMGenerator(BaseModule):
    """
    认知 LLM 生成器 — llama.cpp 驱动的自然语言输出

    完整的认知→语言转换链:
    ┌─────────────┐    ┌──────────────────┐    ┌──────────────┐
    │ 认知状态收集  │ → │ CognitivePromptBuilder │ → │ llama.cpp    │
    │ (KG/时间/来源) │    │ (五段式 prompt)       │    │ (LLM 推理)   │
    └─────────────┘    └──────────────────┘    └──────┬───────┘
                                                      ↓
    ┌─────────────┐
    │ ComposedResponse │  ← 封装 LLM 输出 + 保留结构化元数据
    └─────────────┘

    与传统 ResponseComposer 的关系:
    - 当 llama.cpp 可用且已加载 → 使用 LLM 生成自然语言
    - 当 llama.cpp 不可用 → 回退到 ResponseComposer 规则模板
    - 两种模式下 ComposedResponse 的结构完全一致
    """

    def __init__(
        self,
        llm_engine: LlamaCppEngine,
        composer: Optional[ResponseComposer] = None,
        prompt_builder: Optional[CognitivePromptBuilder] = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
        fallback_to_rules: bool = True,
    ):
        super().__init__(name='CognitiveLLMGenerator')
        self.llm = llm_engine
        self.composer = composer or ResponseComposer()
        self.prompt_builder = prompt_builder or CognitivePromptBuilder()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.fallback_to_rules = fallback_to_rules

        self._generation_count = 0
        self._llm_success_count = 0
        self._fallback_count = 0

    @property
    def llm_available(self) -> bool:
        return self.llm.is_loaded

    def ensure_loaded(self) -> bool:
        if self.llm.is_loaded:
            return True
        return self.llm.load()

    def generate(
        self,
        user_query: str,
        kg_facts: List[Dict[str, Any]],
        cognitive_state: Optional[Dict[str, Any]] = None,
        time_context: Optional[Dict[str, Any]] = None,
        source_info: Optional[Dict[str, Any]] = None,
        related_experiences: Optional[List[Dict[str, Any]]] = None,
    ) -> ComposedResponse:
        self._generation_count += 1

        if self.llm_available or self.ensure_loaded():
            return self._generate_with_llm(
                user_query, kg_facts, cognitive_state, time_context,
                source_info, related_experiences,
            )
        else:
            return self._generate_with_rules(
                user_query, kg_facts, cognitive_state, time_context,
                related_experiences,
            )

    def _generate_with_llm(
        self,
        user_query: str,
        kg_facts: List[Dict[str, Any]],
        cognitive_state: Optional[Dict[str, Any]],
        time_context: Optional[Dict[str, Any]],
        source_info: Optional[Dict[str, Any]],
        related_experiences: Optional[List[Dict[str, Any]]],
    ) -> ComposedResponse:
        prompt = self.prompt_builder.build(
            user_query=user_query,
            kg_facts=kg_facts,
            cognitive_state=cognitive_state,
            time_context=time_context,
            source_info=source_info,
        )

        system_prompt = self.prompt_builder.build_system_prompt()

        result = self.llm.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        llm_text = result.get("text", "")
        has_error = bool(result.get("error"))

        if has_error or not llm_text.strip():
            if self.fallback_to_rules:
                self._fallback_count += 1
                self.logger.warning("LLM 生成失败，回退到规则模板")
                return self._generate_with_rules(
                    user_query, kg_facts, cognitive_state, time_context,
                    related_experiences,
                )
            else:
                return ComposedResponse(
                    main_text=f"LLM 推理失败: {result.get('error', '未知错误')}",
                    confidence_level=ConfidenceLevel.VERY_LOW,
                )

        self._llm_success_count += 1

        response = self.composer.compose(
            facts=kg_facts,
            cognitive_state=cognitive_state,
            time_context=time_context,
            related_experiences=related_experiences or [],
            user_query=user_query,
        )

        response.main_text = llm_text
        response.full_structured["body"] = llm_text
        response.full_structured["llm_usage"] = result.get("usage", {})
        response.full_structured["llm_finish_reason"] = result.get("finish_reason", "unknown")
        response.full_structured["generation_method"] = "llama.cpp"

        return response

    def _generate_with_rules(
        self,
        user_query: str,
        kg_facts: List[Dict[str, Any]],
        cognitive_state: Optional[Dict[str, Any]],
        time_context: Optional[Dict[str, Any]],
        related_experiences: Optional[List[Dict[str, Any]]],
    ) -> ComposedResponse:
        response = self.composer.compose(
            facts=kg_facts,
            cognitive_state=cognitive_state,
            time_context=time_context,
            related_experiences=related_experiences or [],
            user_query=user_query,
        )
        response.full_structured["generation_method"] = "rule_template"
        return response

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_generations": self._generation_count,
            "llm_success": self._llm_success_count,
            "fallback": self._fallback_count,
            "llm_available": self.llm_available,
            "llm_engine_stats": self.llm.get_statistics(),
        }


__all__ = [
    "CognitivePromptBuilder",
    "CognitiveLLMGenerator",
]
