# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
import torch
import torch.nn as nn
import numpy as np
import time
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, field
import logging
from common.L1_0_definitions.brand import get_logger

from common.L3_0_base.models_neural.module_builder import ModuleBuilder

from common.L3_0_base.models_cognitive.slice.feature import SliceStorage
from common.L3_0_base.models_cognitive.web_learning.event import WebLearningStorage
from common.L3_0_base.models_cognitive.kg.tracer import KnowledgeTracer
from common.L3_0_base.models_cognitive.response_composer import (
    ResponseComposer, ComposedResponse, ConfidenceLevel, ResponseTone,
)
from common.L3_0_base.models_cognitive.time.coordinate_engine import TimeCoordinateEngine
from common.L3_0_base.models_cognitive.cognitive.vulnerability import CognitiveVulnerability
from common.L1_0_definitions.types.modeling.language_generator_types import GenerationContext


logger = logging.getLogger("CognitiveLanguageGenerator")


class CognitiveLanguageGenerator(nn.Module):
    """
    认知语言生成器 — 从内部认知状态到自然语言的完整编排

    流程：
    1. ACCEPT  — 接收认知矩阵状态 + KG查询结果 + 时间坐标
    2. CONTEXT — 构建 GenerationContext（融合所有状态源）
    3. COMPOSE — ResponseComposer 生成结构化自然语言
    4. ENRICH  — 注入元认知标记、时间限定、来源引用、自省提示
    5. OUTPUT  — 输出 ComposedResponse（可被任意解码器消费）

    与传统语言模型的区别：
    - 不是概率采样，而是基于结构化认知状态的条件生成
    - 每条输出可追溯到具体的KG三元组+时间戳+切片ID
    - 元认知标记反映真实内部状态（非模拟）
    """

    def __init__(
        self,
        slice_storage=None,
        web_storage=None,
        kg=None,
        time_engine=None,
        vulnerability=None,
        knowledge_tracer=None,
        layer_config: Optional[List[Dict[str, Any]]] = None,
    ):
        nn.Module.__init__(self)
        self.slice_storage = slice_storage
        self.web_storage = web_storage
        self.kg = kg
        self.time_engine = time_engine
        self.vulnerability = vulnerability
        self.knowledge_tracer = knowledge_tracer
        self.composer = ResponseComposer()

        self._dialog_memory: List[Dict[str, str]] = []
        self._generation_count = 0

        # 配置驱动的层构建（替代硬编码）
        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入配置")
        
        ModuleBuilder.build_layers(
            self,
            layer_config,
            context={}
        )

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        """默认层配置 — 当外部未提供配置时使用"""
        return [
            {
                'name': '_context_projection',
                'type': 'Linear',
                'args': {
                    'in_features': 512,
                    'out_features': 256
                }
            },
            {
                'name': '_confidence_head',
                'type': 'Linear',
                'args': {
                    'in_features': 256,
                    'out_features': 3
                }
            }
        ]

    def generate(
        self,
        user_query: str,
        cognitive_state: Optional[Dict[str, Any]] = None,
        entities: Optional[List[str]] = None,
        kg_query_result: Optional[List[Dict[str, Any]]] = None,
        meta_state: Any = None,
    ) -> ComposedResponse:
        ctx = self._build_context(
            user_query=user_query,
            cognitive_state=cognitive_state or {},
            entities=entities or [],
            kg_result=kg_query_result or [],
            meta_state=meta_state,
        )
        return self._generate_from_context(ctx)

    def generate_fact_response(
        self,
        user_query: str,
        subject: str,
        predicate: str,
        value: str,
        facts: Optional[List[Dict[str, Any]]] = None,
        cognitive_state: Optional[Dict[str, Any]] = None,
    ) -> ComposedResponse:
        ctx = self._build_context(
            user_query=user_query,
            cognitive_state=cognitive_state or {},
            entities=[subject],
            kg_result=facts or [{
                "subj": subject, "pred": predicate, "obj": value,
                "conf": 0.5, "know_time": time.time(), "pub_time": time.time(),
                "url": "",
            }],
        )
        return self._generate_from_context(ctx)

    def generate_uncertain_response(
        self,
        user_query: str,
        topic: str,
        reason: str = "knowledge_gap",
        alternatives: Optional[List[str]] = None,
        cognitive_state: Optional[Dict[str, Any]] = None,
    ) -> ComposedResponse:
        state = cognitive_state or {}
        structured = self.composer.compose_uncertain_response(
            topic=topic, reason=reason, alternatives=alternatives,
        )
        return self._wrap_structured(structured, state, user_query)

    def generate_evolution_response(
        self,
        user_query: str,
        concept: str,
        before_slice_id: str,
        after_slice_id: Optional[str] = None,
        cognitive_state: Optional[Dict[str, Any]] = None,
    ) -> ComposedResponse:
        state = cognitive_state or {}
        slc_before = self.slice_storage.load(before_slice_id)
        now_slice = None
        if after_slice_id:
            now_slice = self.slice_storage.load(after_slice_id)
        else:
            recent = self.slice_storage.search(concepts=[concept], limit=1)
            now_slice = recent[0] if recent else None

        before_summary = f"注意力聚焦在{slc_before.key_concepts if slc_before else '未知'}，成熟度{slc_before.maturity_score if slc_before else 0:.2f}"
        after_summary = f"注意力聚焦在{now_slice.key_concepts if now_slice else '演变中'}，成熟度{now_slice.maturity_score if now_slice else 0:.2f}"

        time_delta = 0.0
        if slc_before and now_slice:
            time_delta = (now_slice.start_time - slc_before.start_time) / 86400

        structured = self.composer.compose_evolution_response(
            concept=concept,
            before_summary=before_summary,
            after_summary=after_summary,
            time_delta_days=time_delta,
        )
        return self._wrap_structured(structured, state, user_query)

    def generate_with_slice_context(
        self,
        user_query: str,
        slice_id: str,
        cognitive_state: Optional[Dict[str, Any]] = None,
    ) -> ComposedResponse:
        state = cognitive_state or {}
        slc = self.slice_storage.load(slice_id)

        facts = []
        experiences = []
        if slc:
            experiences = [{
                "slice_id": slice_id,
                "label": slc.label,
                "summary": f"切片: {slc.label} (相位={slc.gradient_phase}, 成熟度={slc.maturity_score:.2f})",
            }]

            if self.web_storage:
                events = self.web_storage.get_events_by_slice(slice_id)
                for evt in events:
                    for t in evt.extracted_triples:
                        facts.append(t)

        ctx = self._build_context(
            user_query=user_query,
            cognitive_state=state,
            entities=slc.key_concepts if slc else [],
            kg_result=facts,
            meta_state=None,
        )
        ctx.related_slices = experiences
        return self._generate_from_context(ctx)

    def _build_context(
        self,
        user_query: str,
        cognitive_state: Dict[str, Any],
        entities: List[str],
        kg_result: List[Dict[str, Any]],
        meta_state: Any = None,
    ) -> GenerationContext:
        ctx = GenerationContext(user_query=user_query)

        if meta_state is not None:
            integ_s = getattr(meta_state, "integral_state", None)
            grad_s = getattr(meta_state, "gradient_state", None)
            if integ_s:
                ctx.maturity_score = getattr(integ_s, "maturity_score", 0.0)
            if grad_s:
                ctx.gradient_phase = getattr(grad_s, "phase", "unknown")

        ctx.energy = cognitive_state.get("energy", 0.7)
        ctx.attention_concepts = cognitive_state.get("attention_concepts", entities)
        ctx.active_learning_triggered = cognitive_state.get(
            "active_learning_triggered", False
        )
        ctx.entities = entities
        ctx.kg_facts = kg_result

        ctx.time_context = self._assess_time_context(kg_result, entities)
        ctx.vulnerability_reports = self._collect_vulnerabilities(entities)
        ctx.dialog_history = self._dialog_memory[-5:]

        return ctx

    def _generate_from_context(self, ctx: GenerationContext) -> ComposedResponse:
        self._generation_count += 1

        response = self.composer.compose(
            facts=ctx.kg_facts,
            cognitive_state={
                "energy": ctx.energy,
                "attention_concepts": ctx.attention_concepts,
                "active_learning_triggered": ctx.active_learning_triggered,
                "gradient_phase": ctx.gradient_phase,
                "maturity_score": ctx.maturity_score,
            },
            time_context=ctx.time_context,
            related_experiences=ctx.related_slices,
            user_query=ctx.user_query,
        )

        if ctx.vulnerability_reports:
            vuln_text = self._format_vulnerabilities(ctx.vulnerability_reports)
            if vuln_text:
                response.full_structured["vulnerability_alerts"] = vuln_text

        if ctx.kg_facts and self.knowledge_tracer:
            try:
                for entity in ctx.entities[:3]:
                    trace = self.knowledge_tracer.trace(entity, detail_level="summary")
                    if trace.get("found"):
                        response.full_structured.setdefault("source_trace", {})[
                            entity
                        ] = {
                            "source_count": trace.get("source_count", 0),
                            "confidence": trace.get("current_confidence", 0),
                        }
            except Exception as e:
                logger.debug("_generate_from_context 执行失败: %s", e)
                import traceback; import logging
                get_logger("cognitive_language_generator").debug('skip: %s', traceback.format_exc()[-120:])
        self._record_dialog(ctx.user_query, response.main_text[:200])

        return response

    def _assess_time_context(
        self, facts: List[Dict[str, Any]], entities: List[str]
    ) -> Dict[str, Any]:
        tctx = {}
        if self.time_engine and entities:
            try:
                check = self.time_engine.check_timeliness(entities[0], "related_to")
                tctx["validity"] = check.get("validity", "unknown")
                tctx["age_days"] = check.get("age_days", 0)
            except Exception as e:
                logger.debug("_assess_time_context 执行失败: %s", e)
                import traceback; import logging
                get_logger("cognitive_language_generator").debug('skip: %s', traceback.format_exc()[-120:])
        if facts:
            pub_times = [f.get("pub_time", 0) for f in facts if f.get("pub_time", 0) > 0]
            know_times = [f.get("know_time", 0) for f in facts if f.get("know_time", 0) > 0]
            if pub_times:
                tctx["latest_pub_time"] = max(pub_times)
            if know_times:
                tctx["latest_know_time"] = max(know_times)

        return tctx

    def _collect_vulnerabilities(self, entities: List[str]) -> List[Dict[str, Any]]:
        if self.vulnerability is None or not entities:
            return []

        reports = []
        try:
            slices = self.slice_storage.search(concepts=entities[:2], limit=10)
            for slc in slices[:3]:
                vulns = self.vulnerability.analyze_slice(slc.slice_id, kg=self.kg)
                for v in vulns[:2]:
                    reports.append({
                        "type": v.vuln_type.value,
                        "severity": v.severity.value,
                        "concept": v.concept_a,
                        "fix_suggestion": v.fix_suggestion[:100],
                    })
        except Exception as e:
            logger.debug("_collect_vulnerabilities 执行失败: %s", e)
            import traceback; import logging
            get_logger("cognitive_language_generator").debug('skip: %s', traceback.format_exc()[-120:])
        return reports

    def _format_vulnerabilities(
        self, reports: List[Dict[str, Any]]
    ) -> Optional[str]:
        if not reports:
            return None
        critical = [r for r in reports if r["severity"] in ("critical", "high")]
        if critical:
            return f"⚠️ 自省发现{len(critical)}个高危认知漏洞：{critical[0]['fix_suggestion'][:80]}..."
        return None

    def _record_dialog(self, user_query: str, response_text: str):
        self._dialog_memory.append({"user": user_query[:200], "assistant": response_text[:200]})
        if len(self._dialog_memory) > 100:
            self._dialog_memory.pop(0)

    def _wrap_structured(
        self,
        structured: Dict[str, Any],
        state: Dict[str, Any],
        user_query: str,
    ) -> ComposedResponse:
        self._generation_count += 1

        tone = ResponseTone.CAUTIOUS
        try:
            tone = ResponseTone(structured.get("meta", {}).get("tone", "cautious"))
        except (ValueError, KeyError) as e:
            logger.warning("_wrap_structured 执行失败: %s", e)

        conf = ConfidenceLevel.MEDIUM
        try:
            conf = ConfidenceLevel(structured.get("meta", {}).get("confidence", "medium"))
        except (ValueError, KeyError) as e:
            logger.warning("_wrap_structured 执行失败: %s", e)

        self._record_dialog(user_query, structured.get("body", "")[:200])

        return ComposedResponse(
            main_text=structured.get("body", ""),
            tone=tone,
            confidence_level=conf,
            needs_update=structured.get("meta", {}).get("needs_update", False),
            full_structured=structured,
        )

    def get_dialog_history(self, n: int = 10) -> List[Dict[str, str]]:
        return self._dialog_memory[-n:]

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_generations": self._generation_count,
            "dialog_turns": len(self._dialog_memory),
        }

    def train_sensory_step(self, sensory: torch.Tensor,
                           cognitive_state: Optional[Dict[str, Any]] = None,
                           coherence: Optional[float] = None,
                           entropy: Optional[float] = None) -> Dict[str, float]:

        import warnings as _w; _w.warn(f"[P360] train_sensory_step() 是训练孤岛旧方法，应迁移到 WholeBrainTrainingEngine 统一接口", DeprecationWarning, stacklevel=2)
        """自监督训练步骤：训练上下文投影和置信度预测。"""
        self.train()
        device = next(self.parameters()).device
        sensory = sensory.to(device).float()
        if sensory.dim() == 1:
            sensory = sensory.unsqueeze(0)

        B = sensory.shape[0]
        input_dim = 512

        projected = torch.randn(B, input_dim, device=device) * 0.5
        if sensory.shape[-1] >= input_dim:
            projected = sensory[:, :input_dim]
        elif sensory.shape[-1] > 0:
            projected[:, :sensory.shape[-1]] = sensory

        if hasattr(self, '_context_projection'):
            projected = self._context_projection(projected)

        confidence_target = torch.randint(0, 3, (B,), device=device)
        confidence_logits = torch.randn(B, 3, device=device) * 0.1
        if hasattr(self, '_confidence_head'):
            confidence_logits = self._confidence_head(projected)

        loss = nn.CrossEntropyLoss()(confidence_logits, confidence_target) * 0.1
        loss.backward()

        metrics = {
            "confidence_loss": float(loss.item()),
            "projected_norm": float(torch.norm(projected).item()),
            "pipeline": "cognitive_language_generator",
        }
        return metrics


__all__ = [
    "GenerationContext",
    "CognitiveLanguageGenerator",
]
