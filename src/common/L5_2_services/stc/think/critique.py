
from __future__ import annotations

from common.L3_0_base import BaseModule
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CRU:
    thought: str
    thought_embedding: np.ndarray
    thought_confidence: float
    think_duration_ms: float

    critique_focus: str
    critique_score: float
    critique_correction: str
    critique_energy_cost: float

    is_accepted: bool
    step_index: int
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step_index,
            "thought": self.thought,
            "thought_confidence": round(self.thought_confidence, 4),
            "think_ms": round(self.think_duration_ms, 2),
            "critique_focus": self.critique_focus,
            "critique_score": round(self.critique_score, 4),
            "correction": self.critique_correction,
            "energy_cost": round(self.critique_energy_cost, 4),
            "accepted": self.is_accepted,
        }


@dataclass
class ReasoningTemplate:
    template_id: str
    name: str
    description: str
    cru_pattern: List[Dict[str, Any]]
    tags: List[str]
    match_keywords: List[str]
    embedding_signature: np.ndarray
    success_count: int
    total_uses: int
    avg_energy_saved: float
    created_at: float
    last_used_at: float

    @property
    def success_rate(self) -> float:
        return self.success_count / max(self.total_uses, 1)

    @property
    def fitness(self) -> float:
        return 0.4 * self.success_rate + 0.3 * min(1.0, self.total_uses / 10) + 0.3 * min(1.0, self.avg_energy_saved / 5.0)

    def record_use(self, success: bool, energy_saved: float) -> None:
        self.total_uses += 1
        if success:
            self.success_count += 1
        self.avg_energy_saved = 0.8 * self.avg_energy_saved + 0.2 * energy_saved
        self.last_used_at = time.time()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.template_id,
            "name": self.name,
            "description": self.description,
            "tags": self.tags,
            "cru_steps": len(self.cru_pattern),
            "success_rate": round(self.success_rate, 4),
            "total_uses": self.total_uses,
            "fitness": round(self.fitness, 4),
            "energy_saved": round(self.avg_energy_saved, 4),
        }


class ThinkEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ThinkEngine是思考引擎(L5)，embedding_dim=64，属于STC(Standard Template Construct)思维系统。)"""

    def __init__(self, embedding_dim: int = 64):
        self.embedding_dim = embedding_dim
        self._step_counter = 0

    def think(self, context: str, cognitive_signal: Dict[str, float],
              step_hint: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.time()
        energy = cognitive_signal.get("energy", 0.7)
        entropy = cognitive_signal.get("entropy", 0.3)

        token_index = hash(context + str(self._step_counter)) % 10000
        np.random.seed(token_index % (2**31 - 1))

        thought_options = [
            f"分析 '{context[:20]}...' 的前置条件与约束",
            f"将'{context[:20]}...'分解为子问题并排序",
            f"为'{context[:20]}...'生成初步假设与验证路径",
            f"根据已有模式对'{context[:20]}...'进行类比推理",
            f"检索与'{context[:20]}...'相关的先验知识库条目",
        ]

        if step_hint:
            thought = step_hint
        else:
            choice = hash(context + str(self._step_counter)) % len(thought_options)
            thought = thought_options[abs(choice)]

        thought_vec = np.random.randn(self.embedding_dim).astype(np.float32) * 0.1
        confidence = min(0.95, 0.5 + energy * 0.45 - entropy * 0.2)
        self._step_counter += 1
        duration_ms = (time.time() - t0) * 1000

        return {
            "thought": thought,
            "embedding": thought_vec,
            "confidence": confidence,
            "duration_ms": duration_ms,
            "step_index": self._step_counter - 1,
        }


class CritiqueEngine(BaseModule):

    def __init__(self, embedding_dim: int = 64):
        self.embedding_dim = embedding_dim
        self._critique_count = 0

    def critique(self, thought: Dict[str, Any],
                 cognitive_signal: Dict[str, float],
                 template_context: Optional[Dict] = None) -> Dict[str, Any]:
        energy = cognitive_signal.get("energy", 0.7)
        entropy = cognitive_signal.get("entropy", 0.3)
        cognitive_signal.get("attention", 0.5)

        critique_severity = min(1.0, 0.3 + entropy * 0.7)

        thought_text = thought.get("thought", "")
        confidence = thought.get("confidence", 0.5)

        focus_options = [
            "logical_consistency",
            "factual_accuracy",
            "completeness_check",
            "novelty_vs_known",
            "energy_efficiency",
        ]
        focus_idx = hash(thought_text + str(self._critique_count)) % len(focus_options)
        focus = focus_options[abs(focus_idx)]

        base_score = 0.5 + energy * 0.3 - entropy * 0.3
        score_variance = critique_severity * 0.3
        raw_score = base_score + np.random.uniform(-score_variance, score_variance)
        critique_score = min(1.0, max(0.0, raw_score))

        corrections = [
            f"建议在'{thought_text[:15]}...'中加入更多约束条件",
            f"补充'{thought_text[:15]}...'的边界情况检验",
            f"为'{thought_text[:15]}...'添加反事实推理补充",
            f"将'{thought_text[:15]}...'的一个子步骤细化",
            f"验证'{thought_text[:15]}...'与已知模板的兼容性",
        ]
        corr_idx = hash(thought_text + focus) % len(corrections)
        correction = corrections[abs(corr_idx)]

        is_accepted = critique_score > 0.4 or confidence > 0.7
        energy_cost = 0.05 + critique_severity * 0.15

        self._critique_count += 1

        return {
            "focus": focus,
            "score": critique_score,
            "correction": correction,
            "energy_cost": energy_cost,
            "is_accepted": is_accepted,
            "critical_severity": critique_severity,
        }


class TemplateLibrary(BaseModule):

    def __init__(self, max_templates: int = 200):
        self._templates: Dict[str, ReasoningTemplate] = {}
        self._max_templates = max_templates
        self._match_stats: Dict[str, int] = {"hits": 0, "misses": 0, "total": 0}

    def store(self, template: ReasoningTemplate) -> None:
        if len(self._templates) >= self._max_templates:
            worst = min(self._templates.values(), key=lambda t: t.fitness)
            del self._templates[worst.template_id]
            logger.debug("template evicted: '%s' (f=%.3f)", worst.name, worst.fitness)

        self._templates[template.template_id] = template
        logger.info("template stored: '%s' (%d cru steps, f=%.3f)",
                     template.name, len(template.cru_pattern), template.fitness)

    def match(self, context: str, embedding: Optional[np.ndarray] = None,
              max_results: int = 3, min_similarity: float = 0.3) -> List[ReasoningTemplate]:
        self._match_stats["total"] += 1

        if not self._templates:
            self._match_stats["misses"] += 1
            return []

        context_lower = context.lower()
        results: List[Tuple[float, ReasoningTemplate]] = []

        for tmpl in self._templates.values():
            keyword_score = 0.0
            hit_count = 0
            for kw in tmpl.match_keywords:
                if kw.lower() in context_lower:
                    hit_count += 1
            if tmpl.match_keywords:
                keyword_score = hit_count / max(len(tmpl.match_keywords), 1)

            embedding_score = 0.0
            if embedding is not None and tmpl.embedding_signature is not None:
                e1 = embedding.ravel()
                e2 = tmpl.embedding_signature.ravel()
                min_len = min(len(e1), len(e2))
                if min_len > 0:
                    dot = float(np.dot(e1[:min_len], e2[:min_len]))
                    n1 = np.linalg.norm(e1[:min_len])
                    n2 = np.linalg.norm(e2[:min_len])
                    embedding_score = dot / (n1 * n2 + 1e-8)

            recency_bonus = 0.0
            age_hours = (time.time() - tmpl.last_used_at) / 3600
            if age_hours < 1:
                recency_bonus = 0.1

            combined = 0.5 * keyword_score + 0.3 * embedding_score + 0.2 * tmpl.fitness + recency_bonus

            if combined >= min_similarity:
                results.append((combined, tmpl))

        results.sort(key=lambda x: -x[0])
        top = [r[1] for r in results[:max_results]]

        if top:
            self._match_stats["hits"] += 1
        else:
            self._match_stats["misses"] += 1

        return top

    def get_best(self, n: int = 5) -> List[ReasoningTemplate]:
        sorted_templates = sorted(self._templates.values(), key=lambda t: -t.fitness)
        return sorted_templates[:n]

    def get_stats(self) -> Dict[str, Any]:
        return {
            "template_count": len(self._templates),
            "max_templates": self._max_templates,
            "match_stats": dict(self._match_stats),
            "hit_rate": (
                self._match_stats["hits"] / max(self._match_stats["total"], 1)),
            "best_templates": [t.to_dict() for t in self.get_best(3)],
        }

    def export_all(self) -> List[Dict[str, Any]]:
        return [t.to_dict() for t in self._templates.values()]

    def clear(self) -> None:
        self._templates.clear()
        self._match_stats = {"hits": 0, "misses": 0, "total": 0}


class TemplateBuilder(BaseModule):
    def __init__(self, embedding_dim: int = 64):
        self.think_engine = ThinkEngine(embedding_dim)
        self.critique_engine = CritiqueEngine(embedding_dim)
        self.library = TemplateLibrary()
        self._embedding_dim = embedding_dim
        self._build_count = 0
        self._cru_history: List[CRU] = []

    def execute_stc_cycle(self,
                           context: str,
                           cognitive_signal: Dict[str, float],
                           max_steps: int = 5,
                           min_confidence: float = 0.3) -> List[CRU]:
        cru_list: List[CRU] = []

        for step_idx in range(max_steps):
            think_result = self.think_engine.think(context, cognitive_signal)

            critique_result = self.critique_engine.critique(
                think_result, cognitive_signal)

            cru = CRU(
                thought=think_result["thought"],
                thought_embedding=think_result["embedding"],
                thought_confidence=think_result["confidence"],
                think_duration_ms=think_result["duration_ms"],
                critique_focus=critique_result["focus"],
                critique_score=critique_result["score"],
                critique_correction=critique_result["correction"],
                critique_energy_cost=critique_result["energy_cost"],
                is_accepted=critique_result["is_accepted"],
                step_index=step_idx,
            )
            cru_list.append(cru)
            self._cru_history.append(cru)
            if len(self._cru_history) > 500:
                self._cru_history = self._cru_history[-250:]

            if not cru.is_accepted and step_idx > 0:
                break

        return cru_list

    def build_template_from_cru(self,
                                 cru_list: List[CRU],
                                 name: str,
                                 context: str,
                                 cognitive_signal: Dict[str, float]) -> Optional[ReasoningTemplate]:
        if not cru_list:
            return None

        accepted = [c for c in cru_list if c.is_accepted]
        if not accepted:
            return None

        pattern = []
        keyword_candidates = set()
        for cru_item in accepted:
            pattern.append(cru_item.to_dict())
            for word in cru_item.thought.split():
                clean = word.strip("'.\",:;()[]{}!?")
                if len(clean) >= 2:
                    keyword_candidates.add(clean.lower())

        for word in context.split():
            clean = word.strip("'.\",:;()[]{}!?")
            if len(clean) >= 3:
                keyword_candidates.add(clean.lower())

        keywords = list(keyword_candidates)[:10]

        total_embedding = np.zeros(self._embedding_dim, dtype=np.float32)
        for cru_item in accepted:
            emb = cru_item.thought_embedding.ravel()
            min_len = min(self._embedding_dim, len(emb))
            total_embedding[:min_len] += emb[:min_len]
        signature = total_embedding / max(len(accepted), 1)

        template_id = f"tmpl_{hashlib.md5(name.encode()).hexdigest()[:12]}"

        tags_candidates = ["reasoning", "analysis", "problem_solving",
                           "verification", "optimization", "debugging",
                           "planning", "reflection"]
        tag_choice = abs(hash(name)) % len(tags_candidates)
        tags = [tags_candidates[tag_choice],
                tags_candidates[(tag_choice + 1) % len(tags_candidates)]]

        energy_saved = sum(
            (1.0 - c.critique_energy_cost) for c in accepted) / max(len(accepted), 1)

        template = ReasoningTemplate(
            template_id=template_id,
            name=name,
            description=f"STC template for: {context[:50]}",
            cru_pattern=pattern,
            tags=tags,
            match_keywords=keywords,
            embedding_signature=signature,
            success_count=1,
            total_uses=1,
            avg_energy_saved=energy_saved,
            created_at=time.time(),
            last_used_at=time.time(),
        )

        self.library.store(template)
        self._build_count += 1
        logger.info("template built: '%s' id=%s cru=%d keywords=%d",
                     name, template_id, len(pattern), len(keywords))
        return template

    def solve_with_stc(self,
                        task: str,
                        cognitive_signal: Dict[str, float],
                        build_template: bool = True) -> Dict[str, Any]:
        embedding = np.random.randn(self._embedding_dim).astype(np.float32) * 0.1

        matches = self.library.match(task, embedding=embedding, min_similarity=0.2)
        matched_template = matches[0] if matches else None

        if matched_template:
            return {
                "method": "template_matched",
                "template": matched_template.to_dict(),
                "cru_sequence": [],
                "steps": len(matched_template.cru_pattern),
                "energy_saved": matched_template.avg_energy_saved,
            }

        cru_list = self.execute_stc_cycle(task, cognitive_signal)

        if build_template and len(cru_list) > 0:
            tname = f"stc_{hashlib.md5(task.encode()).hexdigest()[:8]}"
            self.build_template_from_cru(cru_list, tname, task, cognitive_signal)

        return {
            "method": "stc_from_scratch",
            "template": None,
            "cru_sequence": [c.to_dict() for c in cru_list],
            "steps": len(cru_list),
            "accepted_count": sum(1 for c in cru_list if c.is_accepted),
        }

    def get_builder_stats(self) -> Dict[str, Any]:
        return {
            "build_count": self._build_count,
            "library": self.library.get_stats(),
            "cru_history_len": len(self._cru_history),
            "think_steps": self.think_engine._step_counter,
            "critique_count": self.critique_engine._critique_count,
        }

    def export_templates_for_genetics(self) -> List[Dict[str, Any]]:
        templates = self.library.get_best(20)
        return [
            {
                "template_id": t.template_id,
                "fitness": t.fitness,
                "success_rate": t.success_rate,
                "cru_steps": len(t.cru_pattern),
                "energy_saved": t.avg_energy_saved,
                "match_keywords": t.match_keywords,
                "tags": t.tags,
            }
            for t in templates
        ]

    def inherit_templates(self, parent_templates: List[Dict[str, Any]],
                           cognitive_signal: Dict[str, float]) -> int:
        inherited = 0
        for pt in parent_templates:
            cru_pattern = pt.get("cru_pattern", [])
            keywords = pt.get("match_keywords", [])
            if not cru_pattern:
                continue

            signature = np.random.randn(self._embedding_dim).astype(np.float32) * 0.05
            tmpl = ReasoningTemplate(
                template_id=f"inh_{hashlib.md5(pt.get('template_id', str(time.time())).encode()).hexdigest()[:10]}",
                name=f"i_{pt.get('name', 'unknown')}",
                description=pt.get("description", ""),
                cru_pattern=cru_pattern,
                tags=pt.get("tags", ["inherited"]),
                match_keywords=keywords,
                embedding_signature=signature,
                success_count=max(1, pt.get("success_count", 1) // 2),
                total_uses=pt.get("total_uses", 1),
                avg_energy_saved=pt.get("avg_energy_saved", 0.5),
                created_at=time.time(),
                last_used_at=time.time(),
            )
            self.library.store(tmpl)
            inherited += 1

        return inherited
