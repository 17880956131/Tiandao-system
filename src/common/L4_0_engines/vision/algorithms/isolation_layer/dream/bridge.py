
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L3_0_base.base.module.module import BaseModule

logger = logging.getLogger(__name__)


@dataclass
class DreamScheduleEntry:
    cron_expression: str = "0 3 * * *"
    next_run: float = 0.0
    last_run: float = 0.0
    run_count: int = 0
    phases: List[str] = field(
        default_factory=lambda: ["light", "rem", "deep"],
    )
    enabled: bool = True
    priority: int = 5
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_due(self, now: float = None) -> bool:
        now = now or time.time()
        return self.enabled and now >= self.next_run

    def advance(self, interval_seconds: float = 86400.0):
        self.last_run = time.time()
        self.next_run = self.last_run + interval_seconds
        self.run_count += 1


@dataclass
class DreamVisualLog:
    log_id: str = ""
    phase: str = ""
    content_type: str = ""
    content: str = ""
    summary_text: str = ""
    tags: List[str] = field(default_factory=list)
    emotion: str = "neutral"
    severity: str = "info"
    timestamp: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        emoji = {
            "info": "📝", "warning": "⚠️", "critical": "🔴",
            "creative": "✨", "nightmare": "🌑",
        }.get(self.severity, "📄")
        return (
            f"### {emoji} [{self.phase.upper()}] {self.summary_text[:80]}\n"
            f"- **类型**: {self.content_type}\n"
            f"- **标签**: {', '.join(self.tags[:5])}\n"
            f"- **情感**: {self.emotion}\n"
            f"- **时间**: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.timestamp))}\n"
            f"\n{self.content[:500]}\n"
        )


class IsolationDreamBridge(BaseModule):

    def __init__(self, consolidation_pipeline: Any = None,
                   anchoring_system: Any = None,
                   creativity_booster: Any = None,
                   diary_generator: Any = None,
                   output_dir: str = "data/tianlao_dreams",
                   sleep_interval_seconds: float = 86400.0):
        super().__init__(name="tianlao_dream_bridge")
        self._pipeline = consolidation_pipeline
        self._anchoring = anchoring_system
        self._booster = creativity_booster
        self._diary = diary_generator

        self.output_dir = output_dir
        self.sleep_interval_seconds = sleep_interval_seconds

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "logs"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "reports"), exist_ok=True)

        self._schedule = DreamScheduleEntry(
            next_run=time.time() + sleep_interval_seconds,
        )
        self._visual_logs: List[DreamVisualLog] = []
        self._total_cycles = 0
        self._total_memories_digested = 0

        for dep in ["pipeline", "anchoring", "booster", "diary"]:
            if getattr(self, f"_{dep}") is None:
                self._lazy_init(dep)

    def _lazy_init(self, dep: str):
        try:
            if dep == "pipeline":
                from common.L4_1_models.dream.variants.consolidation_pipeline import (
                    DreamConsolidationPipeline,
                )
                self._pipeline = DreamConsolidationPipeline()
            elif dep == "anchoring":
                from common.L4_1_models.dream.variants.reality_anchoring import (
                    DreamRealityAnchoringSystem,
                )
                self._anchoring = DreamRealityAnchoringSystem(
                    consolidation_pipeline=self._pipeline,
                )
            elif dep == "booster":
                from common.L4_1_models.dream.variants.creativity_booster import (
                    DreamCreativityBooster,
                )
                self._booster = DreamCreativityBooster(
                    anchoring_system=self._anchoring,
                )
            elif dep == "diary":
                from common.L4_1_models.dream.variants.diary_generator import (
                    DreamDiaryGenerator,
                )
                self._diary = DreamDiaryGenerator(
                    output_dir=self.output_dir,
                )
        except ImportError as e:
            logger.debug("_lazy_init 执行失败: %s", e)

    def is_sleep_time(self) -> bool:
        return self._schedule.is_due()

    def run_nightly_cycle(self, tianlao_experiences: List[Dict[str, Any]] = None,
                            recall_entries: List[Dict[str, Any]] = None,
                            force: bool = False) -> Dict[str, Any]:
        t0 = time.time()

        if not self._schedule.is_due() and not force:
            return {"status": "not_due", "next_sleep": self._schedule.next_run}

        self._total_cycles += 1

        tianlao_experiences = tianlao_experiences or self._collect_recent_experiences()
        recall_entries = recall_entries or []

        self._log_visual(
            phase="init", content_type="system",
            summary_text=f"梦境周期 #{self._total_cycles} 开始",
            content=f"处理 {len(tianlao_experiences)} 条天牢经验, {len(recall_entries)} 条召回记录",
            tags=["cycle_start", "nightly"],
            emotion="平静",
        )

        consolidation = self._pipeline.run_full_consolidation(
            tianlao_experiences, recall_entries,
        )

        self._total_memories_digested += len(tianlao_experiences)

        self._log_visual(
            phase="consolidation", content_type="result",
            summary_text=f"记忆巩固: {consolidation['stats']['promoted_this_cycle']} 晋升 / {len(tianlao_experiences)} 摄入",
            content=json.dumps(consolidation["phases"], ensure_ascii=False),
            tags=["consolidation", "pipeline"],
            emotion="满意" if consolidation["stats"]["promoted_this_cycle"] > 0 else "沉思",
        )

        dream_narrative = self._compose_dream_narrative(consolidation)
        promoted_memories = self._pipeline.get_long_term_memories(limit=5)

        anchor = self._anchoring.ground_dream(
            dream_narrative=dream_narrative,
            real_events=tianlao_experiences[:20],
            dream_tags=self._extract_tags_from_tianlao(tianlao_experiences),
        )

        self._log_visual(
            phase="anchoring", content_type="reality_anchor",
            summary_text=f"现实锚定: confidence={anchor.grounding_confidence:.2f}, novelty={anchor.novelty_score:.2f}",
            content=anchor.dream_narrative[:300],
            tags=anchor.tagged_domains[:5],
            emotion="活跃",
        )

        novelty_guidance = self._anchoring.get_novelty_guidance(
            anchor.tagged_domains,
        )
        loop_risk = novelty_guidance["loop_risk"]

        noise_injected = 0
        nightmare_generated = False

        if novelty_guidance.get("unexplored_neighbors"):
            guidance_weight = novelty_guidance["guidance_weight"]
            noise_count = max(1, int(3 * guidance_weight))

            for domain in novelty_guidance["unexplored_neighbors"][:noise_count]:
                event = self._booster.inject_noise(
                    memory_text=dream_narrative[:200],
                    domain=domain,
                    tags=[domain] + anchor.tagged_domains[:2],
                )
                noise_injected += 1
                if event.is_nightmare:
                    nightmare_generated = True

                self._log_visual(
                    phase="creativity", content_type=event.event_type,
                    summary_text=(
                        f"🌑 噩梦: {domain}" if event.is_nightmare
                        else f"噪声注入: {domain} (强度={event.intensity:.2f})"
                    ),
                    content=event.narrative[:400],
                    tags=[domain, event.event_type],
                    emotion="惊悚" if event.is_nightmare else "好奇",
                    severity="nightmare" if event.is_nightmare else "creative",
                )

        for promoted in promoted_memories[:3]:
            if np.random.random() < 0.3:
                event = self._booster.inject_noise(
                    memory_text=promoted.get("source", ""),
                    domain=promoted.get("tags", ["general"])[0] if promoted.get("tags") else "memory",
                    tags=promoted.get("tags", [])[:3],
                )
                noise_injected += 1

        self._log_visual(
            phase="summary", content_type="cycle_end",
            summary_text=(
                f"梦境周期 #{self._total_cycles} 完成 | "
                f"巩固={consolidation['stats']['promoted_this_cycle']} | "
                f"加噪={noise_injected} | "
                f"噩梦={'是' if nightmare_generated else '否'} | "
                f"认知循环风险={loop_risk:.1%}"
            ),
            content="",
            tags=["cycle_end", "summary"],
            emotion="满意",
        )

        self._write_sleep_report(consolidation, novelty_guidance,
                                  noise_injected, nightmare_generated)

        self._schedule.advance(self.sleep_interval_seconds)

        return {
            "cycle": self._total_cycles,
            "consolidation": consolidation["stats"],
            "anchoring": {
                "confidence": anchor.grounding_confidence,
                "novelty": anchor.novelty_score,
                "domains": anchor.tagged_domains[:5],
            },
            "creativity": {
                "noise_injected": noise_injected,
                "nightmare": nightmare_generated,
            },
            "loop_risk": loop_risk,
            "guidance": novelty_guidance.get("recommendation", ""),
            "next_sleep": self._schedule.next_run,
            "total_ms": round(time.time() * 1000 - t0, 1),
        }

    def _collect_recent_experiences(self) -> List[Dict[str, Any]]:
        experiences = []

        if self._pipeline:
            candidates = self._pipeline.get_candidates_by_score(min_score=0.3)
            for c in candidates[:50]:
                experiences.append({
                    "content": c.content[:200],
                    "source": c.source,
                    "tags": c.tags[:5],
                    "timestamp": c.last_seen,
                    "quality": c.recall_quality,
                })

        if not experiences:
            for i in range(10):
                experiences.append({
                    "content": f"天道系统运行记录 #{i}: 认知矩阵频率波动 {np.random.random():.3f}",
                    "source": "system_log",
                    "tags": ["system", "cognitive_matrix", "frequency"],
                    "timestamp": time.time() - i * 3600,
                    "quality": 0.6 + np.random.random() * 0.3,
                })

        return experiences

    def _extract_tags_from_tianlao(self,
                                      experiences: List[Dict[str, Any]]
                                      ) -> List[str]:
        tag_counts: Dict[str, int] = {}
        for exp in experiences:
            for tag in exp.get("tags", []):
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        return [t for t, _ in sorted(
            tag_counts.items(), key=lambda x: x[1], reverse=True,
        )[:10]]

    def _compose_dream_narrative(self,
                                    consolidation: Dict[str, Any]) -> str:
        stats = consolidation["stats"]
        phases = consolidation.get("phases", {})

        narrative = (
            f"在第 {consolidation['scan_id']} 个梦境周期中，"
            f"Light阶段扫描了短期记忆({stats['short_term_size']}条)，"
        )
        if phases:
            light = phases.get("light", {})
            rem = phases.get("rem", {})
            narrative += (
                f"REM阶段在{rem.get('processed', 0)}个候选间穿梭，"
                f"Deep阶段完成了最终评分。"
            )
        narrative += (
            f"本周期共有 {stats['promoted_this_cycle']} 条记忆被固化进长期存储，"
            f"现有长期记忆 {stats['long_term_size']} 条。"
        )
        return narrative

    def _log_visual(self, phase: str, content_type: str,
                       summary_text: str, content: str,
                       tags: List[str], emotion: str,
                       severity: str = "info"):
        log = DreamVisualLog(
            log_id=hashlib.md5(
                f"{phase}_{content_type}_{time.time_ns()}".encode(),
            ).hexdigest()[:12],
            phase=phase, content_type=content_type,
            summary_text=summary_text, content=content,
            tags=list(tags), emotion=emotion,
            severity=severity, timestamp=time.time(),
        )
        self._visual_logs.append(log)
        if len(self._visual_logs) > 100:
            self._visual_logs = self._visual_logs[-100:]

    def _write_sleep_report(self, consolidation: Dict,
                               novelty_guidance: Dict,
                               noise_count: int,
                               had_nightmare: bool):
        report_path = os.path.join(
            self.output_dir, "reports",
            f"sleep_report_{time.strftime('%Y%m%d_%H%M%S')}.md",
        )

        lines = [
            f"# 天牢梦境报告 — {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## 记忆巩固",
            f"- 短期记忆: {consolidation['stats']['short_term_size']} 条",
            f"- 长期记忆: {consolidation['stats']['long_term_size']} 条",
            f"- 本周期晋升: {consolidation['stats']['promoted_this_cycle']} 条",
            f"- 总晋升数: {consolidation['stats']['total_promoted']}",
            "",
            "## 认知探索",
            f"- 饱和领域: {novelty_guidance.get('saturated_domains', [])}",
            f"- 未探索邻域: {novelty_guidance.get('unexplored_neighbors', [])}",
            f"- 认知循环风险: {novelty_guidance.get('loop_risk', 0):.1%}",
            f"- 噪声注入: {noise_count} 次",
            f"- 噩梦生成: {'是' if had_nightmare else '否'}",
            "",
            "## 建议",
            f"{novelty_guidance.get('recommendation', '')}",
        ]

        lines.extend([
            "",
            "## 可视化日志",
            "",
        ])
        for log in self._visual_logs[-10:]:
            lines.append(log.to_markdown())

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def get_visual_log(self, n_entries: int = 10) -> List[Dict]:
        return [
            {
                "phase": l.phase, "type": l.content_type,
                "summary": l.summary_text[:100],
                "tags": l.tags[:3],
                "emotion": l.emotion,
                "severity": l.severity,
            }
            for l in self._visual_logs[-n_entries:]
        ]

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_cycles": self._total_cycles,
            "total_memories_digested": self._total_memories_digested,
            "next_sleep": self._schedule.next_run,
            "schedule_enabled": self._schedule.enabled,
            "pipeline_stats": (
                self._pipeline.get_statistics()
                if self._pipeline else {}
            ),
            "anchoring_stats": (
                self._anchoring.get_statistics()
                if self._anchoring else {}
            ),
            "booster_stats": (
                self._booster.get_statistics()
                if self._booster else {}
            ),
            "visual_logs": len(self._visual_logs),
            "output_dir": self.output_dir,
        }


__all__ = [
    "IsolationDreamBridge",
    "DreamScheduleEntry",
    "DreamVisualLog",
]

TianlaoDreamBridge = IsolationDreamBridge  # [品牌兼容] 旧名别名指向同一类（新代码请用 IsolationDreamBridge）
