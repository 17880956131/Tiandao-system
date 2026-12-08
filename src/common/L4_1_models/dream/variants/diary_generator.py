
from __future__ import annotations

from common.L3_0_base import BaseModule

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DreamDiaryEntry:
    date: str = ""
    phase: str = ""
    title: str = ""
    narrative: str = ""
    candidates_processed: int = 0
    promoted_count: int = 0
    themes: List[str] = field(default_factory=list)
    mood: str = "neutral"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_markdown(self) -> str:
        lines = [
            f"### {self.date} — {self.title}",
            f"**阶段**: {self.phase} | **心情**: {self.mood}",
            f"**处理**: {self.candidates_processed} candidates",
            f"**晋升**: {self.promoted_count} memories",
            "",
            self.narrative,
        ]
        if self.themes:
            lines.append("")
            lines.append("**浮现主题**: " + ", ".join(self.themes))
        lines.append("")
        return "\n".join(lines)


class DreamDiaryGenerator(BaseModule):

    def __init__(self, output_dir: str = "data/dreaming",
                   diary_file: str = "DREAMS.md",
                   signal_file: str = "phase-signals.json",
                   max_diary_entries: int = 365):
        self.output_dir = output_dir
        self.diary_file = diary_file
        self.signal_file = signal_file
        self.max_diary_entries = max_diary_entries

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "deep"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "recall-store"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "ingestion-checkpoints"), exist_ok=True)

        self._diary_entries: List[DreamDiaryEntry] = []
        self._phase_signals_store: List[Dict] = []
        self._ensure_diary_header()

    def _ensure_diary_header(self):
        diary_path = os.path.join(self.output_dir, self.diary_file)
        if not os.path.exists(diary_path):
            header = (
                "# Dreams — Tiandao 梦境日记\n\n"
                "> 灵感源自人类睡眠的记忆巩固过程。\n"
                "> 三阶段协作：Light → REM → Deep\n"
                "> 只有 Deep 阶段写入长期记忆。\n\n"
                "---\n\n"
            )
            with open(diary_path, "w", encoding="utf-8") as f:
                f.write(header)

    def write_light_entry(self, candidates_processed: int,
                            deduped: int,
                            signal_boost: float) -> DreamDiaryEntry:
        today = time.strftime("%Y-%m-%d")
        narrative = (
            f"浅睡中，意识扫描了 {candidates_processed} 个近期记忆碎片。"
            f"其中 {deduped} 个因高度相似而被合并。"
            f"信号增强因子为 {signal_boost:.3f}。"
        )

        entry = DreamDiaryEntry(
            date=today, phase="Light Sleep",
            title="记忆碎片归整",
            narrative=narrative,
            candidates_processed=candidates_processed,
            promoted_count=0,
            mood="平静",
            metadata={"deduped": deduped, "signal_boost": signal_boost},
        )
        self._diary_entries.append(entry)
        self._append_diary(entry)
        return entry

    def write_rem_entry(self, candidates_processed: int,
                          themes: List[str],
                          theme_count: int,
                          signal_boost: float) -> DreamDiaryEntry:
        today = time.strftime("%Y-%m-%d")
        theme_str = ", ".join(themes[:6]) if themes else "无显著主题"
        mood = "活跃" if theme_count >= 3 else "沉思"

        narrative = (
            f"快速眼动期，意识在 {candidates_processed} 个候选间穿梭。"
            f"浮现了 {len(themes)} 个反复出现的主题：{theme_str}。"
            f"其中 {theme_count} 个候选因主题匹配度获得了额外信号增强({signal_boost:.3f})。"
        )

        entry = DreamDiaryEntry(
            date=today, phase="REM Sleep",
            title="候选真理浮现",
            narrative=narrative,
            candidates_processed=candidates_processed,
            promoted_count=0,
            themes=themes[:10],
            mood=mood,
            metadata={"themes": themes, "theme_boosted": theme_count},
        )
        self._diary_entries.append(entry)
        self._append_diary(entry)
        return entry

    def write_deep_entry(self, candidates_scored: int,
                           promoted: int,
                           top_scores: List[Dict] = None,
                           signal_boost: float = 0.0,
                           mood: str = "满意") -> DreamDiaryEntry:
        today = time.strftime("%Y-%m-%d")
        date_str = time.strftime("%Y-%m-%d_%H%M%S")

        narrative = (
            f"深层睡眠中，对 {candidates_scored} 个候选进行了加权评分。\n\n"
            f"**最终判定**: 晋升 {promoted} 个记忆至长期存储。\n"
            f"**平均信号**: {signal_boost:.3f}"
        )

        if top_scores and promoted > 0:
            narrative += "\n\n**晋升内容**:\n"
            for ts in top_scores[:5]:
                narrative += (
                    f"- {ts.get('source', '?')[:40]}: "
                    f"score={ts.get('final', 0):.3f}, "
                    f"recalls={ts.get('recalls', 0)}\n"
                )

        entry = DreamDiaryEntry(
            date=today, phase="Deep Sleep",
            title="记忆固化完成",
            narrative=narrative,
            candidates_processed=candidates_scored,
            promoted_count=promoted,
            mood=mood,
            metadata={"date_str": date_str},
        )
        self._diary_entries.append(entry)
        self._append_diary(entry)

        deep_report_path = os.path.join(
            self.output_dir, "deep", f"{date_str}.md",
        )
        self._write_deep_report(deep_report_path, entry, top_scores)

        return entry

    def _write_deep_report(self, path: str, entry: DreamDiaryEntry,
                             top_scores: List[Dict] = None):
        content = [
            f"# Deep Sleep Report — {entry.date}",
            "",
            f"**阶段**: {entry.phase}",
            f"**心情**: {entry.mood}",
            f"**评分候选**: {entry.candidates_processed}",
            f"**晋升记忆**: {entry.promoted_count}",
            "",
            "## 晋升详情",
            "",
        ]
        if top_scores:
            content.append("| Source | Score | Recalls | Queries | Multi-Day | Tags |")
            content.append("|--------|-------|---------|---------|-----------|------|")
            for ts in top_scores[:20]:
                content.append(
                    f"| {ts.get('source', '?')[:30]} "
                    f"| {ts.get('final', 0):.3f} "
                    f"| {ts.get('recalls', 0)} "
                    f"| {ts.get('queries', 0)} "
                    f"| {ts.get('multi_day', 0)} "
                    f"| {', '.join(ts.get('tags', [])[:3])} |"
                )
        else:
            content.append("本轮无晋升候选。")

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(content))

    def _append_diary(self, entry: DreamDiaryEntry):
        diary_path = os.path.join(self.output_dir, self.diary_file)
        with open(diary_path, "a", encoding="utf-8") as f:
            f.write(entry.to_markdown() + "\n")

        if len(self._diary_entries) > self.max_diary_entries:
            self._diary_entries = self._diary_entries[-self.max_diary_entries:]

    def save_phase_signals(self, signals: List[Dict[str, Any]]):
        self._phase_signals_store = signals

        path = os.path.join(self.output_dir, self.signal_file)
        signals_data = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "signals": signals,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(signals_data, f, ensure_ascii=False, indent=2)

    def save_recall_snapshot(self, recall_entries: List[Dict[str, Any]]):
        snap_path = os.path.join(
            self.output_dir, "recall-store",
            f"recall_{time.strftime('%Y%m%d_%H%M%S')}.json",
        )
        with open(snap_path, "w", encoding="utf-8") as f:
            json.dump(recall_entries[:200], f, ensure_ascii=False, indent=2)

    def save_checkpoint(self, phase: str, data: Dict[str, Any]):
        cp_path = os.path.join(
            self.output_dir, "ingestion-checkpoints",
            f"checkpoint_{phase}_{time.strftime('%Y%m%d_%H%M%S')}.json",
        )
        with open(cp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def save_consolidation_summary(self, summary: Dict[str, Any]):
        summary_path = os.path.join(
            self.output_dir,
            f"consolidation_{summary.get('scan_id', 0)}.json",
        )
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    def get_diary(self, n_entries: int = 10) -> List[Dict]:
        return [e.to_markdown() for e in self._diary_entries[-n_entries:]]

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "diary_entries": len(self._diary_entries),
            "phase_signals_saved": len(self._phase_signals_store),
            "output_dir": self.output_dir,
            "files": {
                "diary": os.path.join(self.output_dir, self.diary_file),
                "signals": os.path.join(self.output_dir, self.signal_file),
                "deep_reports": os.path.join(self.output_dir, "deep"),
                "recall_store": os.path.join(self.output_dir, "recall-store"),
            },
        }


__all__ = [
    "DreamDiaryGenerator",
    "DreamDiaryEntry",
]
