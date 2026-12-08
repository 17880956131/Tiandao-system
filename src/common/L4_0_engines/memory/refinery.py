# -*- coding: utf-8 -*-
"""
记忆精炼器 — 格式清洗后、系统加载前的四阶段记忆提纯管线

L4 引擎层：与同级 MemoryCleaner 概念对齐（记忆维护引擎）。
本文件是纯算法（decode/clean/score/distill/prune 均为内部方法，不编排任何外部组件），
从 L5_0_core.memory.ops.refinery 下沉而来，消除 L4 optimizer → L5 的反向依赖。

四阶段:
  1. Clean  (内容清洗): 修复频谱矩阵的 NaN/Inf/异常值, 归一化波动幅度
  2. Score  (质量评分): 时间新鲜度 + 信息独特度 + 意识能量 三维评分
  3. Distill(蒸馏合并): 将时间相邻(<30s)且模式相似的记忆合并为综合摘要
  4. Prune  (剪枝提纯): 移除评分低于阈值的低质记忆, 保留 Top-K 高价值记忆

设计原则:
  - 读入有效 .mem 文件 → 解码为对象 → 四阶段处理 → 重写回文件
  - 每一步产生统计报告, 不静默丢弃数据
  - 可与 MemoryCleaner 串联: 先格式清洗, 再精炼提纯

用法:
  from common.L4_0_engines.memory.refinery import MemoryRefinery
  refinery = MemoryRefinery()
  report = refinery.refine()
  # → {"loaded": 150, "cleaned": 12, "scored": 150, "distilled": 23, "pruned": 45, "kept": 105}
"""
from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
from common.L3_0_base import BaseModule

import base64
import hashlib
import json
import math
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from common.L1_0_definitions.config.forgetting_config import ForgettingConfig, TieredMemoryParams
from common.L4_0_engines.memory._types import RefineryReport, MemoryRecord
import logging
_logger = logging.getLogger(__name__)

MEMORY_DIR = "data/frequency_memories"
MEMORY_ARCHIVE = path_canon.canonicalize("data/memory_archive")

PRUNE_MIN_SCORE = 0.15
PRUNE_MAX_KEEP = 500
DISTILL_WINDOW_SEC = 30.0
DISTILL_SIMILARITY_THRESHOLD = 0.65


class MemoryRefinery(BaseModule):

    def __init__(
        self,
        memory_dir: str = MEMORY_DIR,
        archive_dir: str = MEMORY_ARCHIVE,
        logger=None,
    ):
        self.memory_dir = Path(memory_dir)
        self.archive_dir = Path(archive_dir)
        self.logger = logger
        self.archive_dir.mkdir(parents=True, exist_ok=True)

        self._forgetting_cfg = ForgettingConfig()
        self._tier_params: TieredMemoryParams = self._forgetting_cfg.query("tiered_memory")

    def refine(
        self,
        dry_run: bool = False,
        prune_threshold: float = PRUNE_MIN_SCORE,
        max_keep: int = PRUNE_MAX_KEEP,
    ) -> RefineryReport:
        t0 = time.time()
        report = RefineryReport()

        if not self.memory_dir.exists():
            report.errors.append(f"目录不存在: {self.memory_dir}")
            return report

        mem_files = sorted(self.memory_dir.glob("*.mem"))
        if not mem_files:
            report.duration_ms = (time.time() - t0) * 1000
            return report

        size_before = sum(f.stat().st_size for f in mem_files)
        report.size_before_mb = size_before / (1024 * 1024)

        # ═══ 阶段0: 加载并解码 ═══
        records: List[MemoryRecord] = []
        for fp in mem_files:
            rec = self._decode_file(fp)
            if rec is None:
                report.decode_failed += 1
                continue
            records.append(rec)
            report.loaded += 1

        if not records:
            report.duration_ms = (time.time() - t0) * 1000
            return report

        records.sort(key=lambda r: r.timestamp)

        # ═══ 阶段1: 内容清洗 ═══
        report.cleaned = self._stage_clean(records)

        # ═══ 阶段2: 质量评分 ═══
        report.scored = self._stage_score(records)

        # ═══ 阶段3: 蒸馏合并 ═══
        records = self._stage_distill(records, report)

        # ═══ 阶段4: 剪枝提纯 ═══
        records = self._stage_prune(records, report, prune_threshold, max_keep)
        report.kept = len(records)

        # ═══ 阶段5: 重写回文件 ═══
        if not dry_run:
            self._rewrite_all(records, report)

        report.duration_ms = (time.time() - t0) * 1000
        return report

    # ═════════════ 解码 ═════════════

    def _decode_file(self, fp: Path) -> Optional[MemoryRecord]:
        try:
            raw = fp.read_text(encoding="utf-8", errors="replace")
            size = fp.stat().st_size
            parts = raw.split("|")
            if len(parts) < 7 or parts[0] != "FRQv1":
                return None

            basic = self._decode_basic(parts[1])
            consciousness = self._decode_section(parts[2], compressed=True)
            fluctuation = self._decode_section(parts[3], compressed=True)

            rec = MemoryRecord(
                filepath=fp,
                filename=fp.name,
                raw=raw,
                size=size,
                timestamp=basic["timestamp"],
                memory_id=basic["memory_id"],
                sequence_id=basic["sequence_id"],
                energy=consciousness.get("energy", 0.5),
                entropy=consciousness.get("entropy", 0.5),
                spectrum_flat=consciousness.get("spectrum", []),
                attention_flat=consciousness.get("attention", []),
                amplitude=fluctuation.get("amplitude", 0.5),
                frequency=fluctuation.get("frequency", 0.0),
                pattern=fluctuation.get("pattern", []),
                decoded=True,
            )
            nl = self._decode_section(parts[4], compressed=False)
            rec.tone = nl.get("tone", "")
            rec.insight = nl.get("insight", "")
            return rec
        except Exception as e:
            _logger.warning("_decode_file 执行失败: %s", e)
            return None

    def _decode_basic(self, encoded: str) -> Dict:
        import struct as _struct
        b64_part, datetime_str, memory_id = encoded.split("|")
        data = base64.b64decode(b64_part)
        timestamp, seq_id = _struct.unpack('>dI', data)
        return {"timestamp": timestamp, "memory_id": memory_id, "sequence_id": seq_id}

    def _decode_section(self, encoded: str, compressed: bool) -> Dict:
        try:
            if compressed:
                raw_bytes = base64.b64decode(encoded)
                json_str = zlib.decompress(raw_bytes).decode()
            else:
                json_str = base64.b64decode(encoded).decode()
            data = json.loads(json_str)
        except Exception as e:
            _logger.debug("_decode_section 执行失败: %s", e)
            import traceback
            _logger.warning("[MemoryRefinery] _decode_section 解码失败: %s",
                           traceback.format_exc()[-120:])
            return {
                "energy": 0.5, "entropy": 0.5, "spectrum": [],
                "attention": [], "amplitude": 0.5, "frequency": 0.0,
                "pattern": [], "tone": "", "insight": "",
            }
        return {
            "energy": data.get("energy", 0.5),
            "entropy": data.get("entropy", 0.5),
            "spectrum": data.get("spectrum", data.get("dominant_freq", [])),
            "attention": data.get("attention", []),
            "amplitude": data.get("amplitude", 0.5),
            "frequency": data.get("frequency", 0.0),
            "pattern": data.get("pattern", []),
            "tone": data.get("tone", ""),
            "insight": data.get("insight", ""),
        }

    # ═════════════ 阶段1: 内容清洗 ═════════════

    def _stage_clean(self, records: List[MemoryRecord]) -> int:
        cleaned = 0
        for rec in records:
            if not rec.decoded:
                continue
            changed = False

            if self._has_invalid(rec.spectrum_flat):
                rec.spectrum_flat = self._fix_array(rec.spectrum_flat)
                changed = True
            if self._has_invalid(rec.attention_flat):
                rec.attention_flat = self._fix_array(rec.attention_flat)
                changed = True
            if self._has_invalid(rec.pattern):
                rec.pattern = self._fix_array(rec.pattern)
                changed = True

            if rec.energy < 0 or rec.energy > 1 or math.isnan(rec.energy):
                rec.energy = 0.5
                changed = True
            if rec.entropy < 0 or rec.entropy > 1 or math.isnan(rec.entropy):
                rec.entropy = 0.5
                changed = True

            if changed:
                rec.clean_applied = True
                cleaned += 1
        return cleaned

    @staticmethod
    def _has_invalid(arr: List[float]) -> bool:
        return any(
            math.isnan(v) or math.isinf(v) or (isinstance(v, float) and v != v)
            for v in arr
        ) if arr else False

    @staticmethod
    def _fix_array(arr: List[float]) -> List[float]:
        result = []
        last_valid = 0.5
        for v in arr:
            if math.isnan(v) or math.isinf(v) or (isinstance(v, float) and v != v):
                result.append(last_valid)
            else:
                result.append(v)
                last_valid = v
        return result

    # ═════════════ 阶段2: 质量评分 ═════════════

    def _stage_score(self, records: List[MemoryRecord]) -> int:
        if not records:
            return 0

        now = max(r.timestamp for r in records)
        all_energies = [r.energy for r in records]
        all_entropies = [r.entropy for r in records]

        energy_std = self._safe_std(all_energies) or 0.05
        entropy_std = self._safe_std(all_entropies) or 0.05

        bins = {"高(>0.7)": 0, "中(0.3-0.7)": 0, "低(<0.3)": 0}

        for rec in records:
            recency = 1.0 / (1.0 + (now - rec.timestamp) / 3600.0)

            uniqueness = 0.0
            if rec.pattern and len(rec.pattern) > 5:
                uniqueness = self._safe_std(rec.pattern)
            uniqueness = min(uniqueness / 0.3, 1.0) if uniqueness > 0 else 0.1

            energy_dev = abs(rec.energy - 0.5) / 0.5
            entropy_val = rec.entropy

            rec.quality_score = (
                0.30 * recency
                + 0.25 * uniqueness
                + 0.20 * energy_dev
                + 0.15 * entropy_val
                + 0.10 * (1.0 if rec.tone and rec.tone != "neutral" else 0.5)
            )

            if rec.quality_score > 0.7:
                bins["高(>0.7)"] += 1
            elif rec.quality_score > 0.3:
                bins["中(0.3-0.7)"] += 1
            else:
                bins["低(<0.3)"] += 1

        self._report_score_bins = bins
        return len(records)

    # ═════════════ 阶段3: 蒸馏合并 ═════════════

    def _stage_distill(
        self, records: List[MemoryRecord], report: RefineryReport
    ) -> List[MemoryRecord]:
        if len(records) < 2:
            return records

        result: List[MemoryRecord] = []
        buffer: List[MemoryRecord] = [records[0]]

        for rec in records[1:]:
            prev = buffer[-1]
            dt = rec.timestamp - prev.timestamp

            if dt < DISTILL_WINDOW_SEC and self._are_similar(prev, rec):
                buffer.append(rec)
            else:
                result.append(self._merge_buffer(buffer, report))
                buffer = [rec]

        if buffer:
            result.append(self._merge_buffer(buffer, report))

        return result

    def _are_similar(self, a: MemoryRecord, b: MemoryRecord) -> bool:
        energy_diff = abs(a.energy - b.energy)
        entropy_diff = abs(a.entropy - b.entropy)
        amp_diff = abs(a.amplitude - b.amplitude) if a.amplitude and b.amplitude else 0

        sim = 1.0 - (energy_diff * 0.4 + entropy_diff * 0.3 + amp_diff * 0.3)
        return sim > DISTILL_SIMILARITY_THRESHOLD

    def _merge_buffer(
        self, buffer: List[MemoryRecord], report: RefineryReport
    ) -> MemoryRecord:
        if len(buffer) == 1:
            return buffer[0]

        base = buffer[0]
        n = len(buffer)

        avg_energy = sum(r.energy for r in buffer) / n
        avg_entropy = sum(r.entropy for r in buffer) / n
        avg_amplitude = sum(r.amplitude for r in buffer) / n

        all_tones = [r.tone for r in buffer if r.tone]
        dominant_tone = max(set(all_tones), key=all_tones.count) if all_tones else "distilled"

        insights = [r.insight for r in buffer if r.insight]
        merged_insight = "; ".join(insights[:3]) if insights else ""

        descs = []
        for r in buffer[1:]:
            if hasattr(r, "natural_language_description") and r.natural_language_description:
                descs.append(r.natural_language_description)
        distilled_nl = f"[合并{n}条] " + base.raw if descs else base.raw

        base.energy = avg_energy
        base.entropy = avg_entropy
        base.amplitude = avg_amplitude
        base.tone = dominant_tone
        base.insight = base.insight + (" | " + merged_insight if merged_insight else "")
        base.is_distilled = True
        base.distilled_from = [r.memory_id for r in buffer[1:]]
        base.distilled_descriptions = descs

        report.distilled += n
        report.merged_into += 1

        return base

    # ═════════════ 阶段4: 剪枝提纯 ═════════════

    def _stage_prune(
        self,
        records: List[MemoryRecord],
        report: RefineryReport,
        threshold: float,
        max_keep: int,
    ) -> List[MemoryRecord]:
        kept = []
        removed_ids: List[str] = []

        for rec in records:
            if rec.quality_score >= threshold:
                kept.append(rec)
            else:
                removed_ids.append(rec.memory_id)
                report.pruned += 1
                self._archive_file(rec, "low_quality", report)

        if len(kept) > max_keep:
            kept.sort(key=lambda r: r.quality_score, reverse=True)
            for rec in kept[max_keep:]:
                removed_ids.append(rec.memory_id)
                report.pruned += 1
                self._archive_file(rec, "over_capacity", report)
            kept = kept[:max_keep]

        return kept

    def _archive_file(self, rec: MemoryRecord, reason: str, report: RefineryReport):
        import shutil
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = self.archive_dir / f"{ts}_{reason}_{rec.filename}"
        try:
            shutil.move(str(rec.filepath), str(dest))
        except Exception as e:
            _logger.warning("_archive_file 执行失败: %s", e)

    # ═════════════ 重写 ═════════════

    def _rewrite_all(self, records: List[MemoryRecord], report: RefineryReport):
        total = 0
        for rec in records:
            if not rec.decoded:
                continue
            try:
                parts = rec.raw.split("|")
                consciousness = self._rebuild_consciousness(rec, parts[2])
                fluctuation = self._rebuild_fluctuation(rec, parts[3])
                new_raw = parts[0] + "|" + parts[1] + "|" + consciousness + "|" + fluctuation
                if len(parts) >= 7:
                    new_raw += "|" + parts[4] + "|" + parts[5] + "|" + parts[6]
                rec.filepath.write_text(new_raw, encoding="utf-8")
                total += rec.filepath.stat().st_size
            except Exception as e:
                _logger.warning("_rewrite_all 执行失败: %s", e)

        report.size_after_mb = total / (1024 * 1024)

    def _rebuild_consciousness(self, rec: MemoryRecord, orig: str) -> str:
        try:
            compressed = base64.b64decode(orig)
            json_str = zlib.decompress(compressed).decode()
            data = json.loads(json_str)
            if rec.clean_applied or rec.is_distilled:
                data["energy"] = round(rec.energy, 6)
                data["entropy"] = round(rec.entropy, 6)
                if "spectrum" in data:
                    data["spectrum"] = [round(v, 6) for v in rec.spectrum_flat]
                if "attention" in data:
                    data["attention"] = [round(v, 6) for v in rec.attention_flat]
            new_json = json.dumps(data)
            return base64.b64encode(zlib.compress(new_json.encode())).decode("ascii")
        except Exception as e:
            _logger.warning("_rebuild_consciousness 执行失败: %s", e)
            return orig

    def _rebuild_fluctuation(self, rec: MemoryRecord, orig: str) -> str:
        try:
            compressed = base64.b64decode(orig)
            json_str = zlib.decompress(compressed).decode()
            data = json.loads(json_str)
            if rec.clean_applied or rec.is_distilled:
                data["amplitude"] = round(rec.amplitude, 6)
                if "pattern" in data:
                    data["pattern"] = [round(v, 6) for v in rec.pattern]
            new_json = json.dumps(data)
            return base64.b64encode(zlib.compress(new_json.encode())).decode("ascii")
        except Exception as e:
            _logger.warning("_rebuild_fluctuation 执行失败: %s", e)
            return orig

    # ═════════════ 工具 ═════════════

    @staticmethod
    def _safe_std(values: List[float]) -> float:
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        return math.sqrt(variance)

    @staticmethod
    def _safe_mean(values: List[float]) -> float:
        if not values:
            return 0.0
        return sum(values) / len(values)


def refine_memories_on_startup(
    memory_dir: str = MEMORY_DIR,
    archive_dir: str = MEMORY_ARCHIVE,
    logger=None,
    dry_run: bool = False,
) -> RefineryReport:
    refinery = MemoryRefinery(
        memory_dir=memory_dir,
        archive_dir=archive_dir,
        logger=logger,
    )
    return refinery.refine(dry_run=dry_run)


__all__ = [
    "MemoryRefinery",
    "MemoryRecord",
    "RefineryReport",
    "refine_memories_on_startup",
    "MEMORY_DIR",
    "MEMORY_ARCHIVE",
]

