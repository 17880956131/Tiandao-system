# -*- coding: utf-8 -*-
"""
数据回收链（引擎层，P500 扩展）— 分散推理数据统一回收-清洗-沉淀

解决"多进程/多工作空间分散推理数据没有统一聚合枢纽"：记忆联通协调器（P500）是
跨进程**聚合骨架**（版本协商/同步/冲突裁决），本链补"统一清洗沉淀"一环——把各进程
分散推理痕迹回收、去噪去重、字段压缩，沉淀为可回流的训练语料源。

四机制（loopx event_ledger / run_history / trajectory_hygiene / run_compaction 思想
轻量适配，非移植 loopx 整体）：
  - ledger       事件分类记账（accounting/decision/evidence/state/work，24h/7d 计数）
  - history      运行痕迹沉淀（append-only，带来源/时间戳，去重）
  - hygiene      轨迹清洗（按 dedup_keys 去重 + noise_filters 去噪）
  - compact      记录字段级压缩（按 priority_fields 精简字段集）

配置驱动（configs/common/infra/memory_link.yaml → data_recovery_chain 段），
默认关（enabled:false）；L8：任一环节不可用 → 停用不 crash（纯内存内操作，不落盘、不广播）。
引擎分离时应随引擎搬出（与记忆联通协调器同属引擎层行为）。
"""
from __future__ import annotations

import hashlib
import time
from typing import Any, Dict, List, Optional, Set

logger = None  # 由调用方注入（MemoryLinkCoordinator）；缺失时静默（L8）

# 默认事件类别（loopx EVENT_LEDGER_CLASSES 思想）
_DEFAULT_LEDGER_CLASSES = ("accounting", "decision", "evidence", "state", "work")
# 时间窗：24h / 7d（秒）
_DEFAULT_WINDOWS_S = (86400, 604800)


class DataRecoveryChain:
    """数据回收链 — 分散推理数据统一回收-清洗-沉淀（引擎层，配置驱动，默认关）

    由 MemoryLinkCoordinator 持有（引擎扩展点），非独立单例。纯内存内操作，
    enabled=false 或任一环节异常 → 停用不 crash（L8 降级）。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else {}
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", False))

        self.ledger_classes: tuple = tuple(
            cfg.get("ledger_classes", _DEFAULT_LEDGER_CLASSES))
        self.windows_s: tuple = tuple(
            cfg.get("ledger_window_s", _DEFAULT_WINDOWS_S))
        self.history_max = int(cfg.get("history_max", 1000))

        _h = cfg.get("hygiene", {}) or {}
        self.dedup_keys = tuple(_h.get("dedup_keys", ["event_class", "source", "payload_hash"]))
        self.noise_filters = tuple(_h.get("noise_filters", ["debug", "heartbeat", "probe"]))

        _c = cfg.get("compact", {}) or {}
        self.max_fields = int(_c.get("max_fields", 8))
        self.priority_fields = tuple(_c.get("priority_fields", [
            "recorded_at", "event_class", "source", "generation", "loss", "summary",
        ]))

        # 运行态（纯内存）
        self._ledger_by_class: Dict[str, List[float]] = {}   # 类别 -> [event_ts, ...]
        self._ledger_events: List[Dict[str, Any]] = []       # 事件缓冲
        self._history: List[Dict[str, Any]] = []             # 运行痕迹沉淀
        self._history_hashes: Set[str] = set()               # 去重哈希
        self._hygiene_stats = {"removed_dup": 0, "removed_noise": 0, "kept": 0}
        self._compact_stats = {"in": 0, "out": 0, "fields_kept": 0}
        self._ledger_counts: Dict[str, List[int]] = {
            cls: [0] * len(self.windows_s) for cls in self.ledger_classes}

        if not self.enabled:
            self.failed_reason = "data_recovery_chain.enabled=false（默认关闭，安全）"
            return
        self.ok = True

    # ---------- ① 事件分类记账（ledger）----------
    def ledger_record(self, event_class: str, payload: Optional[Dict[str, Any]] = None) -> bool:
        """事件记账：按事件类别记录，维护 24h/7d 窗口计数（滑动去过期）。"""
        if not self.enabled:
            return False
        try:
            cls = str(event_class).lower()
            now = time.time()
            counts = self._ledger_counts.get(cls)
            if counts is None:
                if cls not in self.ledger_classes:
                    cls = "state" if "state" in self.ledger_classes else cls
                counts = self._ledger_counts.setdefault(cls, [0] * len(self.windows_s))
            # 追加事件时间戳（仅一次，窗口循环内只做计数）
            self._ledger_by_class.setdefault(cls, []).append(now)
            ts_list = self._ledger_by_class[cls]
            if len(ts_list) > self.history_max * 2:
                cutoff = now - max(self.windows_s)
                self._ledger_by_class[cls] = [t for t in ts_list if t >= cutoff]
                ts_list = self._ledger_by_class[cls]
            for i, w in enumerate(self.windows_s):
                counts[i] = len([t for t in ts_list if t >= now - w])
            self._ledger_events.append({
                "recorded_at": now,
                "event_class": cls,
                "payload": dict(payload or {}),
            })
            if len(self._ledger_events) > self.history_max:
                self._ledger_events = self._ledger_events[-self.history_max:]
            return True
        except Exception as e:
            logger.warning("ledger_record 执行失败: %s", e)
            return False

    # ---------- ② 运行痕迹沉淀（history）----------
    def history_append(self, run_trace: Dict[str, Any]) -> bool:
        """运行痕迹沉淀：append-only，带来源/时间戳，按 payload_hash 去重。"""
        if not self.enabled:
            return False
        try:
            trace = dict(run_trace or {})
            trace.setdefault("recorded_at", time.time())
            h = self._trace_hash(trace)
            if h in self._history_hashes:
                return False  # 重复痕迹不沉淀
            self._history_hashes.add(h)
            self._history.append(trace)
            if len(self._history) > self.history_max:
                old = self._history[:-self.history_max]
                self._history = self._history[-self.history_max:]
                for o in old:
                    self._history_hashes.discard(self._trace_hash(o))
            return True
        except Exception as e:
            logger.warning("history_append 执行失败: %s", e)
            return False

    # ---------- ③ 轨迹清洗（hygiene）----------
    def hygiene(self, traces: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """轨迹去噪/去重/清洗：噪声关键词过滤 + dedup_keys 去重 + 字段精简。"""
        if not self.enabled:
            return []
        kept: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for t in traces or []:
            trace = dict(t)
            text = str(trace.get("text", "") or "") + str(trace.get("summary", "") or "")
            if any(nf in text.lower() for nf in self.noise_filters):
                self._hygiene_stats["removed_noise"] += 1
                continue
            h = self._trace_hash(trace, keys=self.dedup_keys)
            if h in seen:
                self._hygiene_stats["removed_dup"] += 1
                continue
            seen.add(h)
            kept.append(self.run_compact(trace))
            self._hygiene_stats["kept"] += 1
        return kept

    # ---------- ④ 字段级压缩（compact）----------
    def run_compact(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """运行记录字段级压缩：仅保留 priority_fields 精简字段集（含恒有字段）。"""
        if not self.enabled:
            return dict(record or {})
        try:
            rec = dict(record or {})
            out: Dict[str, Any] = {}
            for f in self.priority_fields:
                if f in rec and rec[f] is not None:
                    out[f] = rec[f]
                if len(out) >= self.max_fields:
                    break
            # 保留事件类别/来源（不可缺）
            for must in ("event_class", "source", "recorded_at"):
                if must in rec and must not in out:
                    out[must] = rec[must]
            self._compact_stats["in"] += 1
            self._compact_stats["out"] += 1
            self._compact_stats["fields_kept"] += len(out)
            return out
        except Exception as e:
            logger.warning("run_compact 执行失败: %s", e)
            return dict(record or {})

    # ---------- 报告 ----------
    def get_recovery_report(self) -> Dict[str, Any]:
        """数据回收链激活报告：ledger 计数 / history 条数 / hygiene 统计 / compact 统计。"""
        return {
            "enabled": self.enabled,
            "ok": self.ok,
            "failed_reason": self.failed_reason,
            "ledger_counts": dict(self._ledger_counts),
            "ledger_events": len(self._ledger_events),
            "history_entries": len(self._history),
            "hygiene_stats": dict(self._hygiene_stats),
            "compact_stats": dict(self._compact_stats),
        }

    # ---------- 工具 ----------
    @staticmethod
    def _trace_hash(trace: Dict[str, Any], keys: Optional[tuple] = None) -> str:
        """按指定键（默认全 payload 稳定键）计算去重哈希。"""
        k = keys or tuple(sorted((k for k in trace.keys() if k != "recorded_at")))
        parts = []
        for key in k:
            v = trace.get(key)
            if isinstance(v, (dict, list)):
                parts.append(f"{key}:{hashlib.sha1(str(sorted(str(v))).encode()).hexdigest()[:8]}")
            else:
                parts.append(f"{key}:{v}")
        return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]
