# -*- coding: utf-8 -*-
"""
[P743] inbox 归并服务（P740 设计落地——Obsidian inbox 归并模式映射数字人记忆管线）

职责（设计 P740 三节）：
- 唯一事实源 = data/memory/long_term.json（归并后——训练/状态消费读它）
- 归并四动作：去重（语义特征阈值——复用 P735 encode_semantic_hidden）/
  冲突（配置优先级：状态>感知>情感）/淘汰（retention_days→memory_archive 归档可回滚）/
  更新（原子写回）
- 接入：RuntimeServiceRegistry 服务注册（P145 合规——非独立模块）；
  触发复用 P734 闲置调度器定时表（auto_inbox_merge——maintain 分发；确定性机械，非内驱）

配置：configs/services/memory/inbox_merge.yaml（第二层 P372——enabled 默认 false 零回归）
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _load_cfg() -> Dict[str, Any]:
    """配置读取（P327 走配置路由——路由缺失兜底注册）"""
    try:
        from common.L2_0_tools.config.config_router import (
            add_config_route,
            load_yaml_config,
        )
        try:
            return load_yaml_config("inbox_merge") or {}
        except Exception:
            add_config_route("inbox_merge", "configs/services/memory/inbox_merge.yaml")
            return load_yaml_config("inbox_merge") or {}
    except Exception as _e:  # noqa: BLE001
        logger.debug("[P743] 配置加载兜底: %s", str(_e)[:80])
        return {}


def _semantic_sim(a: str, b: str) -> float:
    """语义相似度（复用 P735 encode_semantic_hidden——失败降级字符级 Jaccard）"""
    try:
        from common.L4_1_models.integrations.unified_multimodal_encoder import (
            get_unified_encoder,
        )
        enc = get_unified_encoder()
        va = enc.encode_semantic_hidden(a).detach().flatten()
        vb = enc.encode_semantic_hidden(b).detach().flatten()
        if va.numel() == vb.numel() and float(va.norm()) > 0 and float(vb.norm()) > 0:
            return float((va @ vb) / (va.norm() * vb.norm()))
    except Exception as _e:  # noqa: BLE001 — 降级字符级
        logger.debug("[P743] 语义编码降级字符级: %s", str(_e)[:80])
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(len(sa | sb), 1)


def _char_jaccard(a: str, b: str) -> float:
    """字符级 Jaccard 兜底（防短文本语义误合并——P743 探针实证发现：encode_semantic_hidden
    对短文本区分度不足——'用户位于贵阳' vs '用户点击保存按钮' cosine 高相似误合并——
    去重判定=语义相似 AND 字符级 Jaccard≥0.5 双条件）"""
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(len(sa | sb), 1)


class InboxMergeService:
    """[P743] inbox 归并服务（RuntimeServiceRegistry 注册——P145 合规）"""

    def __init__(self) -> None:
        self.cfg = _load_cfg()
        self.enabled = bool(self.cfg.get("enabled", False))
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
        # data/memory/long_term.json —— 唯一事实源
        self.long_term_path = os.path.join(root, "data", "memory", "long_term.json")
        # data/memory_archive/ —— 淘汰归档（可回滚——禁直接删）
        self.archive_dir = os.path.join(root, "data", "memory_archive")
        # 去重阈值（配置）
        self.dedup_threshold = float(self.cfg.get("dedup_semantic_threshold", 0.9))
        # 冲突优先级（状态>感知>情感——配置）
        self.conflict_order = list(self.cfg.get(
            "conflict_priority_order", ["state_aggregator", "perception_batch", "emotion"]))
        self.conflict_choose = str(self.cfg.get("conflict_choose", "priority"))
        # 保留窗口（天）
        self.retention_days = int(self.cfg.get("retention_days", 30))
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        os.makedirs(os.path.dirname(self.long_term_path), exist_ok=True)
        os.makedirs(self.archive_dir, exist_ok=True)

    # ── 事实源读写 ──────────────────────────────────────────────
    def load_long_term(self) -> Dict[str, Any]:
        if not os.path.exists(self.long_term_path):
            return {"_schema_meta": {"schema_version": 1, "source": "inbox_merge"}, "entries": []}
        try:
            with open(self.long_term_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as _e:  # noqa: BLE001
            logger.warning("[P743] long_term.json 读取失败(重置为空库): %s", str(_e)[:100])
            return {"_schema_meta": {"schema_version": 1, "source": "inbox_merge"}, "entries": []}

    def save_long_term(self, data: Dict[str, Any]) -> None:
        """原子写回（tmp+rename——防半写损坏）"""
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.long_term_path), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.long_term_path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    # ── 归并四动作 ──────────────────────────────────────────────
    def merge(self, inbox_entries: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """归并主流程：去重/冲突/淘汰/更新——日志 [P743] 原始行 + 库状态双证据

        inbox_entries: 待归并的新条目（感知/状态/情感事件——受控注入或训练批次旁路；
                      None 时仅做维护（淘汰+一致性））
        """
        stats = {"dedup": 0, "conflict": 0, "expired": 0, "added": 0, "updated": 0}
        if not self.enabled and inbox_entries:
            logger.info("[P743] inbox_merge 未启用(enabled=false)——跳过归并")
            return stats
        data = self.load_long_term()
        entries = data.setdefault("entries", [])
        now = time.time()

        # ③ 淘汰：last_updated 超 retention_days → 归档（可回滚——禁直接删）
        keep: List[Dict[str, Any]] = []
        for e in entries:
            last_ts = float(e.get("last_updated", e.get("first_seen", now)))
            if now - last_ts > self.retention_days * 86400:
                self._archive_entry(e, now)
                stats["expired"] += 1
                logger.info("[P743] 淘汰: %s → memory_archive（retention_days=%d）",
                           e.get("id", "?"), self.retention_days)
            else:
                keep.append(e)
        entries = keep

        # ① 去重 + ② 冲突（对 inbox 新条目）
        for item in inbox_entries or []:
            text = str(item.get("content", {}).get("text", "")) if isinstance(item.get("content"), dict) else ""
            src = str(item.get("source", "perception_batch"))
            item_id = str(item.get("id", "")) or f"mem_{int(now * 1000)}"
            # 冲突：同 id（或同主题文本）多源矛盾——按优先级/最新
            dup_idx = None
            for i, e in enumerate(entries):
                if e.get("id") == item_id:
                    dup_idx = i
                    break
                e_text = str(e.get("content", {}).get("text", "")) if isinstance(e.get("content"), dict) else ""
                # 去重判定：语义相似 AND 字符级 Jaccard≥0.5 双条件（P743 探针实证防短文本误合并）
                if text and e_text and _semantic_sim(text, e_text) >= self.dedup_threshold \
                        and _char_jaccard(text, e_text) >= 0.5:
                    dup_idx = i
                    break
            if dup_idx is not None:
                existing = entries[dup_idx]
                old_src = str(existing.get("source", ""))
                # 冲突解决：优先级序（状态>感知>情感——索引小=优先级高）——高优先级源胜出；或最新
                if existing.get("id") == item_id and old_src != src:
                    new_prio = self._src_priority(src)
                    old_prio = self._src_priority(old_src)
                    winner = src if new_prio < old_prio else old_src
                    if self.conflict_choose == "newest":
                        winner = src  # 最新为准
                    stats["conflict"] += 1  # 冲突事件计数（两源矛盾发生即计）
                    if winner == src:
                        existing["content"] = item.get("content", existing.get("content"))
                        existing["source"] = src
                        logger.info("[P743] 冲突: %s 以 %s 为准（优先级 %d<%d）",
                                   item_id, src, new_prio, old_prio)
                    else:
                        logger.info("[P743] 冲突: %s 保持 %s（优先级 %d>%d——高优先级源胜出）",
                                   item_id, old_src, old_prio, new_prio)
                elif _semantic_sim(text, str(existing.get("content", {}).get("text", "")) if isinstance(existing.get("content"), dict) else "") >= self.dedup_threshold \
                        and _char_jaccard(text, str(existing.get("content", {}).get("text", "")) if isinstance(existing.get("content"), dict) else "") >= 0.5:
                    # 语义去重——合并（更新 last_updated/次数）
                    existing["last_updated"] = now
                    existing["times"] = int(existing.get("times", 1)) + 1
                    stats["dedup"] += 1
                    logger.info("[P743] 去重: %s 合并 1 条（语义相似）", existing.get("id", item_id))
                else:
                    entries.append({**item, "id": item_id, "first_seen": now, "last_updated": now, "times": 1})
                    stats["added"] += 1
            else:
                entries.append({**item, "id": item_id, "first_seen": now, "last_updated": now, "times": 1})
                stats["added"] += 1
                logger.info("[P743] 新增: %s（source=%s）", item_id, src)

        data["entries"] = entries
        # ④ 更新：原子写回
        self.save_long_term(data)
        stats["total"] = len(entries)
        logger.info("[P743] 归并完成: dedup=%d conflict=%d expired=%d added=%d total=%d",
                    stats["dedup"], stats["conflict"], stats["expired"], stats["added"], stats["total"])
        return stats

    def _src_priority(self, src: str) -> int:
        try:
            return self.conflict_order.index(src)
        except ValueError:
            return -1

    def _archive_entry(self, entry: Dict[str, Any], now: float) -> None:
        """淘汰条目归档（memory_archive/——可回滚——禁直接删）"""
        try:
            os.makedirs(self.archive_dir, exist_ok=True)
            aid = str(entry.get("id", f"mem_{int(now * 1000)}"))
            apath = os.path.join(self.archive_dir, f"{aid}.json")
            with open(apath, "w", encoding="utf-8") as f:
                json.dump({**entry, "archived_at": now}, f, ensure_ascii=False, indent=2)
        except Exception as _e:  # noqa: BLE001
            logger.warning("[P743] 归档失败 %s: %s", entry.get("id", "?"), str(_e)[:100])

    # ── 消费端辅助 ──────────────────────────────────────────────
    def get_long_term_summary(self, limit: int = 5) -> List[Dict[str, Any]]:
        """消费端：AgentStateAggregator 读长期记忆（最近 limit 条）"""
        data = self.load_long_term()
        return sorted(
            data.get("entries", []),
            key=lambda e: float(e.get("last_updated", 0)),
            reverse=True,
        )[:limit]

    def get_long_term_entries(self) -> List[Dict[str, Any]]:
        """消费端：训练批次 memory_entries 源（全部条目）"""
        return self.load_long_term().get("entries", [])


_default_inbox_merge: Optional[InboxMergeService] = None


def get_inbox_merge_service() -> InboxMergeService:
    """[P743] 单例获取（注册优先——lazy 兜底）"""
    global _default_inbox_merge
    if _default_inbox_merge is not None:
        return _default_inbox_merge
    _default_inbox_merge = InboxMergeService()
    return _default_inbox_merge


__all__ = ["InboxMergeService", "get_inbox_merge_service"]
