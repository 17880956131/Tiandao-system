# -*- coding: utf-8 -*-
"""
记忆检索回填（魄侧记忆检索服务）— Phase 10-补丁2 P0-4

参考 MemGPT / Generative Agents：决策时召回相关经验影响选择。
本模块把 P0-3 反思经验（ReflectionLoop.notes）从"TTL 硬抑制"升级为
"长效软降权 + 时间衰减"：候选动作按历史失败经验排序，失败越近越狠。

检索维度 = 目标+动作+结果 结构化匹配（notes 的 goal/action 字段），
非语义向量检索——语言中枢未达可用前不做语义嵌入（HybridRetriever
已存在，留待语言中枢就绪后接入，不提前重造中文分词）。

魂魄分工：魄采魂用——本模块（魄侧数据面）提供检索/排序，魂侧
（consciousness_decision._select_candidate）消费排序结果做候选选择。

L8：经验源不可用 → recall 返回空 / action_affinity 返回原列表，不 crash。
L16：亲和度 = 1.0 − Σ(失败权重×时间衰减)，bandit-lite，无训练引擎。
"""
from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Dict, List, Optional

import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("MemoryRecall")

_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "memory", "memory_recall.yaml",
)

_TIME_FMT = "%Y-%m-%d %H:%M:%S"


def _load_config() -> Dict[str, Any]:
    try:
        # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用时降级为默认路径（L8 自护，不崩）。
        cfg_path = _DEFAULT_CONFIG_PATH
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg)
            cfg_path = _get_cfg("memory_recall", required=False) or _DEFAULT_CONFIG_PATH
        except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
            logger.debug("_load_config 执行失败: %s", e)
            cfg_path = _DEFAULT_CONFIG_PATH
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("memory_recall", {}) or {})
    except Exception as e:
        logger.warning("记忆检索回填配置加载失败（用缺省）: %s", e)
    return {}


class MemoryRecall(BaseSingleton):
    """记忆检索回填（单例，魄侧数据面）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.max_notes = int(cfg.get("max_notes", 200))
        self.time_decay_hours = float(cfg.get("time_decay_hours", 24.0))
        self.top_k = int(cfg.get("top_k", 10))
        self.source = str(cfg.get("source", "reflection_loop"))
        if not self.enabled:
            self.failed_reason = "memory_recall.enabled=false（L8 降级）"
            logger.warning("记忆检索回填未启用（配置关闭）")
            return
        self._reflection: Any = None  # 经验源懒加载
        self._call_stats: Dict[str, int] = {
            "recall": 0, "affinity": 0, "empty": 0,
        }
        self.ok = True
        logger.info("记忆检索回填激活: 源=%s 衰减=%.1fh top_k=%d",
                    self.source, self.time_decay_hours, self.top_k)

    # ── 经验源（复用 ReflectionLoop，L8 懒加载） ──

    def _get_reflection(self) -> Any:
        if self._reflection is None:
            try:
                from common.L4_0_engines.cognitive.reflection_loop import ReflectionLoop
                self._reflection = ReflectionLoop.get_instance()
            except Exception as e:
                logger.warning("记忆检索回填: 反思经验源不可用(降级空检索): %s", e)
                self._reflection = False
        return self._reflection if self._reflection is not False else None

    def _notes(self) -> List[Dict[str, Any]]:
        refl = self._get_reflection()
        if refl is None or not getattr(refl, "ok", False):
            return []
        return list(getattr(refl, "_notes", None) or [])

    @staticmethod
    def _parse_time(text: str) -> float:
        try:
            return time.mktime(time.strptime(str(text), _TIME_FMT))
        except (ValueError, TypeError) as e:
            logger.warning("_parse_time 执行失败: %s", e)
            return 0.0  # 解析失败视为最远（权重≈0）

    # ── 检索接口 ──

    def recall(self, goal: str, top_k: Optional[int] = None,
               include_evidence: bool = False) -> Dict[str, Any]:
        """检索同目标经验 → {recalled:[{action,fail,last,weight}], count}

        [P0-6 渐进披露] include_evidence=False（决策路径，默认）→ 返回结构与
        原版逐字节一致（零回归）；include_evidence=True（审计路径）→ 每条附
        evidence = {category, error_summary, note_id}，可经 note_id 钻取原始经验。
        """
        self._call_stats["recall"] += 1
        if not self.ok:
            return {"recalled": [], "count": 0}
        k = int(top_k or self.top_k)
        now = time.time()
        agg: Dict[str, Dict[str, Any]] = {}
        for n in self._notes():
            if n.get("goal") != goal or not n.get("action"):
                continue
            action = n["action"]
            ts = self._parse_time(n.get("time", ""))
            dt_h = (now - ts) / 3600.0 if ts > 0 else self.time_decay_hours
            w = math.exp(-max(dt_h, 0.0) / self.time_decay_hours)
            item = agg.setdefault(action, {"action": action, "fail": 0,
                                           "last": 0.0, "weight": 0.0})
            item["fail"] += 1
            item["weight"] = min(self.top_k, item["weight"] + w)
            item["last"] = max(item["last"], ts)
        recalled = sorted(agg.values(),
                          key=lambda x: x["weight"], reverse=True)[:k]
        # [P2-B14 联动断点修复] 天书/KG 知识图谱检索源（L8 降级）——记忆-认知
        # 回写此前仅反思失败经验（source=reflection_loop），知识图谱侧为零；
        # 加实体关系检索作为第二源（weight 0.5 软权重，不覆盖反思经验）
        ts_hits = self._tianshu_hits(goal)
        if ts_hits:
            existing = {i["action"] for i in recalled}
            for item in ts_hits:
                if item["action"] not in existing:
                    recalled.append(item)
            recalled = sorted(recalled, key=lambda x: x["weight"],
                              reverse=True)[:k]
        self._call_stats["empty"] += 0 if recalled else 1
        if include_evidence:
            recalled = self._attach_evidence(recalled)
            self._call_stats["evidence"] = self._call_stats.get("evidence", 0) + 1
        return {"recalled": recalled, "count": len(recalled)}

    def _attach_evidence(self, recalled: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """[P0-6 渐进披露] 从 notes 找回同 action 最新失败的证据（category/error/note_id）"""
        try:
            refl = self._get_reflection()
            if refl is None:
                return recalled
            notes = self._notes()
            if not notes:
                return recalled
            # 按 action 取最新一条失败经验
            latest: Dict[str, Dict[str, Any]] = {}
            for n in notes:
                act = n.get("action")
                if not act:
                    continue
                cur = latest.get(act)
                ts_cur = self._parse_time(cur.get("time")) if cur else -1.0
                ts_new = self._parse_time(n.get("time", ""))
                if cur is None or ts_new >= ts_cur:
                    latest[act] = n
            out = []
            for item in recalled:
                item = dict(item)  # 不修改原条目（决策路径零回归）
                n = latest.get(item["action"])
                if n is not None:
                    err = str(n.get("error") or "")[:200]
                    item["evidence"] = {
                        "category": n.get("category", ""),
                        "error_summary": err,
                        "note_id": n.get("note_id", ""),
                    }
                out.append(item)
            return out
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("记忆检索回填: evidence 组装失败(降级原列表): %s", str(e)[:80])
            return recalled

    def evidence_count(self) -> int:
        """[P0-6 渐进披露] 可钻取条数（L13 报告）"""
        if not self.ok:
            return 0
        n = 0
        for item in self._notes():
            if item.get("note_id"):
                n += 1
        return n

    # [P2-B14] 天书/KG 检索源（L8：不可用→空列表不 crash）
    def _tianshu_hits(self, goal: str) -> List[Dict[str, Any]]:
        try:
            from common.L4_1_models.cognitive.engine.graph import GraphEngine
            kg = GraphEngine.get_instance()
            if kg is None:
                return []
            edges = kg.get_edges() or []
            hits: List[Dict[str, Any]] = []
            for e in edges:
                if hasattr(e, "source"):
                    src, tgt = str(e.source), str(e.target)
                elif isinstance(e, (tuple, list)) and len(e) >= 2:
                    src, tgt = str(e[0]), str(e[1])
                else:
                    continue
                if goal in (src, tgt) or (src and src in goal) or (tgt and tgt in goal):
                    hits.append({
                        "action": tgt if (src == goal or (src and src in goal)) else src,
                        "fail": 0, "last": 0.0,
                        "weight": min(self.top_k, 0.5),
                    })
            self._call_stats["tianshu"] = self._call_stats.get("tianshu", 0) + 1
            return hits[:self.top_k]
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("记忆检索: 天书源不可用(空): %s", str(e)[:80])
            # [P0-A 规则修复] L8+ 降级记录（不静默）
            try:
                from common.L4_0_engines.cognitive.degradation_monitor import (
                    DegradationMonitor)
                DegradationMonitor.get_instance().record(
                    "memory_recall.tianshu", str(e)[:60])
            except Exception as e:  # noqa: BLE001 — monitor 自身失败不阻断
                logger.warning("_tianshu_hits 执行失败: %s", e)
            return []

    def action_affinity(self, goal: str, actions: List[str]) -> List[str]:
        """候选排序：亲和度 = 1.0 − 失败衰减权重；无经验 → 原列表（行为不变）"""
        self._call_stats["affinity"] += 1
        if not self.ok or not actions:
            return list(actions)
        rec = self.recall(goal)
        if not rec["recalled"]:
            return list(actions)
        fail_w: Dict[str, float] = {
            item["action"]: item["weight"] for item in rec["recalled"]
        }
        scored = []
        for a in actions:
            w = fail_w.get(a, 0.0)
            aff = max(0.0, 1.0 - w)
            scored.append((a, aff, -w))  # aff 高优先；同 aff 时失败权重小的优先
        scored.sort(key=lambda x: (x[1], x[2]), reverse=True)
        return [s[0] for s in scored]

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "MemoryRecall (Phase 10-补丁2 P0-4 + 补丁43 P0-6)",
            "ok": self.ok,
            "enabled": self.enabled,
            "source": self.source,
            "time_decay_hours": self.time_decay_hours,
            "top_k": self.top_k,
            "evidence": {
                "enabled": bool(self.ok),
                "evidence_count": self.evidence_count(),
                "attach_hits": self._call_stats.get("evidence", 0),
            },
            "failed_reason": self.failed_reason,
            "call_stats": dict(self._call_stats),
        }


__all__ = ["MemoryRecall"]
