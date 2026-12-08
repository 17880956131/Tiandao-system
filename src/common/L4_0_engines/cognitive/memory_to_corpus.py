# -*- coding: utf-8 -*-
"""记忆→训练消费通道（MemoryToCorpusHook）— 系统论诊断⑧落地

问题（实锤）：swarm_runtime.py L266 "收敛产物→训练管线消费（登记候选）"——
天书（外部图数据库）沉淀的结构化知识无路径转化为训练参数，外脑→内脑断点。

方案（复用不重造）：
  - 从天书 GraphStorage 只读提取实体+关系 → 组装知识文本（记忆摘要）
  - 门控复用 SelfGeneratedCorpus.add 内置门控（长度/去重/幻觉）→ 沉淀入池+落盘
  - 低比例混入训练（复用 RealtimeTrainingData.self_generated_ratio 机制，
    P80-R3 纪律：主任务恒走真实语料，记忆仅作附加低比例混入）
  - 配置驱动（unified_training.yaml memory_to_corpus 段，默认关零回归）
  - L8：天书不可用/提取失败 → 记录降级跳过，不阻塞主训练

接线：WholeBrainTrainingEngine.run_unified_step 按间隔调用 maybe_consume(step)。
"""

from __future__ import annotations

import logging
import os
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
from typing import Any, Dict, List, Optional

logger = logging.getLogger("memory_to_corpus")

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))


class MemoryToCorpusHook:
    """记忆→训练语料消费钩子（单例，懒加载）。

    与 SelfGeneratedCorpus 同层（认知引擎），复用其门控与池；
    不新建训练框架/数据管道（L16）。
    """

    _instance: Optional["MemoryToCorpusHook"] = None

    @classmethod
    def get_instance(cls) -> "MemoryToCorpusHook":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._stats: Dict[str, Any] = {
            "calls": 0, "pulled": 0, "sedimented": 0,
            "degraded": 0, "last_text": None}
        self._cfg: Dict[str, Any] = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """memory_to_corpus 配置段（unified_training.yaml，L8 缺失→空默认关）"""
        try:
            import yaml
            with open(os.path.join(_ROOT, "configs", "unified_training.yaml"),
                      "r", encoding="utf-8") as f:
                c = yaml.safe_load(f) or {}
            return c.get("memory_to_corpus") or {}
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("memory_to_corpus 配置加载失败(默认关): %s", str(e)[:80])
            return {}

    def pull_memory_texts(self, limit: int = 3) -> List[str]:
        """从天书图数据库只读提取知识文本（记忆摘要）。

        实体+关系组装：`实体：predicate: object；...`；
        L8：天书库缺失/异常 → 记录降级返回 []。
        """
        texts: List[str] = []
        try:
            from systems.tianshu.storage import GraphStorage
            db_cfg = self._cfg.get("db_path") or "data/tianshu/graph.db"
            db_path = db_cfg if os.path.isabs(db_cfg) else str(PROJECT_ROOT / db_cfg)
            storage = GraphStorage(db_path=db_path)  # 默认天书库；验证可用临时库
            ents = storage.get_all_entities(limit=max(1, limit))
            for e in ents:
                eid = str(e.get("id") or "").strip()
                if not eid:
                    continue
                rels = storage.get_relations_of(eid)[:3]
                parts: List[str] = []
                for r in rels:
                    pred = str(r.get("predicate") or "related_to").strip()
                    obj = str(r.get("object") or "").strip()
                    if obj and obj != eid:
                        parts.append(f"{pred}: {obj}")
                text = f"{eid}：{'；'.join(parts)}" if parts else eid
                if text and text != eid:
                    texts.append(text)
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.debug("天书记忆提取失败(降级跳过): %s", str(e)[:80])
        return texts

    def maybe_consume(self, step: int) -> Dict[str, Any]:
        """按配置间隔触发记忆→语料沉淀（供 run_unified_step 调度）。

        Returns: {ok, pulled, sedimented, last_text, reason}
        """
        cfg = self._cfg
        if not bool(cfg.get("enabled", False)):
            return {"ok": False, "reason": "disabled"}
        interval = max(1, int(cfg.get("interval_steps", 50)))
        if step == 0 or step % interval != 0:
            return {"ok": False, "reason": "not_interval"}
        limit = int(cfg.get("entities_per_consume", 3))
        texts = self.pull_memory_texts(limit=limit)
        if not texts:
            return {"ok": False, "reason": "no_memory"}
        self._stats["pulled"] += len(texts)
        sedimented = 0
        last_text: Optional[str] = None
        try:
            from common.L4_0_engines.cognitive.self_generated_corpus import (
                SelfGeneratedCorpus,
            )
            sg = SelfGeneratedCorpus.get_instance()
            for t in texts:
                if sg.add(t, source_ctx="memory"):  # 内置门控（长度/去重/幻觉）
                    sedimented += 1
                    last_text = t
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.debug("记忆语料沉淀失败(降级跳过): %s", str(e)[:80])
        self._stats["calls"] += 1
        self._stats["sedimented"] += sedimented
        if last_text:
            self._stats["last_text"] = last_text[:120]
        return {
            "ok": sedimented > 0,
            "pulled": len(texts),
            "sedimented": sedimented,
            "last_text": self._stats["last_text"],
        }

    def stats(self) -> Dict[str, Any]:
        """只读统计（供 runtime_health_report 聚合）"""
        return dict(self._stats)


__all__ = ["MemoryToCorpusHook"]
