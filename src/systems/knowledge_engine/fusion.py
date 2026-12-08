# -*- coding: utf-8 -*-
"""天书系统 — 知识融合与冲突解决 — A类接线型（配置驱动降解后）

接线模式: 融合接线
保留原因: 融合算法含冲突检测和置信度累积，属接线+算法混合

多源知识融合: 按来源可信度加权合并置信度 + 矛盾检测

A类降解记录：
  - 2026-07-15: 标记为接线型保留
  - 2026-07-16: A7降解 — 源权重与参数下沉至 integration_metadata.yaml
"""

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("tianshu.fusion")

from common.L3_0_base import BaseModule
from common.L3_0_base.base.config_loader import BaseConfigLoader


def _resolve_config_path(name: str, fallback: str) -> str:
    """P327 路由优先：配置路径优先经配置路由解析，失败回退 L8 旧路径"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path(name, required=False)
        if routed and os.path.exists(routed):
            return routed
    except Exception as e:
        logger.debug("_resolve_config_path 操作失败: %s", e)
    return fallback


def _load_knowledge_fusion_config() -> Dict[str, Any]:
    """从 integration_metadata.yaml 加载知识融合配置"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # src/systems/tianshu → 项目根目录 = 3 层
    project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
    config_path = _resolve_config_path(
        "model_wiring_integration_metadata",
        os.path.join(project_root, "configs", "model", "wiring", "integration_metadata.yaml"),
    )
    loader = BaseConfigLoader(config_path)
    return loader.get_section("knowledge_fusion")


class KnowledgeFusionSys36(BaseModule):
    """知识融合 — 置信度累积 + 冲突检测 + 时间衰减"""

    _tiandao_meta = {
        "name": "knowledge_fusion",
        "brain_region": "parahippocampal_fusion",
        "brain_function": "海马旁回融合层 — 置信度累积+冲突检测",
        "role": "auxiliary",
        "trainable": False,
        "call_method": "merge_confidence",
        "description": "多源知识融合与冲突解决",
    }

    def __init__(self, source_weights: Optional[Dict[str, float]] = None,
                  alpha: float = None, decay_rate: float = None):
        cfg = _load_knowledge_fusion_config()
        self._source_weights = source_weights or cfg.get("source_weights", {
            "user_correction": 1.0, "user_instruction": 0.95,
            "tianwang": 0.70, "data_fetcher": 0.60,
            "sensor": 0.50, "system": 0.50,
        })
        self._alpha = alpha if alpha is not None else cfg.get("alpha", 0.7)
        self._decay_rate = decay_rate if decay_rate is not None else cfg.get("decay_rate", 0.001)
        self._lock = threading.RLock()
        self._merge_count: int = 0
        self._conflict_count: int = 0

    def merge_confidence(self, existing_conf: float, new_conf: float,
                          source: str = "system") -> float:
        source_weight = self._source_weights.get(source, 0.50)
        weighted = new_conf * source_weight
        if source == "user_correction":
            return min(weighted, 1.0)
        merged = existing_conf * self._alpha + weighted * (1.0 - self._alpha)
        return round(min(merged, 1.0), 4)

    def detect_conflicts(self, triple: Tuple[str, str, str],
                          existing_triples: List[Tuple[str, str, str, float]]
                          ) -> List[Dict[str, Any]]:
        subj, pred, obj = triple
        conflicts = []
        for e_subj, e_pred, e_obj, e_conf in existing_triples:
            if e_subj == subj and e_pred == pred and e_obj != obj:
                conflicts.append({
                    "type": "same_relation_different_object",
                    "existing": {"subject": e_subj, "predicate": e_pred,
                                  "object": e_obj, "confidence": e_conf},
                    "incoming": {"subject": subj, "predicate": pred,
                                  "object": obj},
                })
            if (e_subj == subj and e_pred == "opposite" and pred == "is_a"
                    and e_obj == obj):
                conflicts.append({
                    "type": "contradiction",
                    "existing": {"subject": e_subj, "predicate": e_pred,
                                  "object": e_obj},
                    "incoming": {"subject": subj, "predicate": pred,
                                  "object": obj},
                })
        if conflicts:
            self._conflict_count += 1
        return conflicts

    def apply_time_decay(self, timestamp: float, current_time: Optional[float] = None
                          ) -> float:
        now = current_time or time.time()
        days = (now - timestamp) / 86400.0
        decay = 1.0 - self._decay_rate * days
        return max(decay, 0.05)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "merge_count": self._merge_count,
            "conflict_count": self._conflict_count,
            "alpha": self._alpha,
            "decay_rate": self._decay_rate,
            "source_weights": dict(self._source_weights),
        }


# [阶段2 修复] 兼容别名 — tianshu/__init__.py 导入 KnowledgeFusion,
# 实际类名为 KnowledgeFusionSys36,添加别名保持兼容
KnowledgeFusion = KnowledgeFusionSys36
