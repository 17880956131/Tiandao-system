# -*- coding: utf-8 -*-
"""
知识图谱学习集成模块 — 训练时自动构建/扩展知识图谱

将 KGSelfBuilder 和 KGLearner 集成到训练循环中，实现：
  1. 训练文本自动提取实体和关系
  2. 增量更新知识图谱
  3. 冲突检测与融合
  4. 置信度累积机制

预期效果：训练过程中知识图谱自动增长，模型边训练边学习新知识
"""
import logging
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
import time
from typing import Any, Dict, Optional
import threading

_logger = logging.getLogger(__name__)


class TrainingKGIntegration:
    """
    训练-知识图谱集成器。

    在训练过程中自动处理知识图谱的构建和扩展。
    """

    def __init__(
        self,
        enabled: bool = True,
        process_interval: int = 5,
        min_confidence: float = 0.5,
        auto_write_threshold: float = 0.8,
        kg_storage_path: str = None,
        kg_json_path: str = path_canon.canonicalize("data/knowledge/knowledge_graph.json"),
    ):
        self.enabled = enabled
        self.process_interval = process_interval
        self.min_confidence = min_confidence
        self.auto_write_threshold = auto_write_threshold
        self.kg_json_path = kg_json_path

        self._builder = None
        self._learner = None
        self._step_counter = 0
        self._stats = {
            "texts_processed": 0,
            "entities_added": 0,
            "relations_added": 0,
            "conflicts_resolved": 0,
        }
        self._lock = threading.RLock()

    def _lazy_init(self):
        """惰性初始化知识图谱构建器"""
        if self._builder is not None:
            return

        try:
            from common.L4_0_engines.knowledge.graph.kg.self.builder_builder import (
                KGSelfBuilder,
            )

            self._builder = KGSelfBuilder(json_path=self.kg_json_path)
            _logger.info("[KG学习] 已初始化 KGSelfBuilder")
        except Exception as e:
            _logger.warning("[KG学习] 初始化失败: %s", e)
            self.enabled = False

    def process_training_text(self, text: str, step: int = 0) -> Dict[str, Any]:
        """
        在训练过程中处理文本，提取知识并更新KG。

        Args:
            text: 训练文本
            step: 当前训练步数

        Returns:
            处理结果统计
        """
        if not self.enabled:
            return {"status": "disabled"}

        self._step_counter = step

        if step % self.process_interval != 0:
            return {"status": "skipped", "reason": "interval"}

        self._lazy_init()
        if self._builder is None:
            return {"status": "failed", "reason": "builder_not_initialized"}

        with self._lock:
            try:
                result = self._builder.process_text(text, source="training")

                self._stats["texts_processed"] += 1
                self._stats["entities_added"] += result.get("new_entities", 0)
                self._stats["relations_added"] += result.get("new_relations", 0)

                if result.get("entities_found", 0) > 0:
                    _logger.info(
                        "[KG学习] Step %d: 发现 %d 实体 (%d新), %d 关系 (%d新)",
                        step,
                        result["entities_found"],
                        len(result.get("new_entities", [])),
                        result["relations_found"],
                        len(result.get("new_relations", [])),
                    )

                return {
                    "status": "ok",
                    "step": step,
                    **result,
                    "stats": self.get_stats(),
                }
            except Exception as e:
                _logger.error("[KG学习] 处理失败: %s", e)
                return {"status": "error", "error": str(e)}

    def get_stats(self) -> Dict[str, Any]:
        """获取知识图谱学习统计"""
        with self._lock:
            stats = dict(self._stats)
            if self._builder is not None:
                try:
                    storage_stats = self._builder.storage.get_stats()
                    stats["storage"] = storage_stats
                except Exception as e:
                    _logger.warning("get_stats 操作失败: %s", e)
            return stats

    def save_kg(self) -> bool:
        """保存知识图谱到JSON"""
        if self._builder is None:
            return False
        try:
            self._builder.storage.save_json(self.kg_json_path)
            _logger.info("[KG学习] 知识图谱已保存")
            return True
        except Exception as e:
            _logger.error("[KG学习] 保存失败: %s", e)
            return False

    def get_kg_size(self) -> Dict[str, int]:
        """获取知识图谱当前大小"""
        if self._builder is not None:
            return self._builder.storage.get_stats()
        return {"nodes": 0, "edges": 0}


def create_training_kg_integration(config: Optional[Dict] = None) -> TrainingKGIntegration:
    """
    从配置创建知识图谱学习集成器。

    Args:
        config: 配置字典，包含 kg_learning 相关参数

    Returns:
        TrainingKGIntegration 实例
    """
    if config is None:
        config = {}

    kg_config = config.get("kg_learning", {})
    return TrainingKGIntegration(
        enabled=kg_config.get("enabled", True),
        process_interval=kg_config.get("process_interval", 5),
        min_confidence=kg_config.get("min_confidence", 0.5),
        auto_write_threshold=kg_config.get("auto_write_threshold", 0.8),
        kg_json_path=kg_config.get("json_path", "data/knowledge/knowledge_graph.json"),
    )
