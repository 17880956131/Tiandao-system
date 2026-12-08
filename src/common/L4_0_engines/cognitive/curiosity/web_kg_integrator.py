"""
WebKGLearningIntegrator — 联网知识图谱学习集成器
================================================

实现文档描述的双轨知识获取架构：
  轨1: 知识图谱本地查询（第一人称提示）
  轨2: 联网自主查询（虚拟屏呈现）

完成闭环：
  真实环境感知 → 第一人称提示 → 未知检测 → 联网查询 → 概念学习 → KG更新
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
import os
import time
import hashlib
from typing import Any, Optional

import numpy as np
import torch
_logger = logging.getLogger(__name__)


class WebKGLearningIntegrator:
    """
    联网知识图谱学习集成器
    
    负责：
    1. 环境感知数据接入与预处理
    2. 第一人称提示生成（基于KG查询）
    3. 环境好奇心触发与联网学习
    4. 知识图谱增量更新与持久化
    """

    def __init__(
        self,
        env_sensor: Any = None,
        env_curiosity: Any = None,
        knowledge_graph: Any = None,
        sensory_encoder: Any = None,
        config: Optional[dict] = None,
    ):
        self.env_sensor = env_sensor
        self.env_curiosity = env_curiosity
        self.kg = knowledge_graph
        self.sensory_encoder = sensory_encoder
        self.config = config or {}

        self.min_confidence = self.config.get("min_confidence", 0.7)
        self.kg_update_interval = self.config.get("kg_update_interval", 100)
        self.curiosity_interval = self.config.get("curiosity_interval", 10)

        self._step_count = 0
        self._kg_updates = 0
        self._curiosity_triggers = 0
        self._web_queries = 0

        self._last_hints: list[str] = []
        self._last_sensory_data: Optional[dict] = None

        self._log = get_logger("web_kg_learner")

    def get_sensory_input(self, target_dim: int = 256) -> torch.Tensor:
        """
        获取经过处理的真实感知输入
        
        优先使用环境传感器数据，降级到随机输入
        """
        try:
            sensory_data = self._extract_sensory_data()
            if sensory_data is not None:
                self._last_sensory_data = sensory_data
                embedding = self._encode_sensory_data(sensory_data, target_dim)
                if embedding is not None:
                    return embedding
        except Exception as e:
            self._log.debug(f"Real sensory input failed: {e}")

        return torch.randn(1, target_dim)

    def generate_first_person_hints(self, query: Optional[str] = None) -> list[str]:
        """
        生成第一人称提示
        
        提示分层：
        1. 精确匹配层：KG中有完全匹配的实体 → 自信的知识陈述
        2. 模糊匹配层：KG中有相似实体 → 试探性的猜测
        3. 未知层：KG中无匹配 → 触发好奇心和联网查询
        """
        hints = []
        
        if self.kg is not None:
            try:
                kg_hints = self._query_knowledge_graph(query)
                hints.extend(kg_hints)
            except Exception as e:
                self._log.debug(f"KG query failed: {e}")

        if not hints and self._last_sensory_data is not None:
            try:
                curiosity_result = self._trigger_curiosity_learning()
                if curiosity_result.get("first_person_hints"):
                    hints.extend(curiosity_result["first_person_hints"])
            except Exception as e:
                self._log.debug(f"Curiosity trigger failed: {e}")

        if not hints:
            hints = [self._generate_unknown_hint()]

        self._last_hints = hints
        return hints

    def step(self) -> dict[str, Any]:
        """
        执行一步学习迭代
        
        返回学习状态报告
        """
        self._step_count += 1
        report = {
            "step": self._step_count,
            "sensory_used": False,
            "hints_generated": 0,
            "curiosity_triggered": False,
            "kg_updated": False,
            "kg_entity_count": 0,
            "web_queries": 0,
        }

        # 1. 获取感知数据
        try:
            sensory_data = self._extract_sensory_data()
            if sensory_data is not None:
                report["sensory_used"] = True
                self._last_sensory_data = sensory_data
        except Exception as e:
            _logger.warning("step 执行失败: %s", e)

        # 2. 生成第一人称提示
        try:
            hints = self.generate_first_person_hints()
            report["hints_generated"] = len(hints)
        except Exception as e:
            _logger.warning("step 执行失败: %s", e)

        # 3. 触发环境好奇心（每10步）
        if self._step_count % self.curiosity_interval == 0:
            try:
                curiosity_result = self._trigger_curiosity_learning()
                if curiosity_result.get("unknown_detected", 0) > 0:
                    report["curiosity_triggered"] = True
                    self._curiosity_triggers += 1
                report["web_queries"] = curiosity_result.get("web_queries", 0)
                self._web_queries += report["web_queries"]
            except Exception as e:
                self._log.debug(f"Curiosity step failed: {e}")

        # 4. 知识图谱增量更新
        if self._step_count % self.kg_update_interval == 0:
            try:
                kg_updated = self._update_knowledge_graph()
                report["kg_updated"] = kg_updated
                if kg_updated:
                    self._kg_updates += 1
            except Exception as e:
                self._log.debug(f"KG update failed: {e}")

        # 5. 报告当前KG状态
        if self.kg is not None and hasattr(self.kg, 'entity_count'):
            report["kg_entity_count"] = self.kg.entity_count

        return report

    def get_stats(self) -> dict[str, Any]:
        """获取学习器统计信息"""
        return {
            "total_steps": self._step_count,
            "kg_updates": self._kg_updates,
            "curiosity_triggers": self._curiosity_triggers,
            "web_queries": self._web_queries,
            "last_hints": self._last_hints[:3] if self._last_hints else [],
            "kg_entity_count": self.kg.entity_count if self.kg and hasattr(self.kg, 'entity_count') else 0,
        }

    def save_knowledge_graph(self, path: Optional[str] = None) -> bool:
        """持久化知识图谱"""
        if self.kg is None:
            return False

        try:
            save_path = path or self.config.get("kg_save_path", "data/knowledge/knowledge_graph.json")
            if not os.path.isabs(save_path):
                save_path = str(PROJECT_ROOT / save_path)
            if hasattr(self.kg, 'save_to_file'):
                self.kg.save_to_file(save_path)
                self._log.info(f"Knowledge graph saved to {save_path}")
                return True
        except Exception as e:
            self._log.warning(f"Failed to save knowledge graph: {e}")

        return False

    def _extract_sensory_data(self) -> Optional[dict]:
        """从环境传感器提取数据"""
        if self.env_sensor is None:
            return None

        try:
            data = {
                "visual": None,
                "audio": None,
                "timestamp": time.time(),
            }

            if hasattr(self.env_sensor, '_last_visual'):
                visual = self.env_sensor._last_visual
                if visual is not None and isinstance(visual, np.ndarray):
                    data["visual"] = visual

            if hasattr(self.env_sensor, '_last_audio'):
                audio = self.env_sensor._last_audio
                if audio is not None:
                    data["audio"] = audio

            if data["visual"] is not None or data["audio"] is not None:
                return data
        except Exception as e:
            _logger.warning("_extract_sensory_data 执行失败: %s", e)

        return None

    def _encode_sensory_data(self, data: dict, target_dim: int) -> Optional[torch.Tensor]:
        """将感官数据编码为向量"""
        try:
            visual = data.get("visual")
            if visual is not None and isinstance(visual, np.ndarray):
                flat = visual.flatten().astype(np.float32) / 255.0
                if len(flat) >= target_dim:
                    vec = flat[:target_dim].reshape(1, -1)
                    return torch.from_numpy(vec)
                else:
                    pad = np.zeros(target_dim - len(flat), dtype=np.float32)
                    vec = np.concatenate([flat, pad]).reshape(1, -1)
                    return torch.from_numpy(vec)

            audio = data.get("audio")
            if audio is not None:
                if isinstance(audio, np.ndarray):
                    flat = audio.flatten().astype(np.float32)
                else:
                    flat = np.array(audio, dtype=np.float32).flatten()
                
                if len(flat) >= target_dim:
                    vec = flat[:target_dim].reshape(1, -1)
                    return torch.from_numpy(vec)
                else:
                    pad = np.zeros(target_dim - len(flat), dtype=np.float32)
                    vec = np.concatenate([flat, pad]).reshape(1, -1)
                    return torch.from_numpy(vec)
        except Exception as e:
            _logger.warning("_encode_sensory_data 执行失败: %s", e)

        return None

    def _query_knowledge_graph(self, query: Optional[str] = None) -> list[str]:
        """查询知识图谱生成第一人称提示"""
        hints = []

        if self.kg is None:
            return hints

        try:
            if query and hasattr(self.kg, 'search_entities'):
                results = self.kg.search_entities(query, top_k=3)
                for entity in results:
                    if isinstance(entity, dict):
                        name = entity.get("name", "")
                        desc = entity.get("description", "")
                        if name and desc:
                            hints.append(f"我认识这个——{name}，据我所知它{desc}。")
                    elif isinstance(entity, str):
                        hints.append(f"我认识这个——{entity}。")
        except Exception as e:
            _logger.warning("_query_knowledge_graph 执行失败: %s", e)

        if not hints and hasattr(self.kg, 'get_random_entities'):
            try:
                entities = self.kg.get_random_entities(n=3)
                for entity in entities:
                    if isinstance(entity, dict):
                        name = entity.get("name", "")
                        if name:
                            hints.append(f"这看起来有点像{name}，但我不太确定。")
            except Exception as e:
                _logger.warning("_query_knowledge_graph 执行失败: %s", e)

        return hints

    def _trigger_curiosity_learning(self) -> dict[str, Any]:
        """触发环境好奇心学习"""
        report = {
            "unknown_detected": 0,
            "new_learned": 0,
            "kg_updated": False,
            "first_person_hints": [],
            "web_queries": 0,
        }

        if self.env_curiosity is None:
            return report

        try:
            result = self.env_curiosity.step()
            if result:
                report.update(result)
        except Exception as e:
            self._log.debug(f"Curiosity learning failed: {e}")

        return report

    def _update_knowledge_graph(self) -> bool:
        """增量更新知识图谱"""
        updated = False

        if self.kg is None:
            return False

        try:
            if self.env_curiosity is not None:
                kg_ref = getattr(self.env_curiosity, '_kg', None)
                if kg_ref is not None and kg_ref is not self.kg:
                    self.kg = kg_ref
                    updated = True

            new_entities = self._collect_new_entities()
            if new_entities:
                for entity in new_entities:
                    if self._add_entity_to_kg(entity):
                        updated = True

            if updated:
                self._log.info(f"Knowledge graph updated, now has {self.kg.entity_count if hasattr(self.kg, 'entity_count') else '?'} entities")
        except Exception as e:
            self._log.debug(f"KG update failed: {e}")

        return updated

    def _collect_new_entities(self) -> list[dict]:
        """收集待添加的新实体"""
        entities = []

        if self.env_curiosity is not None:
            try:
                learned = getattr(self.env_curiosity, '_learned_concepts', [])
                for concept in learned:
                    if isinstance(concept, dict) and concept.get("confidence", 0) >= self.min_confidence:
                        entities.append(concept)
            except Exception as e:
                _logger.warning("_collect_new_entities 执行失败: %s", e)

        return entities

    def _add_entity_to_kg(self, entity: dict) -> bool:
        """添加实体到知识图谱"""
        if self.kg is None:
            return False

        try:
            name = entity.get("name", "")
            if not name:
                return False

            if hasattr(self.kg, 'add_entity'):
                self.kg.add_entity(
                    name=name,
                    description=entity.get("description", ""),
                    entity_type=entity.get("type", "unknown"),
                    confidence=entity.get("confidence", 1.0),
                )
                return True
        except Exception as e:
            _logger.warning("_add_entity_to_kg 执行失败: %s", e)

        return False

    def _generate_unknown_hint(self) -> str:
        """生成未知事物的第一人称提示"""
        templates = [
            "这个东西我完全不认识，得好好研究一下。",
            "这看起来有点陌生，需要进一步观察。",
            "我以前没见过类似的东西，让我查一下。",
            "这是个新发现，记录下来以备后用。",
        ]
        idx = self._step_count % len(templates)
        return templates[idx]

