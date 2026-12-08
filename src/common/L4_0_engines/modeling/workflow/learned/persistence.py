# -*- coding: utf-8 -*-
"""
LearnedSkillStore - 学习型 Skill 持久化

将学习型 Skill 的 DistilledSkill 数据持久化到磁盘，重启后可恢复。
与 KnowledgeDistiller 的 distilled_skills.json 兼容但独立存储，
避免与蒸馏器的内部持久化冲突。

存储格式:
  {store_dir}/
    ├── index.json              # Skill 索引（skill_id → 元信息）
    └── {skill_id}.json         # 单个 Skill 的完整数据（含软标签）

设计文档: docs/design/脑区工作流动态扩展专项方案.md 第七章 Phase 3

硬约束合规:
  - 不重造：与 KnowledgeDistiller._save_skills 风格一致，但独立目录
  - 软标签是 numpy 数组，序列化为列表存储
  - 优雅降级：磁盘操作失败记日志，不阻塞训练
"""


from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class LearnedSkillStore:
    """学习型 Skill 磁盘持久化

    用法:
        store = LearnedSkillStore("data/learned_skills")
        store.save(distilled_skill)       # 保存
        skills = store.load_all()         # 加载全部
        store.delete(skill_id)            # 删除
    """

    INDEX_FILENAME = "index.json"

    def __init__(self, store_dir: str = "data/learned_skills"):
        self.store_dir = store_dir
        self._index_path = os.path.join(store_dir, self.INDEX_FILENAME)
        self._ensure_dir()

    def _ensure_dir(self) -> None:
        """确保存储目录存在"""
        try:
            os.makedirs(self.store_dir, exist_ok=True)
        except Exception as e:
            logger.warning(
                f"[LearnedSkillStore] 创建目录 {self.store_dir} 失败: {e}"
            )

    # ── 保存 ──────────────────────────────────

    def save(self, distilled_skill: Any) -> bool:
        """保存单个学习型 Skill

        Args:
            distilled_skill: DistilledSkill 数据对象

        Returns:
            True 表示保存成功
        """
        skill_id = getattr(distilled_skill, "skill_id", "")
        if not skill_id:
            logger.warning("[LearnedSkillStore] 保存失败 — 缺少 skill_id")
            return False

        try:
            # 序列化 DistilledSkill
            data = self._serialize_distilled(distilled_skill)

            # 保存到独立文件
            skill_path = os.path.join(self.store_dir, f"{skill_id}.json")
            with open(skill_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            # 更新索引
            self._update_index(skill_id, data)

            logger.debug(
                f"[LearnedSkillStore] 保存 Skill {skill_id} → {skill_path}"
            )
            return True
        except Exception as e:
            logger.warning(
                f"[LearnedSkillStore] 保存 Skill {skill_id} 失败: {e}",
                exc_info=True,
            )
            return False

    def _serialize_distilled(self, distilled: Any) -> Dict[str, Any]:
        """序列化 DistilledSkill 为可 JSON 化的字典"""
        # 软标签（numpy 数组 → 列表）
        soft_labels = getattr(distilled, "soft_labels", None)
        if isinstance(soft_labels, np.ndarray):
            soft_labels = soft_labels.tolist()
        elif soft_labels is not None:
            soft_labels = list(soft_labels) if hasattr(soft_labels, "__iter__") else soft_labels

        return {
            "skill_id": getattr(distilled, "skill_id", ""),
            "source_agent": getattr(distilled, "source_agent", ""),
            "target_agent": getattr(distilled, "target_agent", ""),
            "concept": getattr(distilled, "concept", ""),
            "soft_labels": soft_labels,
            "confidence": float(getattr(distilled, "confidence", 0.0)),
            "temperature": float(getattr(distilled, "temperature", 1.0)),
            "timestamp": float(getattr(distilled, "timestamp", time.time())),
            "distilled_count": int(getattr(distilled, "distilled_count", 1)),
            "success_rate": float(getattr(distilled, "success_rate", 0.0)),
            "saved_at": time.time(),
        }

    def _update_index(self, skill_id: str, data: Dict[str, Any]) -> None:
        """更新索引文件"""
        try:
            index = self._load_index()
            index[skill_id] = {
                "concept": data.get("concept", ""),
                "confidence": data.get("confidence", 0.0),
                "saved_at": data.get("saved_at", time.time()),
                "filename": f"{skill_id}.json",
            }
            with open(self._index_path, "w", encoding="utf-8") as f:
                json.dump(index, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(
                f"[LearnedSkillStore] 更新索引失败: {e}"
            )

    # ── 加载 ──────────────────────────────────

    def load_all(self) -> List[Any]:
        """加载所有历史学习型 Skill

        Returns:
            DistilledSkill 对象列表（用 SimpleNamespace 模拟）
        """
        try:
            index = self._load_index()
            if not index:
                return []

            skills = []
            for skill_id, meta in index.items():
                filename = meta.get("filename", f"{skill_id}.json")
                skill_path = os.path.join(self.store_dir, filename)
                if not os.path.exists(skill_path):
                    logger.debug(
                        f"[LearnedSkillStore] Skill 文件不存在: {skill_path}"
                    )
                    continue

                try:
                    with open(skill_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    skill = self._deserialize_distilled(data)
                    if skill is not None:
                        skills.append(skill)
                except Exception as e:
                    logger.debug(
                        f"[LearnedSkillStore] 加载 Skill {skill_id} 失败: {e}"
                    )

            return skills
        except Exception as e:
            logger.warning(
                f"[LearnedSkillStore] load_all 异常: {e}",
                exc_info=True,
            )
            return []

    def _deserialize_distilled(self, data: Dict[str, Any]) -> Any:
        """反序列化为 DistilledSkill 兼容对象

        用 SimpleNamespace 模拟 DistilledSkill，避免直接依赖
        DistilledSkill 的构造函数（其 _validate_no_executable 可能拦截）。
        """
        from types import SimpleNamespace

        # 软标签（列表 → numpy 数组）
        soft_labels = data.get("soft_labels")
        if soft_labels is not None:
            try:
                soft_labels = np.asarray(soft_labels, dtype=np.float32)
            except Exception as e:
                logger.warning("_deserialize_distilled 执行失败: %s", e)

        return SimpleNamespace(
            skill_id=data.get("skill_id", ""),
            source_agent=data.get("source_agent", ""),
            target_agent=data.get("target_agent", ""),
            concept=data.get("concept", ""),
            soft_labels=soft_labels,
            confidence=data.get("confidence", 0.0),
            temperature=data.get("temperature", 1.0),
            timestamp=data.get("timestamp", 0.0),
            distilled_count=data.get("distilled_count", 1),
            success_rate=data.get("success_rate", 0.0),
        )

    # ── 删除 ──────────────────────────────────

    def delete(self, skill_id: str) -> bool:
        """删除单个学习型 Skill"""
        try:
            skill_path = os.path.join(self.store_dir, f"{skill_id}.json")
            if os.path.exists(skill_path):
                os.remove(skill_path)

            # 从索引移除
            index = self._load_index()
            if skill_id in index:
                index.pop(skill_id)
                with open(self._index_path, "w", encoding="utf-8") as f:
                    json.dump(index, f, ensure_ascii=False, indent=2)

            logger.debug(
                f"[LearnedSkillStore] 删除 Skill {skill_id}"
            )
            return True
        except Exception as e:
            logger.warning(
                f"[LearnedSkillStore] 删除 Skill {skill_id} 失败: {e}"
            )
            return False

    # ── 查询 ──────────────────────────────────

    def list_skill_ids(self) -> List[str]:
        """列出所有已持久化的 skill_id"""
        try:
            index = self._load_index()
            return list(index.keys())
        except Exception as e:
            logger.warning("list_skill_ids 执行失败: %s", e)
            return []

    def get_skill_info(self, skill_id: str) -> Optional[Dict[str, Any]]:
        """获取单个 Skill 的索引信息"""
        try:
            index = self._load_index()
            return index.get(skill_id)
        except Exception as e:
            logger.warning("get_skill_info 执行失败: %s", e)
            return None

    # ── 内部工具 ──────────────────────────────────

    def _load_index(self) -> Dict[str, Any]:
        """加载索引文件"""
        if not os.path.exists(self._index_path):
            return {}
        try:
            with open(self._index_path, "r", encoding="utf-8") as f:
                return json.load(f) or {}
        except Exception as e:
            logger.debug(f"[LearnedSkillStore] 索引加载失败: {e}")
            return {}
