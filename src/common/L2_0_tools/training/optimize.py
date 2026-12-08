from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L2_0_tools.path.canon import path_canon
from common.L1_0_definitions.types.training_types import DistilledSkill

import hashlib
import json
import logging
import os
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ._types import CurriculumEntry, DifficultyLevel

logger = logging.getLogger(__name__)

DISTILL_TEMPERATURE = 2.0
DISTILL_ALPHA = 0.7
DISTILL_TOP_K = 10

_SKILL_MEMORY_PATH: Optional[str] = None

def _get_skill_memory_path() -> str:
    global _SKILL_MEMORY_PATH
    if _SKILL_MEMORY_PATH is None:
        _SKILL_MEMORY_PATH = str(path_canon.get_data_dir("distilled_skills"))
        os.makedirs(_SKILL_MEMORY_PATH, exist_ok=True)
    return _SKILL_MEMORY_PATH

def __getattr__(name: str):
    if name == "SKILL_MEMORY_PATH":
        return _get_skill_memory_path()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

CURRICULUM_PATIENCE = 3
CURRICULUM_SUCCESS_RATE_UP = 0.75
CURRICULUM_SUCCESS_RATE_DOWN = 0.30
CURRICULUM_DIFFICULTY_MAX = 10
CURRICULUM_WINDOW_SIZE = 50


class KnowledgeDistiller(ToolBase):
    """知识蒸馏器（L2工具层轻量版 - ToolBase基类）

    与 L5 应用层的 KnowledgeDistiller（UnifiedTrainingLoop基类）的区别：
    - L2版：轻量工具，ToolBase基类，无训练循环集成
    - L5版：完整蒸馏器，UnifiedTrainingLoop基类，带反向操控防护
    - 两者共享 L1 的 DistilledSkill 数据结构
    """
    def __init__(self, embedding_dim: int = 64,
                 temperature: float = DISTILL_TEMPERATURE,
                 alpha: float = DISTILL_ALPHA,
                 top_k: int = DISTILL_TOP_K):
        self.embedding_dim = embedding_dim
        self.temperature = max(0.5, temperature)
        self.alpha = min(1.0, max(0.0, alpha))
        self.top_k = top_k
        self._skills: Dict[str, DistilledSkill] = {}
        self._teacher_registry: Dict[str, Callable] = {}
        self._student_registry: Dict[str, Any] = {}
        self._stats: Dict[str, Any] = {"distillations": 0, "cross_agent": 0, "self": 0,
                                         "total_soft_labels": 0, "rejected": 0}
        self._lock = threading.RLock()
        self._load_skills()

    def _load_skills(self) -> None:
        path = os.path.join(SKILL_MEMORY_PATH, "distilled_skills.json")
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                for entry in data:
                    skill = DistilledSkill(
                        skill_id=entry["skill_id"],
                        source_agent=entry["source_agent"],
                        target_agent=entry.get("target_agent", "self"),
                        concept=entry["concept"],
                        soft_labels=np.array(entry["soft_labels"], dtype=np.float32),
                        confidence=entry["confidence"],
                        temperature=entry.get("temperature", self.temperature),
                        distilled_count=entry.get("distilled_count", 1),
                        success_rate=entry.get("success_rate", 0.0),
                    )
                    self._skills[skill.skill_id] = skill
            except Exception as e:
                logger.debug("Skip loading distilled skills: %s", e)

    def _save_skills(self) -> None:
        path = os.path.join(SKILL_MEMORY_PATH, "distilled_skills.json")
        try:
            with open(path, "w") as f:
                json.dump([{
                    "skill_id": s.skill_id,
                    "source_agent": s.source_agent,
                    "target_agent": s.target_agent,
                    "concept": s.concept,
                    "soft_labels": s.soft_labels.tolist(),
                    "confidence": s.confidence,
                    "temperature": s.temperature,
                } for s in self._skills.values()], f, indent=2)
        except Exception as e:
            logger.warning("Failed to save distilled skills: %s", e)

    def register_teacher(self, agent_name: str,
                          inference_fn: Callable[[np.ndarray], np.ndarray]) -> None:
        self._teacher_registry[agent_name] = inference_fn

    def register_student(self, agent_name: str, student: Any) -> None:
        self._student_registry[agent_name] = student

    def distill_concept(self, source_agent: str, target_agent: str,
                         concept: str, hard_labels: np.ndarray,
                         confidence: float = 0.5) -> Optional[DistilledSkill]:
        if source_agent not in self._teacher_registry:
            logger.debug("Teacher '%s' not registered", source_agent)
            self._stats["rejected"] += 1
            return None
        with self._lock:
            try:
                teacher_fn = self._teacher_registry[source_agent]
                hard = np.asarray(hard_labels, dtype=np.float32).flatten()
                logits = teacher_fn(hard)
                soft = self._soften(logits)
                skill_id = hashlib.sha256(
                    f"{source_agent}{target_agent}{concept}{time.time()}"
                    .encode()).hexdigest()[:16]
                skill = DistilledSkill(
                    skill_id=skill_id,
                    source_agent=source_agent,
                    target_agent=target_agent,
                    concept=concept,
                    soft_labels=soft,
                    confidence=confidence,
                    temperature=self.temperature,
                )
                self._skills[skill_id] = skill
                self._stats["distillations"] += 1
                self._stats["total_soft_labels"] += len(soft)
                if source_agent == target_agent:
                    self._stats["self"] += 1
                else:
                    self._stats["cross_agent"] += 1
                self._save_skills()
                return skill
            except Exception as e:
                logger.warning("Distillation failed for %s: %s", concept, e)
                self._stats["rejected"] += 1
                return None

    def self_distill(self, agent_name: str,
                      concept: str,
                      parent_output: np.ndarray,
                      child_output: np.ndarray,
                      parent_confidence: float = 0.8) -> Optional[DistilledSkill]:
        parent = np.asarray(parent_output, dtype=np.float32).flatten()
        child = np.asarray(child_output, dtype=np.float32).flatten()
        min_len = min(len(parent), len(child))
        if min_len < 2:
            return None
        parent_probs = self._soften_1d(parent[:min_len])
        child_probs = self._soften_1d(child[:min_len])
        distilled = self.alpha * parent_probs + (1.0 - self.alpha) * child_probs

        skill_id = hashlib.sha256(
            f"self_{agent_name}_{concept}_{time.time()}".encode()).hexdigest()[:16]
        skill = DistilledSkill(
            skill_id=skill_id,
            source_agent=agent_name,
            target_agent=agent_name,
            concept=concept,
            soft_labels=distilled,
            confidence=parent_confidence,
            temperature=self.temperature,
        )
        with self._lock:
            self._skills[skill_id] = skill
            self._stats["distillations"] += 1
            self._stats["self"] += 1
            self._stats["total_soft_labels"] += len(distilled)
            self._save_skills()
        return skill

    def transfer_to(self, target_agent: str,
                     concept: str) -> Optional[DistilledSkill]:
        best: Optional[DistilledSkill] = None
        with self._lock:
            for skill in self._skills.values():
                if (skill.target_agent == target_agent and
                        skill.concept == concept and
                        (best is None or skill.confidence > best.confidence)):
                    best = skill
            if best is not None:
                best.distilled_count += 1
        return best

    def _soften(self, logits: np.ndarray) -> np.ndarray:
        x = logits.astype(np.float64)
        x = x - np.max(x)
        x = x / max(0.1, self.temperature)
        e_x = np.exp(x)
        return (e_x / (e_x.sum() + 1e-8)).astype(np.float32)

    def _soften_1d(self, vals: np.ndarray) -> np.ndarray:
        x = vals.astype(np.float64)
        x = x - np.max(x)
        x = x / max(0.1, self.temperature)
        e_x = np.exp(x)
        return (e_x / (e_x.sum() + 1e-8)).astype(np.float32)

    def get_top_skills(self, target_agent: str, limit: int = 5) -> List[DistilledSkill]:
        matched: List[DistilledSkill] = []
        with self._lock:
            for skill in self._skills.values():
                if skill.target_agent == target_agent:
                    matched.append(skill)
        matched.sort(key=lambda s: (s.confidence, s.distilled_count), reverse=True)
        return matched[:limit]

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            total = max(1, self._stats["distillations"])
            return {
                "total_distillations": self._stats["distillations"],
                "self_distill_rate": round(self._stats["self"] / total, 3),
                "cross_agent_rate": round(self._stats["cross_agent"] / total, 3),
                "total_soft_labels": self._stats["total_soft_labels"],
                "rejected": self._stats["rejected"],
                "skills_retained": len(self._skills),
            }

    def clear_skills(self, older_than_hours: float = 72.0) -> int:
        now = time.time()
        threshold = now - older_than_hours * 3600
        removed = 0
        with self._lock:
            expired = [
                sid for sid, s in self._skills.items()
                if s.timestamp < threshold and s.confidence < 0.5
            ]
            for sid in expired:
                del self._skills[sid]
                removed += 1
            if removed:
                self._save_skills()
        return removed


class CurriculumScheduler(ToolBase):
    def __init__(self, patience: int = CURRICULUM_PATIENCE,
                 difficulty_max: int = CURRICULUM_DIFFICULTY_MAX,
                 success_up: float = CURRICULUM_SUCCESS_RATE_UP,
                 success_down: float = CURRICULUM_SUCCESS_RATE_DOWN):
        self.patience = patience
        self.difficulty_max = difficulty_max
        self.success_up = success_up
        self.success_down = success_down
        self._current_difficulty: float = 0.0
        self._level: int = 0
        self._history: deque = deque(maxlen=CURRICULUM_WINDOW_SIZE)
        self._stages: List[Dict[str, Any]] = []
        self._consecutive_passes: int = 0
        self._consecutive_fails: int = 0
        self._lock = threading.RLock()
        self._stage_callbacks: Dict[int, List[Callable]] = {}

    def define_stages(self, stages: List[Dict[str, Any]]) -> None:
        self._stages = stages
        if stages:
            self._current_difficulty = 0.0
            self._level = 0

    def register_callback(self, difficulty_level: int,
                           fn: Callable[[int, float], None]) -> None:
        if difficulty_level not in self._stage_callbacks:
            self._stage_callbacks[difficulty_level] = []
        self._stage_callbacks[difficulty_level].append(fn)

    def record(self, task: str, success: bool,
               score: float = 0.5,
               metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        entry = CurriculumEntry(
            task=task,
            difficulty=self._current_difficulty,
            success=success,
            score=score,
            timestamp=time.time(),
            metadata=metadata or {},
        )
        with self._lock:
            self._history.append(entry)
            if success:
                self._consecutive_passes += 1
                self._consecutive_fails = 0
            else:
                self._consecutive_fails += 1
                self._consecutive_passes = 0
            self._adjust_difficulty()
            result = {
                "success": success,
                "difficulty": round(self._current_difficulty, 2),
                "level": self._level,
                "stage": self._current_stage_name(),
                "should_advance": self._should_advance(),
                "should_regress": self._should_regress(),
            }
        self._fire_callbacks()
        return result

    def _adjust_difficulty(self) -> None:
        recent = list(self._history)[-self.patience:]
        if len(recent) < self.patience:
            return
        if self._should_advance():
            old_level = self._level
            self._current_difficulty = min(
                self.difficulty_max,
                self._current_difficulty + 1.0)
            if self._stages:
                self._level = min(len(self._stages) - 1,
                                  int(self._current_difficulty))
            if self._level != old_level:
                logger.info("Curriculum advance: level %d → %d (difficulty %.1f)",
                             old_level, self._level, self._current_difficulty)
            self._consecutive_passes = 0
            self._consecutive_fails = 0
        elif self._should_regress():
            old_level = self._level
            self._current_difficulty = max(0.0, self._current_difficulty - 1.0)
            if self._stages:
                self._level = max(0, int(self._current_difficulty))
            if self._level != old_level:
                logger.info("Curriculum regress: level %d → %d (difficulty %.1f)",
                             old_level, self._level, self._current_difficulty)
            self._consecutive_passes = 0
            self._consecutive_fails = 0

    def _should_advance(self) -> bool:
        if self._consecutive_passes < self.patience:
            return False
        recent = list(self._history)[-self.patience:]
        success_rate = sum(1 for e in recent if e.success) / len(recent)
        return success_rate >= self.success_up

    def _should_regress(self) -> bool:
        if self._consecutive_fails < self.patience:
            return False
        recent = list(self._history)[-self.patience:]
        success_rate = sum(1 for e in recent if e.success) / len(recent)
        return success_rate <= self.success_down

    def _current_stage_name(self) -> str:
        if not self._stages or self._level >= len(self._stages):
            return "stage_unknown"
        return self._stages[self._level].get("name", f"stage_{self._level}")

    def _fire_callbacks(self) -> None:
        callbacks = self._stage_callbacks.get(self._level, [])
        for cb in callbacks:
            try:
                cb(self._level, self._current_difficulty)
            except Exception as e:
                logger.debug("Curriculum callback failed: %s", e)

    @property
    def current_difficulty(self) -> float:
        return self._current_difficulty

    @property
    def current_level(self) -> int:
        return self._level

    def difficulty_label(self) -> str:
        idx = min(int(self._current_difficulty),
                  len(DifficultyLevel.__members__) - 1)
        return list(DifficultyLevel.__members__.keys())[idx]

    def complexity_factor(self, base_complexity: float = 1.0) -> float:
        return base_complexity * (1.0 + self._current_difficulty * 0.3)

    def should_include_sample(self, sample_difficulty: float,
                                tolerance: float = 1.5) -> bool:
        diff = abs(sample_difficulty - self._current_difficulty)
        return diff <= tolerance

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            recent = list(self._history)[-self.patience:] if self._history else []
            success_rate = sum(1 for e in recent if e.success) / max(1, len(recent))
            total_entries = len(self._history)
            total_success = sum(1 for e in self._history if e.success)
            return {
                "difficulty": round(self._current_difficulty, 2),
                "level": self._level,
                "difficulty_label": self.difficulty_label(),
                "recent_success_rate": round(success_rate, 3),
                "total_entries": total_entries,
                "overall_success_rate": round(total_success / max(1, total_entries), 3),
                "consecutive_passes": self._consecutive_passes,
                "consecutive_fails": self._consecutive_fails,
            }

    def reset(self) -> None:
        with self._lock:
            self._current_difficulty = 0.0
            self._level = 0
            self._history.clear()
            self._consecutive_passes = 0
            self._consecutive_fails = 0


def _demo():
    print("""
╔══════════════════════════════════════════════════════╗
║   🎓 知识蒸馏 + 📈 课程学习 Demo                       ║
║                                                      ║
║   ① 自蒸馏: 父代软标签平滑子代输出                      ║
║   ② 跨Agent蒸馏: 记忆延续到新实例                       ║
║   ③ 课程学习: 简单→困难渐进训练                          ║
╚══════════════════════════════════════════════════════╝
""")

    def section(t):
        return print(f"\n─ {t} ─")

    section("① 知识蒸馏: 父代→子代自蒸馏")
    kd = KnowledgeDistiller(embedding_dim=64, temperature=2.0, alpha=0.7)

    def teacher_fn(x):
        return np.array([0.9, 0.05, 0.025, 0.015, 0.01], dtype=np.float32)

    kd.register_teacher("Alice_v1", teacher_fn)

    parent = np.array([0.8, 0.1, 0.05, 0.03, 0.02])
    child = np.array([0.6, 0.2, 0.1, 0.07, 0.03])

    skill = kd.self_distill("Alice_v1", "food_preference", parent, child)
    print(f"  蒸馏技能: {skill.skill_id} concept={skill.concept}")
    print(f"  软标签分布: {skill.soft_labels[:5]}")
    print(f"  置信度: {skill.confidence}")

    retrieved = kd.transfer_to("Alice_v1", "food_preference")
    print(f"  检索已有技能: concept={retrieved.concept} confidence={retrieved.confidence}")

    section("② 跨Agent蒸馏: 教师→新Agent")
    kd.register_teacher("Bob_expert", lambda x: np.array(
        [0.1, 0.05, 0.7, 0.1, 0.05], dtype=np.float32))
    kd.register_student("Charlie_novice", {"age": 0, "skills": []})

    skill2 = kd.distill_concept(
        "Bob_expert", "Charlie_novice",
        "kernel_code", np.array([0.2, 0.1, 0.5, 0.15, 0.05]), confidence=0.85)
    if skill2:
        print(f"  蒸馏给Charlie: {skill2.skill_id} concept={skill2.concept}")

    top = kd.get_top_skills("Charlie_novice")
    print(f"  Charlie可获得的技能: {len(top)} 个")

    section("③ 课程学习: 0→7级难度渐进")
    cs = CurriculumScheduler(patience=3, difficulty_max=7)

    stages = [
        {"name": "trivial", "min_score": 0.0},
        {"name": "beginner", "min_score": 0.15},
        {"name": "novice", "min_score": 0.3},
        {"name": "intermediate", "min_score": 0.45},
        {"name": "advanced", "min_score": 0.6},
        {"name": "expert", "min_score": 0.75},
        {"name": "master", "min_score": 0.88},
    ]
    cs.define_stages(stages)

    print(f"  初始: {cs.difficulty_label()} (difficulty={cs.current_difficulty})")

    for epoch in range(4):
        difficulty_before = cs.current_difficulty
        label_before = cs.difficulty_label()
        results = []
        for _ in range(8):
            success = np.random.rand() > 0.25
            score = np.random.rand()
            r = cs.record(f"task_e{epoch}", success, score)
            results.append(r["success"])

        stats = cs.get_stats()
        result_sum = sum(results)
        arrow = "⬆" if cs.current_difficulty > difficulty_before else (
            "⬇" if cs.current_difficulty < difficulty_before else "→")
        print(f"  Epoch {epoch}: {result_sum}/8 passed → "
              f"{label_before} {arrow} {cs.difficulty_label()} "
              f"| 胜率={stats['recent_success_rate']:.0%}")

    print(f"\n  最终: level={cs.current_level} {cs.difficulty_label()} "
          f"overall={cs.get_stats()['overall_success_rate']:.0%}")

    section("④ 复杂度过滤")
    cs2 = CurriculumScheduler()
    for d in [1.0, 1.5, 3.0, 5.0]:
        kept = cs2.should_include_sample(d, tolerance=1.0)
        print(f"  difficulty={d} → {'✅ 放入训练' if kept else '❌ 跳过'}")

    print(f"\n📊 KD stats: {kd.get_stats()}")
    print(f"📊 CS stats: {cs.get_stats()}")
    print("\n✅ 蒸馏+课程 Demo 完成")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    _demo()
