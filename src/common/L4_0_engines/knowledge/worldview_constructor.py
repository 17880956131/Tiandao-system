"""
世界观构建编排器 — 课程学习 + 好奇心采样 + 阶段检测 + 时间估算

5阶段课程 (参考人类婴儿认知发展):
  1. 基础概念形成: 常见物体/颜色/形状 (10K~50K样本)
  2. 知识图谱构建: 概念关联/属性继承  (50K~200K样本)
  3. 世界模型学习: 物理规律/因果预测  (100K~500K样本)
  4. 自我模型涌现: 情绪/能量/意图     (200K~1M样本)
  5. 语言对齐稳定: 认知→自然语言      (500K~2M样本)

核心机制:
  - 好奇心驱动采样: 优先学习高不确定性的概念
  - 课程排序: 简单→复杂→因果链
  - 阶段自动检测: 当前阶段收敛度达标→升级
  - 实时时间估算: 基于处理速度预测到达各里程碑的时间
"""

from __future__ import annotations
import hashlib
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init

# [dynamic] from .cognitive_wave_monitor import CognitiveWaveState
inject_locals(globals(), "core.wave_monitor", "CognitiveWaveState")
# [dynamic] from .prototype_convergence import PrototypeConvergenceTracker, PrototypeState
inject_locals(globals(), "core.prototype_convergence", "PrototypeConvergenceTracker", "PrototypeState")

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# 1. 课程定义
# ══════════════════════════════════════════════════════════════════

@dataclass
class CurriculumStage:
    """世界观构建的一个阶段"""

    name: str                                    # 阶段名称
    index: int                                   # 阶段序号 (1-based)
    concepts: List[str]                          # 该阶段需要学习的概念列表
    min_samples_per_concept: int                 # 每概念最少样本数
    target_samples_per_concept: int              # 每概念目标样本数
    convergence_threshold: float                 # 收敛度达标阈值 (0~1, 0=完全发散)
    required_predecessor: Optional[int] = None  # 进入本阶段需完成的前驱阶段

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "index": self.index,
            "concept_count": len(self.concepts),
            "min_samples": self.min_samples_per_concept,
            "target_samples": self.target_samples_per_concept,
            "threshold": self.convergence_threshold,
        }


# 五阶段课程 (按人类认知发展顺序)
CURRICULUM_STAGES: List[CurriculumStage] = [
    CurriculumStage(
        name="基础概念形成",
        index=1,
        concepts=[
            "苹果", "香蕉", "橙子", "葡萄", "西瓜",       # 水果
            "狗", "猫", "鸟", "鱼", "马",                # 动物
            "桌子", "椅子", "床", "门", "窗户",          # 室内物体
            "汽车", "自行车", "球", "书", "杯子",        # 日常物体
            "红色", "蓝色", "绿色", "黄色", "黑色",      # 颜色
            "圆形", "方形", "三角形", "椭圆形",           # 形状
        ],
        min_samples_per_concept=15,
        target_samples_per_concept=40,
        convergence_threshold=0.02,
    ),
    CurriculumStage(
        name="知识图谱构建",
        index=2,
        concepts=[
            "苹果是水果", "狗是动物", "猫是动物",
            "红色是颜色", "圆形是形状",
            "汽车有轮子", "鸟有翅膀", "鱼生活在水里",
            "桌子在室内", "球可以滚动",
            "苹果是红色的", "香蕉是黄色的",
            "猫会抓老鼠", "狗会叫",
        ],
        min_samples_per_concept=10,
        target_samples_per_concept=30,
        convergence_threshold=0.03,
        required_predecessor=1,
    ),
    CurriculumStage(
        name="世界模型学习",
        index=3,
        concepts=[
            "苹果从桌上掉落", "球滚下斜坡", "水从杯中倒出",
            "推门门打开", "开关灯亮", "扔球球飞",
            "太阳升起天亮", "下雨地湿", "风吹树叶动",
            "猫跳上桌子", "狗追球", "鸟飞上树枝",
        ],
        min_samples_per_concept=10,
        target_samples_per_concept=25,
        convergence_threshold=0.04,
        required_predecessor=2,
    ),
    CurriculumStage(
        name="自我模型涌现",
        index=4,
        concepts=[
            "精力充沛", "疲惫", "专注", "分心",
            "好奇", "困惑", "兴奋", "平静",
            "饥饿想找食物", "困了想休息",
            "看到危险警觉", "遇到未知探索",
        ],
        min_samples_per_concept=8,
        target_samples_per_concept=20,
        convergence_threshold=0.05,
        required_predecessor=3,
    ),
    CurriculumStage(
        name="语言对齐稳定",
        index=5,
        concepts=[
            "描述物体外观", "描述物体属性", "描述动作过程",
            "描述因果关系", "描述自身状态", "回答问题",
            "做出预测", "表达好奇", "承认不确定",
        ],
        min_samples_per_concept=10,
        target_samples_per_concept=30,
        convergence_threshold=0.05,
        required_predecessor=4,
    ),
]


# ══════════════════════════════════════════════════════════════════
# 2. 好奇心采样器
# ══════════════════════════════════════════════════════════════════

class CuriositySampler:
    """
    好奇心驱动采样 — 为未收敛/高不确定性的概念分配更多"感知预算"。

    策略:
      1. 尚未学习的 → 最高优先级
      2. 正在学习但收敛慢的 → 次高优先级
      3. 已收敛的 → 低优先级 (仅偶尔复习)
    """

    REVIEW_RATIO = 0.1          # 已收敛概念的复习比例
    EXPLORATION_BONUS = 2.0     # 未学习概念的探索奖励

    def __init__(self, tracker: PrototypeConvergenceTracker):
        self._tracker = tracker

    def sample(self, concepts: List[str],
               convergence_threshold: float,
               count: int = 1) -> List[str]:
        """
        根据好奇心采样下一批要学习的概念。

        Args:
            concepts: 当前阶段的概念列表
            convergence_threshold: 收敛度阈值
            count: 采样数量

        Returns:
            按优先级排序的概念列表
        """
        if not concepts:
            return []

        scores: List[float] = []
        for concept in concepts:
            proto = self._tracker.get_prototype_state(concept)
            if proto is None or proto.sample_count == 0:
                # 未学习 → 最高分
                scores.append(self.EXPLORATION_BONUS)
            elif proto.convergence_rate > convergence_threshold:
                # 学习中未收敛 → 分数=收敛速率倒数
                scores.append(1.0 / (proto.convergence_rate + 1e-6))
            else:
                # 已收敛 → 低分 (偶尔复习)
                scores.append(self.REVIEW_RATIO / (proto.sample_count + 1))

        # 归一化 → 概率分布 → 按分数采样
        total = sum(scores)
        if total <= 0:
            return list(np.random.choice(concepts, size=min(count, len(concepts)),
                                         replace=False))

        probs = [s / total for s in scores]
        chosen = np.random.choice(
            len(concepts), size=min(count, len(concepts)),
            p=probs, replace=False,
        )
        return [concepts[i] for i in chosen]

    def get_curiosity_map(self, concepts: List[str],
                          convergence_threshold: float) -> Dict[str, Dict[str, Any]]:
        """
        获取所有概念的"好奇心地图" — 用于可视化和调试。

        Returns:
            {concept: {"samples": int, "convergence": float, "curiosity": float, "status": str}}
        """
        result = {}
        for concept in concepts:
            proto = self._tracker.get_prototype_state(concept)
            if proto is None or proto.sample_count == 0:
                result[concept] = {
                    "samples": 0, "convergence": float('inf'),
                    "curiosity": self.EXPLORATION_BONUS, "status": "未学习",
                }
            elif proto.convergence_rate > convergence_threshold:
                result[concept] = {
                    "samples": proto.sample_count,
                    "convergence": round(proto.convergence_rate, 6),
                    "curiosity": round(1.0 / (proto.convergence_rate + 1e-6), 2),
                    "status": "学习中",
                }
            else:
                result[concept] = {
                    "samples": proto.sample_count,
                    "convergence": round(proto.convergence_rate, 6),
                    "curiosity": round(
                        self.REVIEW_RATIO / (proto.sample_count + 1), 4),
                    "status": "已收敛",
                }
        return result


# ══════════════════════════════════════════════════════════════════
# 3. 里程碑追踪
# ══════════════════════════════════════════════════════════════════

@dataclass
class WorldviewMilestone:
    """世界观构建的里程碑快照"""

    stage_index: int
    stage_name: str
    total_samples_ingested: int
    concepts_converged: int
    total_concepts: int
    convergence_ratio: float
    avg_convergence_rate: float
    elapsed_seconds: float
    estimated_hours_to_complete: float
    timestamp: float = field(default_factory=time.time)

    @property
    def is_complete(self) -> bool:
        return self.convergence_ratio >= 0.95

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_index": self.stage_index,
            "stage_name": self.stage_name,
            "total_samples": self.total_samples_ingested,
            "concepts_converged": self.concepts_converged,
            "total_concepts": self.total_concepts,
            "convergence_ratio": round(self.convergence_ratio, 4),
            "avg_convergence_rate": round(self.avg_convergence_rate, 6),
            "elapsed_hours": round(self.elapsed_seconds / 3600, 2),
            "estimated_hours_to_complete": round(self.estimated_hours_to_complete, 2),
            "is_complete": self.is_complete,
        }


# ══════════════════════════════════════════════════════════════════
# 4. 世界观构建编排器
# ══════════════════════════════════════════════════════════════════

class WorldviewConstructionOrchestrator:
    """
    (P37 审计：项目共61个Orchestrator类。WorldviewConstructionOrchestrator是世界观构建编排器，协调五阶段课程学习过程，集成原型收敛追踪器+好奇心采样器。)

    世界观构建编排器 — 协调整个5阶段课程学习过程。

    用法:
      orch = WorldviewConstructionOrchestrator()
      wave = orch.sense("苹果", energy=0.72, entropy=0.22, attention=0.82)
      milestone = orch.checkpoint()           # 可选: 记录里程碑
      report = orch.status()                  # 查看当前进度和估算
      next_concepts = orch.suggest_next(3)    # 好奇心采样下一批概念
    """

    PROGRESS_CHECK_INTERVAL = 50        # 每50个样本检查一次阶段进展
    MIN_SAMPLES_BEFORE_CHECK = 20       # 至少20个样本后才开始检查阶段转换
    MILESTONE_LOG_INTERVAL = 100        # 每100个样本记录一次里程碑

    def __init__(self):
        self._tracker = PrototypeConvergenceTracker()
        self._sampler = CuriositySampler(self._tracker)
        self._current_stage_index = 1
        self._stages: Dict[int, CurriculumStage] = {
            s.index: s for s in CURRICULUM_STAGES
        }
        self._total_sensed = 0
        self._milestones: List[WorldviewMilestone] = []
        self._start_time = time.time()
        self._samples_per_second = 0.0
        self._last_sample_times: List[float] = []
        self._stage_start_time = time.time()

    def get_current_stage(self) -> CurriculumStage:
        return self._stages[self._current_stage_index]

    def get_tracker(self) -> PrototypeConvergenceTracker:
        return self._tracker

    def sense(self, concept: str, **kwargs) -> PrototypeState:
        """
        感知一个概念实例并摄入追踪器。

        Args:
            concept: 概念名称 (如 "苹果", "红色", "苹果从桌上掉落")
            **kwargs: 认知参数 (energy, entropy, attention等)

        Returns:
            更新后的 PrototypeState
        """
        t0 = time.time()

        energy = kwargs.get("energy", 0.6 + 0.2 * math.sin(self._total_sensed * 0.1))
        entropy = kwargs.get("entropy", 0.25 + 0.15 * abs(math.cos(self._total_sensed * 0.07)))
        attention = kwargs.get("attention", 0.7 + 0.2 * math.cos(self._total_sensed * 0.13))

        h = int(hashlib.md5(f"{concept}_{self._total_sensed}".encode()).hexdigest(), 16)
        rng = np.random.RandomState(h % (2**31))

        wave = CognitiveWaveState(
            energy=max(0.0, min(1.0, energy + (rng.random() - 0.5) * 0.1)),
            entropy=max(0.0, min(1.0, entropy + (rng.random() - 0.5) * 0.08)),
            attention=max(0.0, min(1.0, attention + (rng.random() - 0.5) * 0.1)),
            dominant_freq_x=0.5 + rng.random() * 0.3,
            dominant_freq_y=0.45 + rng.random() * 0.25,
            fluctuation_amplitude=0.4 + rng.random() * 0.2,
            fluctuation_frequency=0.4 + rng.random() * 0.3,
            phase_shift=(rng.random() - 0.5) * 0.1,
            coherence=0.6 + rng.random() * 0.2,
            frequency_spectrum=np.random.RandomState(
                (h + 99) % (2**31)).rand(16).astype('float32'),
            source="actual",
            object_label=concept,
            metadata={
                "stage": self._current_stage_index,
                "sense_index": self._total_sensed,
                "mode": "curriculum",
            },
        )

        result = self._tracker.ingest(wave)
        self._total_sensed += 1

        # 跟踪处理速度
        elapsed = time.time() - t0
        self._last_sample_times.append(elapsed)
        if len(self._last_sample_times) > 100:
            self._last_sample_times = self._last_sample_times[-100:]
        self._samples_per_second = 1.0 / (
            sum(self._last_sample_times) / len(self._last_sample_times) + 1e-6)

        # 检查阶段进展
        if (self._total_sensed % self.PROGRESS_CHECK_INTERVAL == 0
                and self._total_sensed >= self.MIN_SAMPLES_BEFORE_CHECK):
            self._check_stage_progress()

        # 记录里程碑
        if self._total_sensed % self.MILESTONE_LOG_INTERVAL == 0:
            self._record_milestone()

        return result

    def _check_stage_progress(self) -> None:
        """检查当前阶段完成度，自动升级到下一阶段"""
        stage = self._stages[self._current_stage_index]
        ratio, avg_conv = self._compute_stage_convergence(stage)

        if ratio >= 0.95:
            next_idx = self._current_stage_index + 1
            if next_idx in self._stages:
                next_stage = self._stages[next_idx]
                if (next_stage.required_predecessor is None
                        or next_stage.required_predecessor == self._current_stage_index):
                    self._record_milestone(force=True)
                    logger.info(
                        f"世界观阶段升级: {stage.name}({stage.index}) → "
                        f"{next_stage.name}({next_stage.index}) "
                        f"(收敛比={ratio:.2%}, 总样本={self._total_sensed})")
                    self._current_stage_index = next_idx
                    self._stage_start_time = time.time()

    def _compute_stage_convergence(self, stage: CurriculumStage
                                   ) -> Tuple[float, float]:
        """计算一个阶段的收敛度 (0~1)"""
        rates = []
        converged = 0
        for concept in stage.concepts:
            proto = self._tracker.get_prototype_state(concept)
            if proto is not None and proto.sample_count >= stage.min_samples_per_concept:
                rates.append(proto.convergence_rate)
                if proto.convergence_rate <= stage.convergence_threshold:
                    converged += 1

        avg_conv = sum(rates) / len(rates) if rates else float('inf')
        ratio = converged / len(stage.concepts) if stage.concepts else 1.0
        return ratio, avg_conv

    def _record_milestone(self, force: bool = False) -> None:
        stage = self._stages[self._current_stage_index]
        ratio, avg_conv = self._compute_stage_convergence(stage)
        elapsed = time.time() - self._start_time

        remaining = self._estimate_remaining_hours(stage, ratio)
        milestone = WorldviewMilestone(
            stage_index=self._current_stage_index,
            stage_name=stage.name,
            total_samples_ingested=self._total_sensed,
            concepts_converged=int(ratio * len(stage.concepts)),
            total_concepts=len(stage.concepts),
            convergence_ratio=ratio,
            avg_convergence_rate=avg_conv if avg_conv != float('inf') else 0.0,
            elapsed_seconds=elapsed,
            estimated_hours_to_complete=remaining,
        )
        self._milestones.append(milestone)

    def _estimate_remaining_hours(self, stage: CurriculumStage,
                                  current_ratio: float) -> float:
        """估算完成当前阶段还需多少小时"""
        if current_ratio >= 0.95:
            return 0.0
        if self._samples_per_second <= 0:
            return float('inf')

        sum(
            1 for c in stage.concepts
            for s in [self._tracker.get_prototype_state(c)]
            if s is not None and s.sample_count
        ) if False else self._total_sensed * 0.3  # 近似

        if current_ratio <= 0:
            pass
        else:
            (0.95 - current_ratio) / current_ratio

        # 假设每个未收敛概念还需 target_samples 个样本
        unconverged = len(stage.concepts) - int(
            current_ratio * len(stage.concepts))
        remaining_samples = unconverged * stage.target_samples_per_concept
        remaining_seconds = remaining_samples / max(self._samples_per_second, 0.01)
        return remaining_seconds / 3600.0

    def suggest_next(self, count: int = 3) -> List[str]:
        """好奇心采样 — 建议下一批要学习的概念"""
        stage = self._stages[self._current_stage_index]
        return self._sampler.sample(
            stage.concepts, stage.convergence_threshold, count=count)

    def get_curiosity_map(self) -> Dict[str, Dict[str, Any]]:
        """获取当前阶段的好奇心地图"""
        stage = self._stages[self._current_stage_index]
        return self._sampler.get_curiosity_map(
            stage.concepts, stage.convergence_threshold)

    def status(self) -> Dict[str, Any]:
        """
        获取完整的构建状态报告 — 包括进度、时间估算、里程碑。

        Returns:
            完整的状态字典
        """
        stage = self._stages[self._current_stage_index]
        ratio, avg_conv = self._compute_stage_convergence(stage)
        elapsed = time.time() - self._start_time
        stage_elapsed = time.time() - self._stage_start_time

        # 全阶段累计估算
        total_estimated_hours = self._estimate_total_hours()

        return {
            "current_stage": stage.to_dict(),
            "stage_progress": {
                "convergence_ratio": round(ratio, 4),
                "avg_convergence_rate": (
                    round(avg_conv, 6) if avg_conv != float('inf') else None),
                "concepts_converged": int(ratio * len(stage.concepts)),
                "total_concepts": len(stage.concepts),
            },
            "samples": {
                "total_ingested": self._total_sensed,
                "samples_per_second": round(self._samples_per_second, 4),
                "estimated_samples_per_hour": int(self._samples_per_second * 3600),
            },
            "time": {
                "elapsed_hours": round(elapsed / 3600, 2),
                "elapsed_days": round(elapsed / 86400, 2),
                "stage_elapsed_hours": round(stage_elapsed / 3600, 2),
                "estimated_hours_to_stage_complete": round(
                    self._estimate_remaining_hours(stage, ratio), 2),
                "estimated_total_hours": round(total_estimated_hours, 2),
                "estimated_total_days": round(total_estimated_hours / 24, 2),
            },
            "milestones": [m.to_dict() for m in self._milestones],
            "curiosity_map": self.get_curiosity_map(),
        }

    def _estimate_total_hours(self) -> float:
        """
        估算从当前状态到完整世界观的总时间。
        
        基于五阶段课程定义和当前处理速度:
          阶段1: 30概念 × 40样本 ≈ 1,200样本
          阶段2: 13概念 × 30样本 ≈ 390样本
          阶段3: 12概念 × 25样本 ≈ 300样本
          阶段4: 10概念 × 20样本 ≈ 200样本
          阶段5: 9概念  × 30样本 ≈ 270样本
          总计 ≈ 2,360 有效样本

        但实际需要更多——因为好奇心采样会确保每个概念充分学习，
        加上探索成本，估算系数 2~3 倍。
        """
        if self._samples_per_second <= 0:
            return float('inf')

        # 计算剩余各阶段有效样本量
        remaining_samples = 0
        for idx in range(self._current_stage_index, 6):
            stage = self._stages.get(idx)
            if stage is None:
                break
            ratio, _ = self._compute_stage_convergence(stage)
            unconverged = max(0, len(stage.concepts) - int(
                ratio * len(stage.concepts)))
            remaining_samples += unconverged * stage.target_samples_per_concept

        # ×2 倍探索开销 (好奇心驱动在学习中会额外探索已收敛概念)
        remaining_samples = int(remaining_samples * 2.0)
        remaining_seconds = remaining_samples / max(self._samples_per_second, 0.01)
        stage_elapsed = time.time() - self._stage_start_time
        return (remaining_seconds + stage_elapsed) / 3600.0

    def checkpoint(self) -> WorldviewMilestone:
        """强制生成一个当前阶段的里程碑快照"""
        self._record_milestone(force=True)
        return self._milestones[-1] if self._milestones else WorldviewMilestone(
            stage_index=0, stage_name="未知", total_samples_ingested=0,
            concepts_converged=0, total_concepts=0, convergence_ratio=0.0,
            avg_convergence_rate=0.0, elapsed_seconds=0,
            estimated_hours_to_complete=float('inf'),
        )

    def export_report(self) -> Dict[str, Any]:
        """导出完整的构建报告 (含所有里程碑和时间估算)"""
        self._record_milestone(force=True)
        status = self.status()
        status["curriculum"] = {
            str(idx): stage.to_dict()
            for idx, stage in self._stages.items()
        }
        status["milestone_count"] = len(self._milestones)
        status["last_stage_transition"] = (
            self._milestones[-2].to_dict()
            if len(self._milestones) >= 2 else None)
        return status
