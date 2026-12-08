# -*- coding: utf-8 -*-
"""
研究程序 — Tiandao 对标 autoresearch program.md 的配置驱动版本
=============================================================

从 Karpathy autoresearch 吸收的核心范式:

  autoresearch:  program.md  → 外部 Agent 读取 → 修改 train.py → 训练 → 评估
  Tiandao:       research_program.yaml → RSIOrchestrator 读取 → 进化架构 → 沙盒 → 评分

关键区别:
  autoresearch: program.md 是人类用自然语言写给外部 AI Agent 的指令
  Tiandao:      research_program.yaml 是配置驱动的结构化研究议程，
                 可被系统自动解析执行，也可被人类编辑

程序包含:
  1. 研究目标 (goal)
  2. 目标层 (target_layers)
  3. 约束条件 (constraints): 模块数/时间预算/风险等级/核心模块保护
  4. 变异偏好 (mutation_preferences): ADD/REMOVE/SWAP/TUNE/REWIRE 的概率
  5. 评分权重 (score_weights): 有效性/新颖度/紧凑度/多样性的权重
  6. 审查要求 (review_policy): auto/on_change/manual
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)


class ReviewPolicy(Enum):
    AUTO = "auto"           # 全自动, 不等待人类审查
    ON_CHANGE = "on_change" # 模块数变化时等待审查
    MANUAL = "manual"       # 全部等待审查


@dataclass
class MutationPreferences:
    p_add: float = 0.20
    p_remove: float = 0.15
    p_swap: float = 0.20
    p_tune: float = 0.30
    p_rewire: float = 0.15

    def normalize(self):
        total = self.p_add + self.p_remove + self.p_swap + self.p_tune + self.p_rewire
        if total <= 0:
            return
        self.p_add /= total
        self.p_remove /= total
        self.p_swap /= total
        self.p_tune /= total
        self.p_rewire /= total


@dataclass
class ScoreWeights:
    w_validity: float = 0.5
    w_novelty: float = 0.2
    w_compactness: float = 0.15
    w_diversity: float = 0.15


@dataclass
class Constraints:
    min_modules_per_layer: int = 2
    max_modules_per_layer: int = 20
    core_layers_protected: List[str] = field(default_factory=lambda: ["cognition", "execution"])
    max_module_change: int = 5           # 单代最大模块变化数
    risk_level_max: str = "medium"       # low/medium/high


@dataclass
class ResearchProgram:
    """研究程序 — Tiandao 的 program.md

    对标 autoresearch program.md 自然语言指令:
      "Try increasing model depth to 12 while decreasing batch size.
       Run 5-minute experiments. Keep if val_bpb improves > 0.01."

    Tiandao 结构化等价:
      target_layers: ["cognition"]
      constraints.max_module_change: 5
      time_budget_minutes: 5
      score_improvement_threshold: 0.01
    """
    name: str = "default_research_program"
    description: str = ""
    version: str = "1.0"

    # 研究目标
    goal: str = "optimize architecture for better coherence and lower drift"

    # 目标层: 空列表 = 全层优化, 指定 = 只优化这些层
    target_layers: List[str] = field(default_factory=list)

    # 时间预算 (对标 autoresearch 5 分钟)
    time_budget_minutes: float = 5.0

    # 约束
    constraints: Constraints = field(default_factory=Constraints)

    # 变异偏好
    mutation_preferences: MutationPreferences = field(default_factory=MutationPreferences)

    # 评分权重
    score_weights: ScoreWeights = field(default_factory=ScoreWeights)

    # 审查策略
    review_policy: ReviewPolicy = ReviewPolicy.ON_CHANGE

    # 评分改善阈值 (对标 autoresearch "improves > 0.01")
    score_improvement_threshold: float = 0.01

    # 种群参数
    population_size: int = 20
    top_k: int = 5

    # 最大连续无改进代数 (提前停止)
    stagnation_limit: int = 10

    # 导出目录
    export_dir: str = "data/exports/experiments/"

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "research_program": {
                "name": self.name,
                "description": self.description,
                "version": self.version,
                "goal": self.goal,
                "target_layers": self.target_layers or ["all"],
                "time_budget_minutes": self.time_budget_minutes,
                "constraints": {
                    "min_modules_per_layer": self.constraints.min_modules_per_layer,
                    "max_modules_per_layer": self.constraints.max_modules_per_layer,
                    "core_layers_protected": self.constraints.core_layers_protected,
                    "max_module_change": self.constraints.max_module_change,
                    "risk_level_max": self.constraints.risk_level_max,
                },
                "mutation_preferences": {
                    "p_add": self.mutation_preferences.p_add,
                    "p_remove": self.mutation_preferences.p_remove,
                    "p_swap": self.mutation_preferences.p_swap,
                    "p_tune": self.mutation_preferences.p_tune,
                    "p_rewire": self.mutation_preferences.p_rewire,
                },
                "score_weights": {
                    "w_validity": self.score_weights.w_validity,
                    "w_novelty": self.score_weights.w_novelty,
                    "w_compactness": self.score_weights.w_compactness,
                    "w_diversity": self.score_weights.w_diversity,
                },
                "review_policy": self.review_policy.value,
                "score_improvement_threshold": self.score_improvement_threshold,
                "population_size": self.population_size,
                "top_k": self.top_k,
                "stagnation_limit": self.stagnation_limit,
                "export_dir": self.export_dir,
            }
        }
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
        logger.info("[ResearchProgram] 保存到 %s", path)

    @classmethod
    def load(cls, path: str) -> Optional["ResearchProgram"]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning("[ResearchProgram] 加载失败: %s", e)
            return None

        rp = data.get("research_program", data)
        return cls(
            name=rp.get("name", "loaded_program"),
            description=rp.get("description", ""),
            version=rp.get("version", "1.0"),
            goal=rp.get("goal", ""),
            target_layers=(
                rp.get("target_layers", [])
                if rp.get("target_layers") != ["all"]
                else []
            ),
            time_budget_minutes=float(rp.get("time_budget_minutes", 5.0)),
            constraints=Constraints(**rp.get("constraints", {})),
            mutation_preferences=MutationPreferences(**rp.get("mutation_preferences", {})),
            score_weights=ScoreWeights(**rp.get("score_weights", {})),
            review_policy=ReviewPolicy(rp.get("review_policy", "on_change")),
            score_improvement_threshold=float(rp.get("score_improvement_threshold", 0.01)),
            population_size=int(rp.get("population_size", 20)),
            top_k=int(rp.get("top_k", 5)),
            stagnation_limit=int(rp.get("stagnation_limit", 10)),
            export_dir=rp.get("export_dir", "data/exports/experiments/"),
        )

    @classmethod
    def create_default(cls) -> "ResearchProgram":
        """对标 autoresearch 自带的基础 program.md"""
        return cls(
            name="tiandao_default",
            description="Tiandao 默认研究程序 — 对标 autoresearch 基础 program.md",
            goal="优化 8 层架构的模块组合: 提高相干性 + 降低漂移 + 保持紧凑",
            time_budget_minutes=5.0,
            constraints=Constraints(max_module_change=3, risk_level_max="medium"),
        )

    def to_prompt_text(self) -> str:
        """生成人类可读的研究指令 — 对标 autoresearch program.md 的自然语言

        这可以显示在 DualAgentWorkSpace 中，让用户知道当前的"研究议程"。
        """
        lines = [
            f"# 研究程序: {self.name}",
            f"目标: {self.goal}",
            "",
            "## 参数",
            f"- 时间预算: {self.time_budget_minutes} 分钟/代",
            f"- 种群大小: {self.population_size} 个体/代",
            f"- 改善阈值: {self.score_improvement_threshold}",
            f"- 审查策略: {self.review_policy.value}",
            "",
            "## 约束",
            f"- 每层模块: {self.constraints.min_modules_per_layer} ~ {self.constraints.max_modules_per_layer}",
            f"- 保护层: {self.constraints.core_layers_protected}",
            f"- 最大变化: {self.constraints.max_module_change} 模块/代",
            "",
            "## 评分权重",
            f"- 有效性: {self.score_weights.w_validity:.0%}",
            f"- 新颖度: {self.score_weights.w_novelty:.0%}",
            f"- 紧凑度: {self.score_weights.w_compactness:.0%}",
            f"- 多样性: {self.score_weights.w_diversity:.0%}",
        ]
        if self.target_layers:
            lines.insert(2, f"- 目标层: {self.target_layers}")
        return "\n".join(lines)


__all__ = [
    "ResearchProgram", "Constraints", "MutationPreferences",
    "ScoreWeights", "ReviewPolicy",
]
