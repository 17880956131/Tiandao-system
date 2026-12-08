# -*- coding: utf-8 -*-
"""
TTT设计原则验证器 — ViT³六原则融入 Tiandao 验证层
=====================================================

对标 ViT³ (CVPR 2026 Oral) 系统实证研究提炼的六大设计原则:

  原则 1 (线性内层模型):      Inner model 应为线性/半线性模型
  原则 2 (测试时内训练):      在线梯度更新优于固定权重
  原则 3 (Pre-norm):         层归一化应在注意力/MLP之前
  原则 4 (多头并行):          多个独立 TTT 头并行
  原则 5 (序列长度自适应):    不同长度采用不同 inner model 容量
  原则 6 (初始化策略):        合理初始化对 TTT 收敛至关重要

Tiandao 应用:
  - SandboxModuleValidator 增强: 六原则作为架构评分的辅助维度
  - ArchitectureEvolver 引导: 变异方向偏向符合六原则的架构
  - MooreEvalPipeline: 原则 3 (pre-norm) 作为正确性检验

用法:
  validator = TTTDesignValidator()
  score = validator.evaluate_module_design(module_instance)
  # score 基于六原则的满足程度
"""

from __future__ import annotations

from common.L3_0_base import BaseModule
import logging
import re
from typing import Any, Dict, List, Optional, Set

import numpy as np

logger = logging.getLogger(__name__)


class DesignPrincipleCheck(BaseModule):
    """单条设计原则的检查结果"""
    def __init__(self, principle_id: int, name: str,
                 description: str, weight: float = 1.0):
        self.principle_id = principle_id
        self.name = name
        self.description = description
        self.weight = weight
        self.passed = False
        self.score = 0.0
        self.detail = ""


class TTTDesignValidator(BaseModule):
    """TTT设计原则验证器 — 对标 ViT³ 六大原则

    验证器会从多个维度评估架构设计:
      1. 是否使用线性内层模型?
      2. 是否支持测试时在线训练?
      3. 是否使用 Pre-norm?
      4. 是否支持多头并行?
      5. 是否能自适应序列长度?
      6. 是否有合理的初始化策略?
    """

    PRINCIPLES = {
        1: ("线性内层模型", "Inner model应为线性/半线性, 如MLP而非复杂非线性网络"),
        2: ("测试时内训练", "允许测试时从数据中在线更新权重, 而非完全冻结"),
        3: ("Pre-norm归一化", "LayerNorm在attention/MLP之前, 而非之后"),
        4: ("多头并行设计", "多个独立的注意力头并行计算, 非单一头"),
        5: ("序列长度自适应", "对不同长度序列有不同 inner model 容量策略"),
        6: ("Truncated Normal初始化", "使用 truncated_normal 或类似策略初始化权重"),
    }

    def __init__(self):
        self._check_count = 0

    def evaluate_module_design(self, module_instance) -> Dict[str, Any]:
        """评估模块是否符合六大设计原则

        Args:
            module_instance: 被测模块实例

        Returns:
            {overall_score, principles, recommendations}
        """
        self._check_count += 1
        module_type = type(module_instance)

        checks: List[DesignPrincipleCheck] = []

        # 原则 1: 线性内层模型
        p1 = DesignPrincipleCheck(1, *self.PRINCIPLES[1])
        p1.passed, p1.detail, p1.score = self._check_linear_inner_model(module_instance)
        checks.append(p1)

        # 原则 2: 测试时内训练
        p2 = DesignPrincipleCheck(2, *self.PRINCIPLES[2])
        p2.passed, p2.detail, p2.score = self._check_inner_training(module_instance)
        checks.append(p2)

        # 原则 3: Pre-norm
        p3 = DesignPrincipleCheck(3, *self.PRINCIPLES[3])
        p3.passed, p3.detail, p3.score = self._check_pre_norm(module_instance)
        checks.append(p3)

        # 原则 4: 多头并行
        p4 = DesignPrincipleCheck(4, *self.PRINCIPLES[4])
        p4.passed, p4.detail, p4.score = self._check_multi_head(module_instance)
        checks.append(p4)

        # 原则 5: 序列自适应
        p5 = DesignPrincipleCheck(5, *self.PRINCIPLES[5])
        p5.passed, p5.detail, p5.score = self._check_sequence_adaptive(module_instance)
        checks.append(p5)

        # 原则 6: 初始化
        p6 = DesignPrincipleCheck(6, *self.PRINCIPLES[6])
        p6.passed, p6.detail, p6.score = self._check_initialization(module_instance)
        checks.append(p6)

        # 综合评分
        total = sum(c.score * c.weight for c in checks)
        max_score = sum(c.weight for c in checks)
        overall = total / max_score if max_score > 0 else 0.0

        # 未通过的原则
        failed = [c.name for c in checks if not c.passed]

        # 推荐改进
        recommendations = []
        if not p1.passed:
            recommendations.append("考虑将复杂非线性模块替换为线性/SwiGLU风格的内层模型")
        if not p3.passed:
            recommendations.append("将LayerNorm移至模块前向传播的最前端(pre-norm)")
        if not p4.passed:
            recommendations.append("将单头改为多头并行(≥4 heads)")
        if not p6.passed:
            recommendations.append("使用truncated_normal(std=0.02)或Xavier初始化权重")

        return {
            "module_name": module_type.__name__,
            "overall_score": round(overall, 4),
            "all_principles_passed": len(failed) == 0,
            "failed_principles": failed,
            "principles": {
                c.name: {
                    "passed": c.passed,
                    "score": round(c.score, 3),
                    "detail": c.detail,
                }
                for c in checks
            },
            "recommendations": recommendations,
            "n_checks": self._check_count,
        }

    def evaluate_architecture_compliance(self,
                                           architecture_config: Dict[str, Any],
                                           module_registry: Dict = None
                                           ) -> Dict[str, Any]:
        """评估整个架构配置对六大原则的遵从度

        遍历架构中的所有模块，汇总原则遵从度。
        """
        layers = self._get_layers(architecture_config)
        all_results = {}
        total_score = 0.0
        total_modules = 0

        for layer_def in layers:
            for mod in layer_def.get("modules", []):
                name = mod.get("name", "?")
                desc = mod.get("description", "")

                # 从描述/参数推断原则遵从度
                result = self._evaluate_from_description(mod)
                all_results[name] = result
                total_score += result.get("overall_score", 0)
                total_modules += 1

        avg = total_score / max(total_modules, 1)

        return {
            "average_compliance": round(avg, 4),
            "total_modules": total_modules,
            "principle_summary": {
                name: round(
                    sum(1 for r in all_results.values()
                        if r.get("principles", {}).get(name, {}).get("passed", False))
                    / max(total_modules, 1), 3
                )
                for name, _, _ in [v for v in self.PRINCIPLES.values()]
            },
            "module_results": all_results,
        }

    # ═══════════════════════════════════════════════
    #  各原则检查
    # ═══════════════════════════════════════════════

    def _check_linear_inner_model(self, instance) -> Tuple[bool, str, float]:
        """检查是否使用线性内层模型

        线性内层模型: MLP/SwiGLU/Linear 层 → 闭式解存在
        非线性内层模型: LSTM/Transformer/复杂RNN → 无闭式解
        """
        cls = type(instance)
        name_lower = cls.__name__.lower()

        # 线性关键词
        linear_keywords = [
            "linear", "mlp", "swiglu", "gate", "perceptron",
            "projection", "ttt", "attention",
        ]
        # 非线性关键词
        nonlinear_keywords = [
            "lstm", "gru", "complex", "deep_", "hierarchical",
        ]

        docs = (getattr(cls, "__doc__", "") or "").lower()
        name_score = 0.7 if any(kw in name_lower for kw in linear_keywords) else 0.3

        # 检查文档中是否有线性描述
        doc_keywords = ["线性", "mlp", "swiglu", "linear"]
        doc_score = 0.3 if any(kw in docs for kw in doc_keywords) else 0.0

        # 检查非线性
        nonlinear_hit = any(kw in docs or kw in name_lower
                           for kw in nonlinear_keywords)
        if nonlinear_hit:
            name_score *= 0.5

        score = name_score + doc_score
        passed = score > 0.5

        detail = ("线性内层模型" if passed
                  else "可能包含复杂非线性内层, 不利于闭式解")

        return passed, detail, score

    def _check_inner_training(self, instance) -> Tuple[bool, str, float]:
        """检查是否支持测试时在线训练

        检测: inner_train/inner_training/train_inner/update_weights 等方法
        """
        cls = type(instance)
        training_methods = [
            "inner_train", "train_inner_only", "inner_training",
            "test_time_train", "online_learn",
            "update_weights", "evolve", "adapt", "train_step",
            "gradient_step", "stdp_update",
        ]

        found = []
        for method in training_methods:
            if hasattr(instance, method):
                found.append(method)

        if found:
            score = min(1.0, 0.5 + 0.1 * len(found))
            return True, f"支持在线训练: {found}", score
        else:
            return False, "未找到在线训练方法", 0.2

    def _check_pre_norm(self, instance) -> Tuple[bool, str, float]:
        """检查是否使用 Pre-norm 结构"""
        cls = type(instance)

        # 检查是否有 norm 属性
        norm_attrs = []
        for attr in dir(instance):
            if "norm" in attr.lower() and not attr.startswith("_"):
                norm_attrs.append(attr)

        # 检查前向方法中 norm 是否在计算之前
        source = self._get_source(instance)
        pre_norm = False
        if source and "norm" in source:
            # 简化: 检测 norm 是否出现在前向传播的较早位置
            lines = source.split("\n")
            norm_line = -1
            compute_line = -1
            for i, line in enumerate(lines):
                if "norm" in line.lower() and "self" in line:
                    if norm_line < 0:
                        norm_line = i
                if any(kw in line for kw in ["matmul", "linear(", "@", "conv"]):
                    if compute_line < 0:
                        compute_line = i

            if norm_line >= 0 and compute_line >= 0:
                pre_norm = norm_line < compute_line

        if pre_norm:
            return True, "Pre-norm结构检测到", 1.0
        elif norm_attrs:
            return True, "存在norm属性但未确认pre-norm", 0.7
        return False, "未检测到pre-norm结构", 0.3

    def _check_multi_head(self, instance) -> Tuple[bool, str, float]:
        """检查是否支持多头并行"""
        cls = type(instance)
        attrs = dir(instance)

        multi_head_keywords = [
            "num_heads", "n_heads", "heads", "multi_head",
            "attention_heads", "parallel_heads",
        ]

        for kw in multi_head_keywords:
            for attr in attrs:
                if kw in attr.lower() and not attr.startswith("_"):
                    val = getattr(instance, attr, None)
                    if val is not None and (isinstance(val, int) and val > 1):
                        return True, f"多头并行: {attr}={val} heads", 1.0
                    elif val is not None and (isinstance(val, list) and len(val) > 1):
                        return True, f"多头并行: {len(val)} heads (list)", 1.0

        # 检查 init 参数
        init_source = self._get_init_source(instance)
        if init_source:
            for kw in multi_head_keywords:
                if kw in init_source:
                    import re as _re
                    match = _re.search(rf'{kw}\s*=\s*(\d+)', init_source)
                    if match and int(match.group(1)) > 1:
                        return True, f"多头检测: {kw}={match.group(1)}", 0.9

        return False, "未检测到多头并行结构", 0.1

    def _check_sequence_adaptive(self, instance) -> Tuple[bool, str, float]:
        """检查是否能自适应序列长度"""
        cls = type(instance)

        adaptive_keywords = [
            "window", "sliding", "dynamic", "adaptive",
            "chunk", "truncate", "pad",
        ]

        docs = (getattr(cls, "__doc__", "") or "").lower()
        source = self._get_source(instance).lower() if self._get_source(instance) else ""

        hits = sum(1 for kw in adaptive_keywords
                   if kw in docs or kw in source)
        score = min(1.0, 0.3 * hits)

        if score > 0.5:
            return True, "序列长度自适应支持", score
        return False, "固定序列长度处理", max(0.1, score)

    def _check_initialization(self, instance) -> Tuple[bool, str, float]:
        """检查初始化策略

        ViT³ 推荐: truncated_normal(std=0.02)
        """
        cls = type(instance)

        init_keywords = [
            "trunc_normal", "xavier", "kaiming", "normal",
            "init", "reset_parameters",
        ]

        source = self._get_source(instance)

        hits = []
        for kw in init_keywords:
            if source and kw in source.lower():
                hits.append(kw)
            elif hasattr(instance, kw):
                hits.append(kw)
            elif hasattr(instance, f"_{kw}"):
                hits.append(kw)

        if hits:
            return True, f"显式初始化: {hits}", min(1.0, 0.4 + 0.2 * len(hits))

        # 检查是否有构造函数中的随机初始化
        if source and "np.random" in source:
            return True, "随机初始化(无截断)", 0.5

        return False, "未检测到显式初始化策略", 0.2

    # ═══════════════════════════════════════════════
    #  辅助方法
    # ═══════════════════════════════════════════════

    def _get_source(self, instance) -> str:
        try:
            import inspect
            return inspect.getsource(type(instance))
        except Exception as e:
            logger.warning("_get_source 执行失败: %s", e)
            return ""

    def _get_init_source(self, instance) -> str:
        try:
            import inspect
            return inspect.getsource(type(instance).__init__)
        except Exception as e:
            logger.warning("_get_init_source 执行失败: %s", e)
            return ""

    def _get_layers(self, config: Dict) -> List[Dict]:
        model = config.get("model", config)
        return model.get("layers", [])

    def _evaluate_from_description(self, mod_def: Dict) -> Dict[str, Any]:
        """从模块定义描述推断原则遵从度"""
        desc = (mod_def.get("description", "") or "").lower()
        name = (mod_def.get("name", "") or "").lower()

        def _check_desc(keywords: list) -> float:
            hits = sum(1 for kw in keywords if kw in desc or kw in name)
            return min(1.0, 0.3 + 0.15 * hits)

        return {
            "overall_score": round((
                _check_desc(["linear", "swiglu", "mlp", "gate"])
                + _check_desc(["train", "learn", "evolve", "adapt"])
                + _check_desc(["norm", "layernorm", "pre"])
                + _check_desc(["head", "multi", "parallel"])
                + _check_desc(["window", "sliding", "dynamic"])
                + _check_desc(["init", "normal", "xavier"])
            ) / 6, 4),
            "principles": {
                "线性内层模型": {
                    "passed": _check_desc(["linear", "swiglu", "mlp", "gate"]) > 0.5,
                    "score": round(_check_desc(["linear", "swiglu", "mlp", "gate"]), 3),
                },
                "测试时内训练": {
                    "passed": _check_desc(["train", "learn", "evolve", "adapt"]) > 0.5,
                    "score": round(_check_desc(["train", "learn", "evolve", "adapt"]), 3),
                },
                "Pre-norm归一化": {
                    "passed": _check_desc(["norm", "pre"]) > 0.5,
                    "score": round(_check_desc(["norm", "pre"]), 3),
                },
                "多头并行设计": {
                    "passed": _check_desc(["head", "multi", "parallel"]) > 0.5,
                    "score": round(_check_desc(["head", "multi", "parallel"]), 3),
                },
                "序列长度自适应": {
                    "passed": _check_desc(["window", "sliding", "dynamic"]) > 0.5,
                    "score": round(_check_desc(["window", "sliding", "dynamic"]), 3),
                },
                "Truncated Normal初始化": {
                    "passed": _check_desc(["init", "normal", "xavier"]) > 0.5,
                    "score": round(_check_desc(["init", "normal", "xavier"]), 3),
                },
            },
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "check_count": self._check_count,
            "n_principles": len(self.PRINCIPLES),
        }


__all__ = ["TTTDesignValidator", "DesignPrincipleCheck"]
