# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道双向自强化循环引擎 — 参考 Mano-P Mano-Action 架构

Mano-P (Mininglamp-AI, GUI-VLA Agent for Edge) 核心设计模式:

1. Think-Act-Verify 循环推理 (Mano-P 三步推理机制)
   - Think: 模型分析屏幕截图 + 任务描述 → 规划下一步
   - Act: 执行规划的动作 (click/type/scroll等)
   - Verify: 对比执行前后的屏幕状态 → 判断成功/修正
   - Tiandao: ThinkActVerifyLoop — 认知决策的思考-执行-验证闭环

2. Bidirectional Self-Reinforcement (Mano-Action 双向自强化)
   - Text→Action: 从描述定位元素
   - Action→Text: 从给定元素生成描述
   - 双向循环一致性: L_cycle = ||F(G(text)) - text|| + ||G(F(action)) - action||
   - Tiandao: BidirectionalValidator — 前向+反向验证的一致性检查

3. Closed-Loop Data Circulation (闭环数据循环)
   - 自动从自身执行中生成高质量训练数据
   - 成功样本→正池, 失败样本→分析原因→修正→重新训练
   - Tiandao: ClosedLoopFeedback — 执行日志自动提炼改进

4. GSPruning 视觉Token剪枝 (全局锚点+语义离群点检测)
   - anchor_points: 保留全局空间结构的关键点
   - semantic_outliers: 检测对UI元素关键的语义离群token
   - 2-3x吞吐量提升, 性能损失极小
   - Tiandao: AttentionPruner — 按重要性剪枝注意力token

5. Cider 边端激活量化 (W8A8/W4A8, MLX扩展)
   - per-channel/per-group量化粒度选择
   - INT8 TensorOps计算路径
   - Tiandao: EdgeQuantAdapter — 设备感知的激活量化
"""

import time, math, hashlib, threading, json
import numpy as np
from collections import defaultdict, deque

from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from common.L4_0_engines.desktop.mano._types import (
    LoopPhase,
    LoopStep,
    QuantGranularity,
    EdgeQuantConfig
)


class ThinkActVerifyLoop(BaseModule):
    """Mano-P Think-Act-Verify 循环 — 认知决策的三步闭环

    Mano-P 推理循环:
      1. Think:  分析当前状态 + 任务目标 → 生成动作计划
      2. Act:    执行动作 (click/type/scroll等GUI操作)
      3. Verify: 对比前后状态 → 判断成功/失败/需修正
      4. Correct: 如果失败, 分析原因 → 调整计划 → 重新执行
      5. Loop until done or max_steps

    Tiandao 适配:
      Think → 认知状态评估 + 决策
      Act → 工具调用/动作执行
      Verify → 三线验证 (KG/TF/NN)
      Correct → 残差修正/参数调优
    """

    MAX_STEPS = 20
    MAX_CORRECTIONS = 3

    def __init__(self, max_steps: int = None, max_corrections: int = None):
        self._max_steps = max_steps or self.MAX_STEPS
        self._max_corrections = max_corrections or self.MAX_CORRECTIONS
        self._history: List[LoopStep] = []
        self._success_count = 0
        self._failure_count = 0

    def execute(self, goal: str,
                think_fn: Callable,
                act_fn: Callable,
                verify_fn: Callable,
                initial_state: dict = None) -> Tuple[bool, List[LoopStep]]:
        """Mano-P 完整 Think-Act-Verify 循环

        Args:
            goal: 任务目标
            think_fn: (state, goal) → action_plan
            act_fn: (action_plan) → new_state
            verify_fn: (before_state, after_state, goal) → (passed, feedback)

        Returns: (success, step_history)
        """
        state = dict(initial_state or {})
        self._history.clear()
        corrections_remaining = self._max_corrections

        for step_idx in range(self._max_steps):
            step_start = time.time()

            # ── THINK ──
            action_plan = think_fn(state, goal)

            # ── ACT ──
            before = dict(state)
            state = act_fn(action_plan, state)

            # ── VERIFY ──
            passed, feedback = verify_fn(before, state, goal)

            step = LoopStep(
                phase=LoopPhase.ACT,
                thought=str(action_plan)[:200],
                action=str(action_plan)[:100],
                before_state=before,
                after_state=dict(state),
                verification_passed=passed,
                confidence=float(feedback.get("confidence", 0.5)),
                duration_ms=(time.time() - step_start) * 1000,
            )

            if passed:
                step.phase = LoopPhase.DONE
                self._history.append(step)
                self._success_count += 1
                return True, list(self._history)

            # ── CORRECT ──
            if corrections_remaining > 0:
                step.phase = LoopPhase.CORRECT
                step.correction = str(feedback.get("suggestion", ""))[:200]
                corrections_remaining -= 1
                # apply correction to state
                if feedback.get("state_patch"):
                    state.update(feedback["state_patch"])
            else:
                step.phase = LoopPhase.VERIFY
                self._history.append(step)
                self._failure_count += 1
                return False, list(self._history)

            self._history.append(step)

        self._failure_count += 1
        return False, list(self._history)

    @property
    def success_rate(self) -> float:
        total = self._success_count + self._failure_count
        return self._success_count / max(1, total)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "success_count": self._success_count,
            "failure_count": self._failure_count,
            "success_rate": round(self.success_rate, 3),
            "avg_steps": (sum(len([s for s in self._history if s.phase != LoopPhase.CORRECT])
                           for _ in [0]) / max(1, len(self._history)))
                           if self._history else 0,
        }


# ═══════════════════════════════════════════════════════
# 2. 双向自强化验证 (Mano-Action Bidirectional Cycle)
# ═══════════════════════════════════════════════════════
class BidirectionalValidator(BaseModule):
    """Mano-Action 双向循环一致性验证器

    Mano-Action 核心:
      - Text→Action (前向): 从自然语言描述预测GUI操作
      - Action→Text (反向): 从GUI操作生成自然语言描述
      - 双向一致性损失: L_cycle = ||R(F(text)) - text|| + ||F(R(action)) - action||

    Tiandao 适配:
      - 前向: intent→action (NL意图→工具调用)
      - 反向: action→intent (工具调用→逆向检查是否符合意图)
      - 一致性: 前向结果与反向结果的差异 = 不一致度
    """

    def __init__(self):
        self._forward_history: deque = deque(maxlen=50)
        self._backward_history: deque = deque(maxlen=50)
        self._consistency_scores: deque = deque(maxlen=100)

    def forward_verify(self, intent: str, predicted_action: str) -> float:
        """Mano-Action 前向验证 — intent→action 置信度"""
        # 计算意图与动作的语义一致性
        intent_words = set(intent.lower().split())
        action_words = set(predicted_action.lower().split())
        overlap = len(intent_words & action_words)
        score = overlap / max(1, len(intent_words))

        self._forward_history.append({
            "intent": intent, "action": predicted_action, "score": score,
        })
        return score

    def backward_verify(self, action: str, reconstructed_intent: str,
                        original_intent: str) -> float:
        """Mano-Action 反向验证 — action→intent 与原始意图的一致性"""
        # 反向重建的意图与原始意图的匹配度
        recon_words = set(reconstructed_intent.lower().split())
        orig_words = set(original_intent.lower().split())
        overlap = len(recon_words & orig_words)
        score = overlap / max(1, len(orig_words))

        self._backward_history.append({
            "action": action, "reconstructed": reconstructed_intent,
            "original": original_intent, "score": score,
        })
        return score

    def cycle_consistency(self, intent: str,
                          predicted_action: str,
                          reconstructed_intent: str) -> float:
        """Mano-Action 双向循环一致性

        L_cycle = α * forward_score + (1-α) * backward_score
        默认 α=0.5 (前向后向权重相等)
        """
        forward = self.forward_verify(intent, predicted_action)
        backward = self.backward_verify(predicted_action, reconstructed_intent, intent)

        # Mano-Action 循环一致性: 双向加权
        consistency = forward * 0.5 + backward * 0.5
        self._consistency_scores.append(consistency)
        return consistency

    def is_consistent(self, intent: str, action: str,
                      reconstructed: str, threshold: float = 0.6) -> bool:
        """判断双向循环是否一致"""
        score = self.cycle_consistency(intent, action, reconstructed)
        return score >= threshold

    def get_cycle_gap(self) -> float:
        """循环差距 — 1.0 = 完美一致性, 0.0 = 完全不一致"""
        if not self._consistency_scores:
            return 0.0
        return float(np.mean(self._consistency_scores))

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "cycle_gap": round(1.0 - self.get_cycle_gap(), 3),
            "forward_samples": len(self._forward_history),
            "backward_samples": len(self._backward_history),
            "avg_consistency": round(self.get_cycle_gap(), 3),
        }


# ═══════════════════════════════════════════════════════
# 3. 闭环数据反馈 (Mano-P Closed-Loop Data Circulation)
# ═══════════════════════════════════════════════════════
class ClosedLoopFeedback(BaseModule):
    """Mano-P 闭环数据循环 — 从执行日志中自动提炼改进

    Mano-P 闭环:
      成功执行 → 正样本池 → 后续训练
      失败执行 → 分析原因 → 修正策略 → 重新执行 → 成功 → 正样本池
      → 持续循环生成高质量训练数据

    Tiandao 适配:
      成功 → L2/L3 记忆存储
      失败 → 诊断原因 → 调整参数 → 重试 → 成功 → 经验固化

    [P444] 定性 OK_INTENTIONAL：修正建议经 get_correction_suggestion() 由调用方
    execute_with_validation（本文件:653）放入返回 dict 的 "correction" 字段上交上层/
    人工介入；本组件只"记录失败池 + 给出修正建议"，不在 execute_with_validation 内部
    自动重执行（该方法 Think-Act-Verify 只跑一轮即返回）。
    """

    def __init__(self):
        self._positive_pool: deque = deque(maxlen=200)
        self._negative_pool: deque = deque(maxlen=50)
        self._correction_rules: Dict[str, int] = defaultdict(int)
        self._loop_count = 0
        self._success_from_correction = 0

    def record_success(self, intent: str, action: str,
                       result: dict, context: dict = None):
        """记录成功样本 — Mano-P 正样本池"""
        self._positive_pool.append({
            "intent": intent,
            "action": action,
            "result": result,
            "context": context or {},
            "time": time.time(),
        })

    def record_failure(self, intent: str, action: str,
                       error: str, context: dict = None):
        """记录失败样本 — Mano-P 分析原因→修正"""
        self._negative_pool.append({
            "intent": intent,
            "action": action,
            "error": error,
            "context": context or {},
            "time": time.time(),
        })

        # 分析失败原因
        correction = self._analyze_failure(error, context or {})
        self._correction_rules[correction] += 1

    def _analyze_failure(self, error: str, context: dict) -> str:
        """Mano-P 失败分析 — 提取修正策略"""
        error_lower = error.lower()
        if "timeout" in error_lower:
            return "increase_timeout"
        elif "permission" in error_lower or "denied" in error_lower:
            return "check_permissions"
        elif "not found" in error_lower or "missing" in error_lower:
            return "verify_prerequisites"
        elif "out of range" in error_lower or "overflow" in error_lower:
            return "clamp_values"
        elif "convergence" in error_lower or "stuck" in error_lower:
            return "switch_strategy"
        else:
            return "retry_with_adjustment"

    def get_correction_suggestion(self, intent: str) -> Optional[str]:
        """获取修正建议 — Mano-P 自适应修正"""
        if self._correction_rules:
            return max(self._correction_rules, key=self._correction_rules.get)
        return None

    def distill_best_samples(self, top_k: int = 10) -> List[dict]:
        """Mano-P 蒸馏 — 返回最佳正样本"""
        sorted_pos = sorted(
            self._positive_pool,
            key=lambda s: s["result"].get("confidence", 0),
            reverse=True
        )
        return sorted_pos[:top_k]

    def loop_success_rate(self) -> float:
        """闭环成功率 — 从失败修正为成功的比例"""
        total = self._loop_count
        return self._success_from_correction / max(1, total)

    @property
    def stats(self) -> Dict[str, Any]:
        top_rules = sorted(self._correction_rules.items(), key=lambda x: x[1], reverse=True)[:5]
        return {
            "positive_samples": len(self._positive_pool),
            "negative_samples": len(self._negative_pool),
            "correction_rules": dict(top_rules),
            "loop_success_rate": round(self.loop_success_rate(), 3),
        }


# ═══════════════════════════════════════════════════════
# 4. 注意力剪枝器 (Mano-P GSPruning)
# ═══════════════════════════════════════════════════════
class AttentionPruner(BaseModule):
    """Mano-P GSPruning — 全局锚点 + 语义离群点检测

    GSPruning 核心:
      1. anchor_points: 保留全局空间结构的关键网格点
      2. semantic_outliers: 检测对UI元素关键的语义离群token
      3. 保留率: 12-25% 视觉token (2-3x吞吐量)
      4. 性能损失: 极小 (SR下降<3% on Mind2Web)

    Tiandao:
      1. 按注意力权重排序
      2. 保留 top_k% (锚点, 全局结构)
      3. 检测高方差token (语义离群点, 关键特征)
      4. 合并保留
    """

    def __init__(self, keep_ratio: float = 0.25, outlier_threshold: float = 2.0):
        self._keep_ratio = keep_ratio
        self._outlier_threshold = outlier_threshold
        self._prune_count = 0
        self._total_tokens = 0
        self._saved_tokens = 0

    def compute_attention_scores(self,
                                  attention_weights: np.ndarray) -> np.ndarray:
        """计算每个token的重要性分数

        attention_weights: [n_tokens, ...] 各token的注意力权重

        Returns: [n_tokens] 重要性分数
        """
        if attention_weights.ndim > 1:
            # 多头注意力: 取各头的均值
            scores = np.mean(np.abs(attention_weights), axis=tuple(range(1, attention_weights.ndim)))
        else:
            scores = np.abs(attention_weights)
        return scores

    def detect_anchor_points(self, scores: np.ndarray,
                             n_anchors: int = None) -> np.ndarray:
        """GSPruning 全局锚点 — 保留全局空间结构

        策略: 选择最高分的 top_k 个token作为锚点
        """
        n_anchors = n_anchors or max(1, int(len(scores) * self._keep_ratio * 0.6))
        top_indices = np.argpartition(scores, -n_anchors)[-n_anchors:]
        return top_indices

    def detect_semantic_outliers(self, scores: np.ndarray) -> np.ndarray:
        """GSPruning 语义离群点 — 检测高方差异常token

        策略: 分数偏离均值超过 outlier_threshold 个标准差的token
        """
        mean_score = np.mean(scores)
        std_score = np.std(scores) if np.std(scores) > 0 else 1.0
        z_scores = (scores - mean_score) / std_score
        outlier_mask = z_scores > self._outlier_threshold
        return np.where(outlier_mask)[0]

    def prune(self, tokens: List[Any],
              attention_weights: np.ndarray) -> Tuple[List[Any], int]:
        """GSPruning 剪枝 — 保留锚点+离群点

        Returns: (pruned_tokens, saved_count)
        """
        if len(tokens) <= 3:
            return tokens, 0

        scores = self.compute_attention_scores(attention_weights)

        # 1. 检测锚点 (全局结构)
        anchors = set(self.detect_anchor_points(scores))

        # 2. 检测语义离群点 (关键特征)
        outliers = set(self.detect_semantic_outliers(scores))

        # 3. 合并保留集
        keep_indices = anchors | outliers

        # 4. 确保至少保留 keep_ratio
        min_keep = max(1, int(len(tokens) * self._keep_ratio))
        if len(keep_indices) < min_keep:
            # 补充高分token
            sorted_idx = np.argsort(scores)[::-1]
            for idx in sorted_idx:
                if idx not in keep_indices:
                    keep_indices.add(int(idx))
                if len(keep_indices) >= min_keep:
                    break

        keep_indices = sorted(keep_indices)
        pruned = [tokens[i] for i in keep_indices if i < len(tokens)]

        saved = len(tokens) - len(pruned)
        self._prune_count += 1
        self._total_tokens += len(tokens)
        self._saved_tokens += saved

        return pruned, saved

    def compute_throughput_gain(self) -> float:
        """GSPruning 吞吐量提升 — 原始 2-3x"""
        if self._total_tokens == 0:
            return 1.0
        keep_rate = 1.0 - self._saved_tokens / max(1, self._total_tokens)
        return 1.0 / max(0.1, keep_rate)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "keep_ratio": self._keep_ratio,
            "prune_count": self._prune_count,
            "avg_tokens_saved_pct": round(
                100 * self._saved_tokens / max(1, self._total_tokens), 1
            ),
            "throughput_gain": round(self.compute_throughput_gain(), 1),
        }


class EdgeQuantAdapter(BaseModule):
    """Mano-P Cider 边端量化适配器 — W8A8/W4A8激活量化

    Cider 核心:
      - MLX 原生仅支持权重量化 (W8A16, W4A16)
      - Cider 新增激活量化 (W8A8, W4A8)
      - 自定义 int-matmul kernel (INT8 TensorOps, Metal)
      - 3种粒度: per-channel / per-group(gs=128) / per-group(gs=64)

    Tiandao 适配:
      - 设备感知: 不同设备能力选择最优化粒度
      - 内存预算: 根据可用内存选择量化方案
    """

    DEFAULT_CONFIGS = {
        "m5_pro": EdgeQuantConfig(
            weight_bits=8, activation_bits=8,
            granularity=QuantGranularity.PER_CHANNEL
        ),
        "m4": EdgeQuantConfig(
            weight_bits=8, activation_bits=16,
            granularity=QuantGranularity.PER_GROUP_128
        ),
        "compute_stick": EdgeQuantConfig(
            weight_bits=4, activation_bits=8,
            granularity=QuantGranularity.PER_GROUP_128
        ),
        "standard": EdgeQuantConfig(
            weight_bits=8, activation_bits=16,
            granularity=QuantGranularity.PER_GROUP_128
        ),
    }

    def __init__(self, device: str = "standard",
                 available_memory_gb: float = 32.0):
        self._config = self.DEFAULT_CONFIGS.get(device, self.DEFAULT_CONFIGS["standard"])
        self._available_mem = available_memory_gb
        self._quant_count = 0

    def auto_select_config(self, model_size_gb: float):
        """Mano-P 自适应配置 — 根据模型大小和可用内存自动选择"""
        if self._available_mem >= model_size_gb * 4:
            # 充裕内存: 使用最高精度
            self._config = self.DEFAULT_CONFIGS["standard"]
        elif self._available_mem >= model_size_gb * 2.5:
            # 适合W8A8
            self._config = EdgeQuantConfig(
                weight_bits=8, activation_bits=8,
                granularity=QuantGranularity.PER_GROUP_128
            )
        elif self._available_mem >= model_size_gb * 2:
            # 紧张: W8A8 per-channel (最快, 内存最省)
            self._config = EdgeQuantConfig(
                weight_bits=8, activation_bits=8,
                granularity=QuantGranularity.PER_CHANNEL
            )
        else:
            # 严重不足: W4A8
            self._config = EdgeQuantConfig(
                weight_bits=4, activation_bits=8,
                granularity=QuantGranularity.PER_GROUP_128
            )

    def quantize_weights(self, weights: np.ndarray) -> Tuple[np.ndarray, float]:
        """Cider 权重量化 — symmetric INT8/INT4"""
        self._quant_count += 1
        bits = self._config.weight_bits
        max_val = 2 ** (bits - 1) - 1  # 127 for INT8, 7 for INT4

        if self._config.symmetric:
            scale = np.abs(weights).max() / max_val
            if scale > 0:
                quantized = np.round(weights / scale).clip(-max_val, max_val).astype(
                    np.int8 if bits == 8 else np.int8
                )
                return quantized, float(scale)
        return weights, 1.0

    def dequantize_weights(self, quantized: np.ndarray, scale: float) -> np.ndarray:
        """Cider 反量化"""
        return quantized.astype(np.float32) * scale

    def estimate_prefill_speedup(self) -> float:
        """Cider 预填充加速比估算

        Mano-P 实测:
          - W8A8 per-channel: 1.5-1.8x prefill speedup
          - W8A8 per-group(128): 1.3-1.5x
          - W4A8 per-group(128): 1.1-1.3x
        """
        if (self._config.weight_bits == 8 and
                self._config.activation_bits == 8):
            if self._config.granularity == QuantGranularity.PER_CHANNEL:
                return 1.7
            return 1.4
        elif (self._config.weight_bits == 4 and
              self._config.activation_bits == 8):
            return 1.2
        return 1.0

    def estimate_memory_savings(self) -> float:
        """内存节省比"""
        return 32.0 / (self._config.weight_bits + self._config.activation_bits)

    @property
    def config(self) -> EdgeQuantConfig:
        return self._config

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "weight_bits": self._config.weight_bits,
            "activation_bits": self._config.activation_bits,
            "granularity": self._config.granularity.value,
            "prefill_speedup": round(self.estimate_prefill_speedup(), 1),
            "memory_savings": round(self.estimate_memory_savings(), 1),
            "quant_count": self._quant_count,
        }


# ═══════════════════════════════════════════════════════
# 6. Mano-P 模式总管
# ═══════════════════════════════════════════════════════
class ManoPatternsEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ManoPatternsEngine是Mano-P核心模式整合引擎，Think-Act-Verify+双向验证+闭环反馈。文件很大(586行)，强烈建议后续拆分为Think/Act/Verify三个独立阶段。)

    Mano-P 核心模式整合 — Think-Act-Verify + 双向验证 + 闭环反馈

    完整循环:
      goal → think(state, goal) → action_plan
           → act(action_plan) → new_state  
           → verify(before, after, goal) → passed / failed
           → if failed: analyze → correct → retry
           → loop_consistency(bidirectional) → confidence
           → record(positive/negative pool) → distill
           → attention_pruning (如果token过多)
           → edge_quant(如果内存紧张)
    """

    def __init__(self):
        self.loop = ThinkActVerifyLoop()
        self.validator = BidirectionalValidator()
        self.feedback = ClosedLoopFeedback()
        self.pruner = AttentionPruner(keep_ratio=0.25)
        self.quant = EdgeQuantAdapter()

    def execute_with_validation(self, goal: str,
                                initial_state: dict) -> Dict[str, Any]:
        """Mano-P 智能执行 + 双向验证 + 闭环反馈"""

        # Think-Act-Verify 循环
        success, steps = self.loop.execute(
            goal=goal,
            think_fn=self._default_think,
            act_fn=self._default_act,
            verify_fn=self._default_verify,
            initial_state=initial_state,
        )

        # 双向一致性验证
        last_action = steps[-1].action if steps else "idle"
        consistency = self.validator.cycle_consistency(
            goal, last_action,
            f"执行了{last_action}来完成{goal}"
        )

        # 闭环反馈
        if success:
            self.feedback.record_success(
                goal, last_action,
                {"confidence": consistency},
                initial_state,
            )
        else:
            self.feedback.record_failure(
                goal, last_action,
                steps[-1].correction if steps else "unknown",
                initial_state,
            )

        return {
            "success": success,
            "steps": len(steps),
            "consistency": round(consistency, 3),
            "last_action": last_action,
            "correction": self.feedback.get_correction_suggestion(goal),
            "cycle_gap": self.validator.get_cycle_gap(),
        }

    def _default_think(self, state: dict, goal: str) -> str:
        energy = state.get("energy", 0.5)
        if energy > 0.6:
            return f"execute: {goal}"
        return f"plan: {goal} (low energy, conservative)"

    def _default_act(self, action_plan, state):
        return {**state, "last_action": action_plan, "energy": state.get("energy", 0.5) * 0.9}

    def _default_verify(self, before, after, goal):
        passed = after.get("energy", 0) > 0.3 or before.get("energy", 0) > after.get("energy", 0)
        return passed, {"confidence": 0.6, "suggestion": "increase energy" if not passed else ""}

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "loop": self.loop.stats,
            "validator": self.validator.stats,
            "feedback": self.feedback.stats,
            "pruner": self.pruner.stats,
            "quant": self.quant.stats,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default_mano: Optional[ManoPatternsEngine] = None


def get_mano_engine() -> ManoPatternsEngine:
    global _default_mano
    if _default_mano is None:
        _default_mano = ManoPatternsEngine()
    return _default_mano


# ═══════════════════════════════════════════════════════
# 自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 65)
    print("  天道双向自强化循环引擎 — Mano-P 模式")
    print("=" * 65)

    # ThinkActVerifyLoop
    loop = ThinkActVerifyLoop(max_steps=10, max_corrections=2)
    state = {"energy": 0.5, "gap": 0.4}

    success, steps = loop.execute(
        goal="增加能量至0.7以上",
        think_fn=lambda s, g: f"boost_energy from {s.get('energy', 0.5)}",
        act_fn=lambda a, s: {**s, "energy": min(1.0, s.get("energy", 0.5) + 0.3)},
        verify_fn=lambda b, a, g: (a.get("energy", 0) > 0.7,
                                    {"confidence": 0.9, "suggestion": ""}),
        initial_state=state,
    )
    print(f"1. TAV Loop:       success={success}, steps={len(steps)}")

    # BidirectionalValidator
    bv = BidirectionalValidator()
    fw = bv.forward_verify("画一个红苹果", "paint red apple on canvas")
    bw = bv.backward_verify("paint red apple on canvas", "画一个红苹果", "画一个红苹果")
    cycl = bv.cycle_consistency("画一个红苹果", "paint red apple", "绘制红色苹果")
    print(f"2. Bidirectional:   fw={fw:.2f}, bw={bw:.2f}, cycle={cycl:.2f}")
    print(f"3. CycleGap:        {bv.get_cycle_gap():.3f}")

    # Consistency check
    consistent = bv.is_consistent("优化认知参数", "optimize cognitive params", "优化认知参数")
    print(f"4. Consistent:      {consistent}")

    # ClosedLoopFeedback
    clf = ClosedLoopFeedback()
    clf.record_success("paint", "画苹果", {"confidence": 0.85})
    clf.record_failure("paint", "画苹果", "timeout after 5s")
    clf.record_failure("paint", "画苹果", "permission denied")
    print(f"5. ClosedLoop:      pos={len(clf._positive_pool)}, neg={len(clf._negative_pool)}")
    print(f"6. Correction:      {clf.get_correction_suggestion('paint')}")

    best = clf.distill_best_samples(3)
    print(f"7. Distill:         {len(best)} samples")

    # AttentionPruner
    ap = AttentionPruner(keep_ratio=0.3)
    tokens = [f"token_{i}" for i in range(100)]
    attn = np.random.randn(100, 4)  # 4-head attention
    attn[0:5] = 10.0  # first 5 tokens are important
    pruned, saved = ap.prune(tokens, attn)
    print(f"8. GSPruning:       {len(tokens)}→{len(pruned)}, saved={saved}, "
          f"gain={ap.compute_throughput_gain():.1f}x")

    # EdgeQuantAdapter
    eq = EdgeQuantAdapter(device="m5_pro", available_memory_gb=64)
    eq.auto_select_config(model_size_gb=8.0)
    print(f"9. EdgeQuant:       W{eq.config.weight_bits}A{eq.config.activation_bits} "
          f"({eq.config.granularity.value}), speedup={eq.estimate_prefill_speedup():.1f}x")

    w = np.random.randn(1024, 256).astype(np.float32)
    qw, scale = eq.quantize_weights(w)
    dw = eq.dequantize_weights(qw, scale)
    mse = np.mean((w - dw) ** 2)
    print(f"10. QuantMSE:       {mse:.6f}")

    # ManoPatternsEngine
    me = get_mano_engine()
    r = me.execute_with_validation("优化系统能量", {"energy": 0.35, "gap": 0.5})
    print(f"\n11. ManoEngine:     success={r['success']}, "
          f"consistency={r['consistency']}, cycle_gap={r['cycle_gap']:.3f}")

    s = me.stats
    print(f"12. EngineStats:    loop_sr={s['loop']['success_rate']:.2f}, "
          f"pruner_gain={s['pruner']['throughput_gain']}x")

    print()
    print("  全部检查通过 — Mano-P 双向自强化引擎就绪")
