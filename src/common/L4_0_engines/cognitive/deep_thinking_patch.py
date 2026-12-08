# -*- coding: utf-8 -*-
"""补丁31 — Phase 2 能力扩散·路径C：LLM 增强深度思考（生产链路接线）

将预训练语言模型的 CoT 推理能力扩散到生产思考链路：
`_tool_think_deep`（工具链 think 工具）原本走规则 DeepThinkingEngine
（硬编码模板 MCTS），现改为 **LLM 增强优先、规则回退**。

实现：
  - `get_think_engine()`：配置驱动的引擎工厂（LLM wrapper / 规则引擎）
  - `Llmbridge`：与 `ReasoningChain.summary()` 输出结构兼容的思考引擎
    · 用 E2ELanguageBridge.generate_with_intent（项目统一语言出口）生成
      CoT 文本（而非自建 model.generate 管线，复用统一出口）
    · 解析复用 LLMDeepThinkingEngine._parse_thought_steps（复用不重造）
    · L8 降级：bridge 不可用/生成异常 → 回退规则 DeepThinkingEngine
  - 配置：TIANDAO_DEEPTHINK_ENABLED（默认 1）/
    TIANDAO_DEEPTHINK_MAX_LEN（默认 64）/
    TIANDAO_DEEPTHINK_TASK_HINT（默认 1，goal 附加任务类型提示）
  - [Phase 2-步骤2.7] 意识状态调节思考深度（熵→深度）：
    TIANDAO_DEEPTHINK_CONSCIOUSNESS（默认 1）——读取认知矩阵训练熵，
    entropy 越高思考越深（prompt 深度指令 + 回退 max_steps 联动）；
    意识熵不可用/关断 → 回退固定深度，保持原行为

诚实边界：CoT 文本质量受语言中枢当前质量限制（句子不通顺=语言质量
上层卡点），机制先行——语言质量达标后自动受益，无需改动本模块。
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

_logger = logging.getLogger("DeepThinkingPatch")

# ── 配置（环境变量可覆盖，缺省合理默认；启用开关动态读取支持运行时切换） ──
_MAX_LEN = max(16, int(os.environ.get("TIANDAO_DEEPTHINK_MAX_LEN", "64")))
_TASK_HINT = os.environ.get("TIANDAO_DEEPTHINK_TASK_HINT", "1") != "0"

_MAX_STEPS = 8


def _is_enabled() -> bool:
    return os.environ.get("TIANDAO_DEEPTHINK_ENABLED", "1") != "0"


# ── [Phase 2-步骤2.7] 意识状态调节思考深度（熵→深度） ──
_NEUTRAL_ENTROPY = 0.5
_DEPTH_FIRST_LINE = {
    "deep": "请对以下任务进行深入细致的逐步推理（深度思考）:",
    "shallow": "请对以下任务进行简明直接的推理（浅度思考）:",
    "normal": "请对以下任务进行逐步推理（深度思考）:",
}


def _is_consciousness_enabled() -> bool:
    return os.environ.get("TIANDAO_DEEPTHINK_CONSCIOUSNESS", "1") != "0"


def _get_consciousness_entropy() -> Optional[float]:
    """读取当前意识熵（认知矩阵训练熵）。不可用/关断 → None（L8 回退固定深度）。"""
    if not _is_consciousness_enabled():
        return None
    try:
        from common.L4_0_engines.vision.shared import vision as _shared_vision
        entropy = _shared_vision._get_extended_state("training_entropy", 0.0)
        if entropy and entropy > 0.01:
            return float(entropy)
    except Exception as e:  # noqa: BLE001 — L8 回退固定深度
        _logger.debug("意识熵读取降级: %s", str(e)[:80])
    return None


def _depth_factor_from_entropy(entropy: float, neutral: float = _NEUTRAL_ENTROPY) -> float:
    """熵→思考深度系数（熵越高思考越深；neutral 处 =1.0，范围 [0.6, 1.8]）。"""
    if neutral <= 0:
        return 1.0
    factor = entropy / neutral
    return max(0.6, min(1.8, factor))


def _depth_hint(depth_factor: float) -> str:
    if depth_factor >= 1.15:
        return "deep"
    if depth_factor <= 0.85:
        return "shallow"
    return "normal"


class _ChainResult:
    """LLM 思考结果 — 输出结构对齐 ReasoningChain.summary()"""

    def __init__(self, goal: str, steps: List[Any]):
        self.goal = goal
        self.steps = steps
        self.final_conclusion = steps[-1].content if steps else ""
        self.overall_confidence = steps[-1].confidence if steps else 0.5
        self.is_successful = True

    def summary(self) -> Dict[str, Any]:
        return {
            "goal": self.goal,
            "steps": len(self.steps),
            "confidence": round(self.overall_confidence, 4),
            "conclusion": self.final_conclusion[:100] if self.final_conclusion else "",
            "success": self.is_successful,
        }


class Llmbridge:
    """LLM 增强思考引擎（补丁31）

    接口兼容 `DeepThinkingEngine.chain_of_thought(...).summary()`，
    内部用 E2ELanguageBridge（统一语言出口）生成 CoT 文本。
    任何 LLM 不可用/异常 → 内部回退规则引擎，不向调用方抛错。
    """

    def __init__(self):
        self._parser = None
        self._fallback = None
        self._llm_stats = {"calls": 0, "fallbacks": 0}

    # ── 内部依赖懒加载 ──
    def _get_parser(self):
        """复用 LLMDeepThinkingEngine 的思考步骤解析（不重造）"""
        if self._parser is None:
            from common.L4_1_models.cognitive.deep.thinking.llm_enhanced import (
                LLMDeepThinkingEngine,
            )
            self._parser = LLMDeepThinkingEngine()  # 仅复用解析方法，不生成
        return self._parser

    def _get_fallback(self):
        """规则引擎回退（硬编码模板 MCTS，原生产链路）"""
        if self._fallback is None:
            from common.L3_0_base.models_cognitive.thinking.engine import (
                DeepThinkingEngine,
            )
            self._fallback = DeepThinkingEngine()
        return self._fallback

    def _generate(self, prompt: str) -> str:
        """生成 CoT 文本 — Ollama(Qwen) 优先，语言中枢回退（复用统一出口）

        [Ollama 桥补丁] 优先走系统侧 Ollama 阿里 Qwen（质量更高、确定性更好），
        L8：Ollama 不可用/异常 → 回退 E2ELanguageBridge 语言中枢生成。
        定位：第三方模型只作系统侧推理增强，不注入主模型。
        """
        # ① Ollama Qwen 优先（配置驱动，L8 降级）
        try:
            from common.L4_0_engines.cognitive.ollama_bridge import OllamaBridge
            bridge = OllamaBridge()
            if bridge is not None and bridge.is_available():
                text = bridge.chat(
                    prompt,
                    system_prompt="你是天道的深度思考引擎，请逐步推理并给出结论。",
                )
                if text and text.strip():
                    return text.strip()
        except Exception as e:  # noqa: BLE001 — L8 回退语言中枢
            _logger.debug("Ollama 思考生成降级: %s", str(e)[:80])

        # ② 语言中枢回退（原补丁31 路径）
        from common.L4_0_engines.cognitive.e2e_language_bridge import (
            E2ELanguageBridge,
        )
        from common.L4_1_models.matrix.core import CognitiveMatrixCore

        bridge = E2ELanguageBridge.get_instance()
        core = CognitiveMatrixCore.get_instance()
        if bridge is None or not getattr(bridge, "_enabled", False) or core is None:
            raise RuntimeError("语言中枢不可用")
        res = bridge.generate_with_intent(core, prompt, max_len=_MAX_LEN)
        if not res or not res.get("text"):
            raise RuntimeError("生成结果为空")
        return res["text"]

    # ── 主入口 ──
    def chain_of_thought(self, goal: str, task_type: str = "control",
                         max_steps: int = 8,
                         initial_context: Dict[str, Any] = None) -> Any:
        """思维链推理（LLM 增强优先，L8 回退规则引擎）

        Returns:
            summary() 兼容对象（LLM 成功 → _ChainResult；回退 → 规则 ReasoningChain）
        """
        question = goal or "请分析并给出结论"
        if _TASK_HINT and task_type:
            question = f"[任务类型:{task_type}] {question}"
        if initial_context:
            ctx = str(initial_context)
            if len(ctx) > 300:
                ctx = ctx[:300]
            question = f"{question}\n上下文: {ctx}"

        entropy = _get_consciousness_entropy()
        depth_factor = _depth_factor_from_entropy(entropy) if entropy is not None else 1.0
        depth_hint = _depth_hint(depth_factor) if entropy is not None else "normal"
        effective_steps = int(round(max_steps * depth_factor))
        effective_steps = max(2, min(24, effective_steps))

        prompt = (
            f"{_DEPTH_FIRST_LINE[depth_hint]}\n"
            f"{question}\n\n"
            "请输出:\n思考步骤1: ...\n思考步骤2: ...\n"
            "最终结论: ...\n"
        )

        try:
            text = self._generate(prompt)
            self._llm_stats["calls"] += 1
            steps = self._get_parser()._parse_thought_steps(text)
            # 结构兜底：解析至少得 1 步，但让调用方看到"步骤数"语义
            if not steps:
                raise RuntimeError("解析无步骤")
            _logger.info(
                "LLM 思考成功: goal=%s steps=%d entropy=%s depth_factor=%s depth=%s",
                goal[:20], len(steps),
                entropy, round(depth_factor, 3), depth_hint,
            )
            return _ChainResult(goal=goal, steps=steps)
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._llm_stats["fallbacks"] += 1
            _logger.warning("LLM 思考降级规则引擎: %s", e)
            return self._get_fallback().chain_of_thought(
                goal, task_type, max_steps=effective_steps,
                initial_context=initial_context,
            )

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._llm_stats)


def get_think_engine() -> Any:
    """思考引擎工厂：配置驱动，LLM 增强优先

    - TIANDAO_DEEPTHINK_ENABLED=0 → 直接规则引擎
    - 默认 → LLM wrapper（内部 L8 回退规则引擎，构造不抛错）
    """
    if not _is_enabled():
        _logger.info("LLM 深度思考已禁用 → 规则引擎")
        return _new_rule_engine()
    try:
        return Llmbridge()
    except Exception as e:  # noqa: BLE001
        _logger.warning("LLM 思考引擎构造失败 → 规则引擎: %s", e)
        return _new_rule_engine()


def _new_rule_engine():
    from common.L3_0_base.models_cognitive.thinking.engine import (
        DeepThinkingEngine,
    )
    # [2026-08-21 推测执行接入] 传 CognitiveBranchPredictor → MCTS 用真实
    # 分支预测先验（CPU 推测执行思想：预测置信度偏置候选动作），
    # 不再退化为均匀先验。L8：预测器构造失败 → 原行为（均匀先验）。
    bp = _make_branch_predictor()
    if bp is not None:
        return DeepThinkingEngine(branch_predictor=bp)
    return DeepThinkingEngine()


def _make_branch_predictor():
    """构造认知分支预测器（BHB/BTB，配置驱动；L8 失败 → None 原行为）"""
    try:
        from common.L3_0_base.models_cognitive.cognitive.branch_predictor import (
            create_cognitive_branch_predictor,
        )
        return create_cognitive_branch_predictor()
    except Exception as e:  # noqa: BLE001 — L8
        _logger.debug("分支预测器构造失败（MCTS 退化均匀先验）: %s", e)
        return None


__all__ = ["Llmbridge", "get_think_engine"]
