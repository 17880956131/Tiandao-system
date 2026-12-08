# -*- coding: utf-8 -*-
"""LLM 增强的深度思考引擎 — 将预训练模型的推理能力扩散到认知架构

与传统 DeepThinkingEngine 的区别:
  - 传统: 基于模板 + MCTS + 规则的硬编码推理
  - LLM增强: 利用预训练语言模型的推理知识，生成高质量 CoT

核心能力:
  1. LLM-CoT: 让语言模型生成思维链推理
  2. 自我反思: 生成 → 评估 → 修正 的多轮循环
  3. 树状推理: 多分支探索 + 置信度排序
  4. 认知反馈: 将思考状态注入认知矩阵，形成意识闭环

架构定位:
  语言模型 (推理知识) ←→ LLMDeepThinkingEngine ←→ 认知矩阵 (意识状态)
       ↑ 提供推理能力                    ↑ 注入思考状态
       |                               |
       └──────── 工具调用能力 ────────┘
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from common.L3_0_base import BaseModule

logger = logging.getLogger("LLMDeepThinking")


@dataclass
class ThoughtStep:
    """单步思考"""
    step_id: int
    content: str
    thought_type: str = "analysis"  # analysis/critique/refinement/conclusion
    confidence: float = 0.5
    timestamp: float = 0.0


@dataclass
class ThoughtBranch:
    """思考分支（用于树状推理）"""
    branch_id: str
    steps: List[ThoughtStep] = field(default_factory=list)
    score: float = 0.0
    is_explored: bool = False

    @property
    def last_step(self) -> Optional[ThoughtStep]:
        return self.steps[-1] if self.steps else None

    @property
    def full_thought(self) -> str:
        return "\n".join(s.content for s in self.steps)


@dataclass
class DeepThoughtResult:
    """深度思考结果"""
    question: str
    final_answer: str = ""
    confidence: float = 0.0
    thought_chain: List[ThoughtStep] = field(default_factory=list)
    branches_explored: int = 0
    total_time_s: float = 0.0
    reflection_rounds: int = 0

    def summary(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.final_answer[:200] if self.final_answer else "",
            "confidence": round(self.confidence, 4),
            "steps": len(self.thought_chain),
            "branches": self.branches_explored,
            "reflection_rounds": self.reflection_rounds,
            "time_s": round(self.total_time_s, 4),
        }


COT_PROMPT = """你是一个擅长深度思考的 AI 助手。请对以下问题进行逐步推理。

问题: {question}

请按以下格式输出你的思考过程:

思考步骤1: [你的第一步分析]
思考步骤2: [你的第二步分析]
...
最终结论: [你的最终答案]

要求:
1. 每一步都要有明确的推理内容
2. 如果某一步不确定，请明确指出
3. 最终结论要简洁、直接
"""

REFLECTION_PROMPT = """请对以下推理过程进行反思和评估。

原始问题: {question}

当前推理:
{current_thought}

请从以下几个方面进行反思:
1. 推理逻辑是否严谨？有没有漏洞？
2. 信息是否充分？有没有遗漏关键信息？
3. 结论是否可靠？置信度如何？
4. 如果有错误，应该如何修正？

请按以下格式输出:
反思: [你的反思意见]
修正后的推理: [修正后的完整推理过程]
置信度: [0-1之间的数值]
最终结论: [修正后的最终答案]
"""


class LLMDeepThinkingEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。LLMDeepThinkingEngine是LLM增强的深度思考引擎，思维链推理+大模型增强。)

    LLM 增强的深度思考引擎

    利用预训练语言模型的推理能力，实现高质量的思维链推理。
    支持单链推理、反思修正、多分支探索等模式。
    """

    def __init__(self, model=None, tokenizer=None,
                 max_steps: int = 8,
                 max_reflection_rounds: int = 2,
                 max_branches: int = 3,
                 consciousness_matrix=None):
        super().__init__(name='LLMDeepThinkingEngine')
        self.model = model
        self.tokenizer = tokenizer
        self.max_steps = max_steps
        self.max_reflection_rounds = max_reflection_rounds
        self.max_branches = max_branches
        self.consciousness_matrix = consciousness_matrix

        self._thought_counter = 0
        self._thought_history: List[DeepThoughtResult] = []

    def think(self, question: str, mode: str = "cot",
              context: Optional[str] = None) -> DeepThoughtResult:
        """深度思考入口

        Args:
            question: 问题/任务描述
            mode: 思考模式
                - "cot": 单链思维链
                - "reflection": 带反思修正的推理
                - "tree": 多分支树状推理
            context: 附加上下文

        Returns:
            DeepThoughtResult
        """
        self._thought_counter += 1
        t0 = time.time()

        result = DeepThoughtResult(question=question)

        if mode == "cot":
            result = self._cot_think(question, context)
        elif mode == "reflection":
            result = self._reflection_think(question, context)
        elif mode == "tree":
            result = self._tree_think(question, context)
        else:
            result = self._cot_think(question, context)

        result.total_time_s = time.time() - t0
        self._thought_history.append(result)

        self._inject_to_consciousness(result)

        return result

    def _cot_think(self, question: str, context: Optional[str] = None) -> DeepThoughtResult:
        """单链思维链推理"""
        result = DeepThoughtResult(question=question)

        prompt = COT_PROMPT.format(question=question)
        if context:
            prompt = f"上下文信息:\n{context}\n\n{prompt}"

        generated = self._generate(prompt, max_new_tokens=1024)
        steps = self._parse_thought_steps(generated)

        result.thought_chain = steps
        if steps:
            result.final_answer = steps[-1].content
            result.confidence = steps[-1].confidence

        return result

    def _reflection_think(self, question: str,
                           context: Optional[str] = None) -> DeepThoughtResult:
        """反思-修正循环推理"""
        result = DeepThoughtResult(question=question)

        cot_result = self._cot_think(question, context)
        current_thought = cot_result.thought_chain
        result.thought_chain = current_thought

        for round_idx in range(self.max_reflection_rounds):
            thought_text = "\n".join(
                f"步骤{s.step_id}: {s.content}" for s in current_thought
            )

            reflect_prompt = REFLECTION_PROMPT.format(
                question=question,
                current_thought=thought_text,
            )

            reflection_text = self._generate(reflect_prompt, max_new_tokens=1024)
            refined_steps = self._parse_reflection(reflection_text, round_idx)

            if refined_steps:
                current_thought = refined_steps
                result.thought_chain = refined_steps
                result.reflection_rounds = round_idx + 1
                if refined_steps:
                    result.confidence = refined_steps[-1].confidence
                    result.final_answer = refined_steps[-1].content

            if current_thought and current_thought[-1].confidence > 0.85:
                break

        return result

    def _tree_think(self, question: str,
                     context: Optional[str] = None) -> DeepThoughtResult:
        """多分支树状推理"""
        result = DeepThoughtResult(question=question)
        branches: List[ThoughtBranch] = []

        for i in range(self.max_branches):
            branch = ThoughtBranch(branch_id=f"branch_{i}")

            variant_prompt = COT_PROMPT.format(
                question=question + f"（尝试第{i+1}种推理路径）"
            )
            if context:
                variant_prompt = f"上下文信息:\n{context}\n\n{variant_prompt}"

            generated = self._generate(variant_prompt, max_new_tokens=512)
            steps = self._parse_thought_steps(generated, start_id=0)

            branch.steps = steps
            branch.score = self._evaluate_branch(question, steps)
            branch.is_explored = True
            branches.append(branch)

        branches.sort(key=lambda b: -b.score)
        result.branches_explored = len(branches)

        if branches:
            best = branches[0]
            result.thought_chain = best.steps
            result.confidence = best.score
            if best.steps:
                result.final_answer = best.steps[-1].content

        return result

    def _generate(self, prompt: str, max_new_tokens: int = 512,
                  temperature: float = 0.7) -> str:
        """调用语言模型生成文本"""
        if self.model is None or self.tokenizer is None:
            return self._fallback_generate(prompt)

        try:
            import torch
            device = next(self.model.parameters()).device
        except Exception as e:
            logger.warning("_generate 执行失败: %s", e)
            device = "cpu"

        try:
            input_ids = torch.tensor(
                self.tokenizer.encode(prompt, max_len=min(len(prompt) + 10, 2048)),
                device=device
            ).unsqueeze(0)

            generated = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )

            full_text = self.tokenizer.decode(generated[0].tolist())
            new_text = full_text[len(prompt):] if len(full_text) > len(prompt) else full_text

            stop_tokens = ["<|im_end|>", "<|endoftext|>"]
            for st in stop_tokens:
                if st in new_text:
                    new_text = new_text[:new_text.index(st)]

            return new_text.strip()

        except Exception as e:
            logger.warning("LLM 生成失败，使用回退模式: %s", e)
            return self._fallback_generate(prompt)

    def _fallback_generate(self, prompt: str) -> str:
        """无模型时的回退生成（简单模板）"""
        return (
            "思考步骤1: 分析问题的核心要点\n"
            "思考步骤2: 回顾相关的知识和经验\n"
            "思考步骤3: 尝试构建解决方案\n"
            "思考步骤4: 验证方案的可行性\n"
            "最终结论: 根据分析，问题可以通过系统性方法解决。（回退模式）"
        )

    def _parse_thought_steps(self, text: str, start_id: int = 0) -> List[ThoughtStep]:
        """解析生成的文本为思考步骤"""
        steps = []
        lines = text.strip().split("\n")
        step_idx = start_id

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if line.startswith("思考步骤") or line.startswith("步骤"):
                content = line.split(":", 1)[-1].strip() if ":" in line else line
                step = ThoughtStep(
                    step_id=step_idx,
                    content=content,
                    thought_type="analysis",
                    confidence=0.7,
                    timestamp=time.time(),
                )
                steps.append(step)
                step_idx += 1

            elif line.startswith("最终结论") or line.startswith("结论"):
                content = line.split(":", 1)[-1].strip() if ":" in line else line
                step = ThoughtStep(
                    step_id=step_idx,
                    content=content,
                    thought_type="conclusion",
                    confidence=0.8,
                    timestamp=time.time(),
                )
                steps.append(step)
                step_idx += 1

        if not steps:
            steps.append(ThoughtStep(
                step_id=0,
                content=text[:500],
                thought_type="analysis",
                confidence=0.5,
                timestamp=time.time(),
            ))

        return steps

    def _parse_reflection(self, text: str, round_idx: int) -> List[ThoughtStep]:
        """解析反思结果"""
        steps = []

        if "修正后的推理:" in text:
            parts = text.split("修正后的推理:")
            if len(parts) >= 2:
                refined = parts[1].split("置信度:")[0] if "置信度:" in parts[1] else parts[1]
                steps = self._parse_thought_steps(refined, start_id=0)

        if "置信度:" in text:
            try:
                conf_part = text.split("置信度:")[1].split("\n")[0].strip()
                conf = float(conf_part)
                if steps:
                    steps[-1].confidence = min(1.0, max(0.0, conf))
            except (ValueError, IndexError) as e:
                logger.warning("_parse_reflection 执行失败: %s", e)

        for s in steps:
            s.thought_type = "refinement"

        return steps

    def _evaluate_branch(self, question: str, steps: List[ThoughtStep]) -> float:
        """评估思考分支的质量（简单启发式）"""
        if not steps:
            return 0.0

        score = 0.0

        score += min(1.0, len(steps) / 5) * 0.3

        has_conclusion = any(s.thought_type == "conclusion" for s in steps)
        score += 0.3 if has_conclusion else 0.0

        avg_conf = sum(s.confidence for s in steps) / len(steps)
        score += avg_conf * 0.4

        return min(1.0, score)

    def _inject_to_consciousness(self, result: DeepThoughtResult) -> None:
        """将思考状态注入认知矩阵"""
        if self.consciousness_matrix is None:
            return

        try:
            if hasattr(self.consciousness_matrix, 'inject_thought_signal'):
                self.consciousness_matrix.inject_thought_signal(
                    thought_id=f"thought_{self._thought_counter}",
                    confidence=result.confidence,
                    steps=len(result.thought_chain),
                )
        except Exception as e:
            logger.debug("注入意识失败: %s", e)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_thoughts": self._thought_counter,
            "history_size": len(self._thought_history),
            "max_steps": self.max_steps,
            "max_reflection_rounds": self.max_reflection_rounds,
            "max_branches": self.max_branches,
        }

    def get_thought_history(self, limit: int = 10) -> List[DeepThoughtResult]:
        return self._thought_history[-limit:]

    def reset(self):
        self._thought_counter = 0
        self._thought_history.clear()


__all__ = [
    "LLMDeepThinkingEngine",
    "DeepThoughtResult",
    "ThoughtStep",
    "ThoughtBranch",
]
