# -*- coding: utf-8 -*-
"""
意识自主提问引擎 —— 共享核心组件

供 whole_brain_diffusion 和 consciousness_self_questioning 共用。
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class QuestioningConfig:
    """自主提问配置 —— 所有策略参数集中管理"""
    entropy_weight: float = 0.4
    disagreement_weight: float = 0.3
    mismatch_weight: float = 0.3
    curiosity_floor: float = 0.15
    curiosity_ceil: float = 0.95

    gap_prob_min: float = 0.08
    gap_prob_max: float = 0.65
    max_gaps_per_query: int = 5

    ask_threshold: float = 0.45
    eci_min: float = 0.25
    cooldown_steps: int = 3
    question_temp: float = 1.0

    gain_baseline: float = 0.1
    satisfaction_bonus: float = 0.05
    frustration_penalty: float = -0.03

    max_history: int = 10


from common.L4_0_engines.cognitive.curiosity.engine import CuriosityEngine


class KnowledgeGapAssessor:
    """识别认知矩阵中的'半知半解'区域"""

    def __init__(self, config: QuestioningConfig):
        self.config = config

    def assess(self, lm_logits: torch.Tensor, top_k: int = 20) -> List[Dict[str, Any]]:
        cfg = self.config
        probs = F.softmax(lm_logits, dim=-1)
        p0 = probs[0]
        max_probs, max_indices = p0.max(dim=-1)

        gaps = []
        for t in range(min(lm_logits.shape[1], top_k)):
            prob = max_probs[t].item()
            if cfg.gap_prob_min <= prob <= cfg.gap_prob_max:
                center = (cfg.gap_prob_min + cfg.gap_prob_max) / 2.0
                gap_score = 1.0 - abs(prob - center) / (cfg.gap_prob_max - cfg.gap_prob_min)
                gaps.append({"token_idx": t, "predicted_id": max_indices[t].item(), "prob": prob, "gap_score": gap_score})

        gaps.sort(key=lambda x: x["gap_score"], reverse=True)
        return gaps[:cfg.max_gaps_per_query]


class QuestionGenerator:
    """将知识缺口转化为自然语言问题"""

    def __init__(self, config: QuestioningConfig):
        self.config = config
        self._templates = {
            "clarify": [
                "你能解释一下'{topic}'的含义吗？",
                "关于'{topic}'，我不太确定我的理解是否正确...",
                "'{topic}'具体指的是什么？",
            ],
            "extend": [
                "为什么'{topic}'会是这样？",
                "'{topic}'背后的原理是什么？",
                "除了'{topic}'，还有什么相关的概念？",
            ],
            "explore": [
                "如果'{topic}'发生变化，会产生什么连锁反应？",
                "'{topic}'和更宏观的规律之间有什么联系？",
                "关于'{topic}'，还存在哪些未解之谜？",
            ],
        }

    def generate(
        self,
        curiosity: Dict[str, Any],
        gaps: List[Dict[str, Any]],
        tokenizer_map: Optional[Dict[int, str]] = None,
    ) -> Dict[str, Any]:
        score = curiosity["score"]
        qtype = "clarify" if score < 0.35 else ("extend" if score < 0.65 else "explore")

        topic = "这件事"
        if gaps and tokenizer_map:
            tok_id = gaps[0]["predicted_id"]
            topic = tokenizer_map.get(tok_id, f"概念_{tok_id}")
        elif gaps:
            topic = f"位置_{gaps[0]['token_idx']}"

        template = random.choice(self._templates[qtype])
        question_text = template.format(topic=topic)

        quality = 0.5 + (0.3 * gaps[0]["gap_score"] if gaps else 0) + 0.2 * score
        quality = min(quality, 1.0)

        return {"text": question_text, "type": qtype, "target_topic": topic, "quality_score": quality, "curiosity_score": score}


class AskGate:
    """前额叶抑制控制模拟"""

    def __init__(self, config: QuestioningConfig):
        self.config = config
        self._last_ask_step = -1000
        self._asked_questions = set()

    def decide(self, curiosity: Dict[str, Any], question: Dict[str, Any], eci: float, current_step: int) -> Dict[str, Any]:
        cfg = self.config
        score, quality = curiosity["score"], question["quality_score"]

        if score < cfg.ask_threshold:
            return {"should_ask": False, "urgency": 0.0, "reason": "好奇度不足"}
        if eci < cfg.eci_min:
            return {"should_ask": False, "urgency": 0.0, "reason": "意识水平过低"}
        if current_step - self._last_ask_step < cfg.cooldown_steps:
            return {"should_ask": False, "urgency": 0.0, "reason": "冷却期中"}
        if quality < 0.4:
            return {"should_ask": False, "urgency": 0.0, "reason": "问题质量过低"}
        if question["text"] in self._asked_questions:
            return {"should_ask": False, "urgency": 0.0, "reason": "重复问题"}

        urgency = min(score * 0.4 + quality * 0.3 + min(eci, 1.0) * 0.3, 1.0)
        self._last_ask_step = current_step
        self._asked_questions.add(question["text"])
        return {"should_ask": True, "urgency": urgency, "reason": "通过门控"}


class AnswerIntegrator:
    """评估回答价值，更新认知状态"""

    def __init__(self, config: QuestioningConfig):
        self.config = config
        self._history = []

    def integrate(
        self,
        question: Dict[str, Any],
        answer_text: str,
        pre_state: Dict[str, torch.Tensor],
        post_state: Dict[str, torch.Tensor],
    ) -> Dict[str, Any]:
        cfg = self.config
        delta = 0.0
        count = 0
        for key in ["fused", "gen1", "gen2", "gen3"]:
            if key in pre_state and key in post_state:
                delta += (post_state[key] - pre_state[key]).norm().item()
                count += 1
        state_delta = delta / max(count, 1)
        gain = min(state_delta / 20.0, 1.0)

        if gain > cfg.gain_baseline:
            satisfaction = min((gain - cfg.gain_baseline) / 0.5, 1.0)
        else:
            satisfaction = max((gain - cfg.gain_baseline) / cfg.gain_baseline, -1.0)

        reward = (cfg.satisfaction_bonus if satisfaction > 0 else cfg.frustration_penalty) + gain * 0.1

        record = {
            "question": question["text"],
            "answer": answer_text,
            "gain": gain,
            "satisfaction": satisfaction,
            "state_delta": state_delta,
            "reward": reward,
        }
        self._history.append(record)
        return record

    def get_learning_summary(self) -> Dict[str, Any]:
        if not self._history:
            return {"total_qa": 0, "avg_gain": 0.0, "avg_reward": 0.0, "positive_ratio": 0.0}
        gains = [h["gain"] for h in self._history]
        rewards = [h["reward"] for h in self._history]
        satisfactions = [h["satisfaction"] for h in self._history]
        return {
            "total_qa": len(self._history),
            "avg_gain": sum(gains) / len(gains),
            "avg_reward": sum(rewards) / len(rewards),
            "positive_ratio": sum(1 for s in satisfactions if s > 0) / len(satisfactions),
        }
