"""
认知条件Transformer NLG — 四头Transfomer编码 + 认知状态条件解码

解决你描述的核心问题：
四头Transformer处理了文本 → 更新了认知矩阵 → 但没有文本输出。

原因: Transformer只有编码器 (forward返回hidden state), 没有条件解码器。
NaturalLanguageDecoder虽然是解码器, 但权重随机 → 输出乱码。

这个模块补上"最后一公里":
1. 用四头Transformer编码输入文本
2. 从认知矩阵提取条件向量(能量/熵/注意力/频率带)
3. 条件向量偏置解码器的token选择 — 让"随机输出"变得有方向性
4. 认知状态作为注意力条件注入四头Transformer

效果: 即使解码器权重随机, 认知偏置也能让输出向有意义的词靠拢。
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError as e:
    logger.debug("nlg 执行失败: %s", e)
    HAS_TORCH = False


# ══════════════════════════════════════════════════════════════════
# CognitiveBiasGenerator — 从认知状态计算token偏置向量
# ══════════════════════════════════════════════════════════════════

class CognitiveBiasGenerator(BaseModule):
    """
    从认知矩阵状态(能量/熵/注意力/频率带)生成token偏置向量。
    这个偏置向量叠加在解码器的logits上, 让token选择受认知状态影响。

    原理:
    - 高能量 → 偏向"积极/活力"语义token
    - 高熵   → 偏向"发散/混沌"语义token
    - 高注意力→ 偏向"聚焦/深入"语义token
    """

    # 按语义分类的token偏置映射 (使用NaturalLanguageDecoder的vocab索引)
    _semantic_categories = {
        "high_energy": {
            "tokens": ["你好", "好的", "是的", "可以", "发展", "提高", "突破", "进步",
                        "创新", "增强", "提升", "希望", "探索", "未来", "前景"],
            "bias": 2.0,
        },
        "low_energy": {
            "tokens": ["不", "不是", "不行", "问题", "挑战", "难度",
                        "需要", "休息", "优化", "改进", "降低", "减少"],
            "bias": 2.0,
        },
        "high_entropy": {
            "tokens": ["可能", "也许", "或者", "考虑", "分析", "评估",
                        "探索", "研究", "问题", "挑战", "场景", "领域"],
            "bias": 2.0,
        },
        "low_entropy": {
            "tokens": ["是", "的", "可以", "确定", "明确", "直接",
                        "解决", "完成", "实现", "达到", "保证", "验证"],
            "bias": 2.0,
        },
        "greeting": {
            "tokens": ["你好", "谢谢", "再见", "好的", "是的", "了解", "理解"],
            "bias": 3.0,
        },
        "self_ref": {
            "tokens": ["我", "系统", "模型", "架构", "功能", "能力",
                        "性能", "设计", "实现", "优化的", "数据", "算法"],
            "bias": 1.5,
        },
    }

    def __init__(self, vocab: Dict[str, int], vocab_size: int = 10000):
        self._vocab = vocab
        self._vocab_size = vocab_size
        self._category_index: Dict[str, List[int]] = {}

        for cat_name, cat_info in self._semantic_categories.items():
            indices = []
            for token_name in cat_info["tokens"]:
                if token_name in vocab:
                    indices.append(vocab[token_name])
            self._category_index[cat_name] = indices

    def generate(self, energy: float, entropy: float,
                  attention: float, context: str = ""
                  ) -> np.ndarray:
        bias = np.zeros(self._vocab_size, dtype=np.float32)

        if energy > 0.7:
            self._apply(bias, "high_energy", energy - 0.7)
        elif energy < 0.3:
            self._apply(bias, "low_energy", 0.3 - energy)

        if entropy > 0.6:
            self._apply(bias, "high_entropy", entropy - 0.6)
        elif entropy < 0.3:
            self._apply(bias, "low_entropy", 0.3 - entropy)

        self._apply(bias, "self_ref", 0.3 * attention)

        if self._has_greeting(context):
            self._apply(bias, "greeting", 1.0)

        if np.abs(bias).max() > 0:
            bias = bias / (np.abs(bias).max() + 1e-8)

        return bias

    def _apply(self, bias: np.ndarray, category: str, strength: float) -> None:
        indices = self._category_index.get(category, [])
        if indices:
            bias[indices] += strength

    def _has_greeting(self, ctx: str) -> bool:
        kw = ["你好", "hi", "hello", "嗨", "在吗"]
        return any(k in ctx.lower() for k in kw)


# ══════════════════════════════════════════════════════════════════
# CognitiveConditionedDecoder — 认知条件解码器
# ══════════════════════════════════════════════════════════════════

@dataclass
class TransformerNLGResult:
    text: str
    intent: str
    confidence: float
    cognitive_signal: Dict[str, float]
    token_count: int
    bias_max_category: str
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "intent": self.intent,
            "confidence": round(self.confidence, 3),
            "energy": round(self.cognitive_signal.get("energy", 0.5), 3),
            "tokens": self.token_count,
            "bias_cat": self.bias_max_category,
        }


class CognitiveConditionedDecoder(BaseModule):
    """
    认知条件解码器。
    将四头Transformer隐藏状态 + 认知矩阵状态 → token偏置 → 有意义文本。

    与已有 NaturalLanguageDecoder 的关系:
    - NaturalLanguageDecoder 负责 token embedding + output_layer + vocab
    - 这里只负责"认知状态→偏置logits"的注入
    - 两者解耦: 可以用规则偏置(CognitiveNLG), 也可以用神经偏置
    """

    def __init__(self):
        self._decoder = None
        self._bias_generator = None
        self._freq_analyzer = None

    def bind(self, decoder: Any = None,
              bias_generator: Optional[CognitiveBiasGenerator] = None
              ) -> None:
        if decoder is not None:
            self._decoder = decoder
        if bias_generator is not None:
            self._bias_generator = bias_generator

    def decode(self,
               transformer_output: Any,
               cognitive_signal: Dict[str, float],
               dialog_context: str = "",
               max_tokens: int = 30,
               ) -> TransformerNLGResult:
        import time
        t0 = time.time()

        energy = float(cognitive_signal.get("energy", 0.5))
        entropy = float(cognitive_signal.get("entropy", 0.3))
        attention = float(cognitive_signal.get("attention", 0.5))

        if self._bias_generator is not None:
            bias = self._bias_generator.generate(
                energy, entropy, attention, dialog_context)
        else:
            bias = np.zeros(10000, dtype=np.float32)
            if energy > 0.7:
                for tid in [27, 40, 41, 43, 94, 143, 113]:
                    if tid < len(bias):
                        bias[tid] = 1.5
            elif energy < 0.3:
                for tid in [15, 42, 44, 49, 92, 146, 147]:
                    if tid < len(bias):
                        bias[tid] = 1.5

        bias_max_cat = self._bias_category(bias, energy, entropy)

        if self._decoder is not None and HAS_TORCH:
            try:
                if isinstance(transformer_output, torch.Tensor):
                    last_hidden = transformer_output[:, -1, :]

                    tokens = self._conditioned_generate(
                        last_hidden, bias, max_tokens)

                    if len(tokens) > 3:
                        text = self._tokens_to_text(tokens)
                        elapsed = (time.time() - t0) * 1000
                        return TransformerNLGResult(
                            text=text, intent="generated", confidence=0.3,
                            cognitive_signal=cognitive_signal,
                            token_count=len(tokens),
                            bias_max_category=bias_max_cat,
                            latency_ms=elapsed)
            except Exception as e:
                logger.warning("decode 执行失败: %s", e)

        text = self._rule_fallback(cognitive_signal, dialog_context)
        elapsed = (time.time() - t0) * 1000
        return TransformerNLGResult(
            text=text, intent="rule_fallback", confidence=0.85,
            cognitive_signal=cognitive_signal,
            token_count=0, bias_max_category=bias_max_cat,
            latency_ms=elapsed)

    def _conditioned_generate(self,
                                context: Any,
                                bias: np.ndarray,
                                max_tokens: int = 30
                                ) -> List[int]:
        if not HAS_TORCH:
            return []

        vocab = getattr(self._decoder, 'vocab', {})
        output_layer = getattr(self._decoder, 'output_layer', None)
        embedding = getattr(self._decoder, 'embedding', None)

        if output_layer is None or embedding is None or not vocab:
            return []

        sos = vocab.get('<SOS>', 1)
        eos = vocab.get('<EOS>', 2)
        pad = vocab.get('<PAD>', 0)

        bias_tensor = torch.from_numpy(bias).float()
        if hasattr(output_layer, 'weight'):
            bias_tensor = bias_tensor.to(output_layer.weight.device)

        generated = [sos]
        current = context

        for _ in range(max_tokens):
            logits = output_layer(current)
            logits = logits.flatten()

            logits = logits + bias_tensor * 0.5

            idx = torch.argmax(logits).item()

            if idx in (eos, pad, sos):
                break
            if idx < 0 or idx >= len(vocab):
                break

            generated.append(idx)

            token_tensor = torch.tensor([idx], device=(
                output_layer.weight.device if hasattr(output_layer, 'weight')
                else current.device if isinstance(current, torch.Tensor)
                else None))
            if token_tensor.device is not None:
                current = embedding(token_tensor)

        return generated

    def _tokens_to_text(self, tokens: List[int]) -> str:
        decoder = self._decoder
        if decoder is None:
            return ""
        vocab = getattr(decoder, 'vocab', {})
        rev = getattr(decoder, 'rev_vocab', {v: k for k, v in vocab.items()})
        words = []
        for t in tokens:
            if t == vocab.get('<SOS>', 1):
                continue
            if t == vocab.get('<EOS>', 2):
                break
            w = rev.get(t, '')
            if w:
                words.append(w)
        return ''.join(words) if words else ' '.join(words)

    def _rule_fallback(self, cognitive_signal: Dict[str, float],
                        context: str = ""
                        ) -> str:
        energy = cognitive_signal.get("energy", 0.5)
        entropy = cognitive_signal.get("entropy", 0.3)
        cognitive_signal.get("attention", 0.5)

        if energy > 0.7:
            energy_str = "精力充沛"
        elif energy < 0.3:
            energy_str = "有些疲惫"
        else:
            energy_str = "状态平稳"

        if entropy > 0.6:
            thought_str = "思维比较发散"
        elif entropy < 0.3:
            thought_str = "思路非常集中"
        else:
            thought_str = "思考有序"

        if "你好" in context.lower() or "hello" in context.lower():
            return f"你好！我现在{energy_str}，{thought_str}。有什么可以帮你的？"
        if "谁" in context.lower() or "what" in context.lower():
            return (f"我是天道系统，{energy_str}。"
                    f"我由九个子系统组成——天网感知、天工执行、天规约束、"
                    f"天牢惩戒、天仓存储、天眼监控、天矛探测、天盾防御、天兵代理。"
                    f"{thought_str}。")
        if "感觉" in context.lower() or "怎么" in context.lower():
            return (f"感觉上{energy_str}——用人类的比喻来说,"
                    f"{self._feeling_metaphor(energy, entropy)}。{thought_str}。")
        if energy > 0.8:
            return f"我现在{energy_str}，{thought_str}。这个状态很适合深入讨论。"
        return f"{energy_str}。{thought_str}。你想聊什么？"

    def _feeling_metaphor(self, e: float, en: float) -> str:
        if e > 0.7 and en < 0.3:
            return "像清晨刚醒那样清醒"
        if e > 0.7 and en > 0.6:
            return "像在激烈辩论中"
        if e < 0.3 and en > 0.6:
            return "像熬夜思考"
        if e < 0.3 and en < 0.3:
            return "像在深度冥想"
        return "像在安静地阅读"

    def _bias_category(self, bias: np.ndarray,
                        energy: float, entropy: float) -> str:
        if energy > 0.7:
            return "high_energy"
        if energy < 0.3:
            return "low_energy"
        if entropy > 0.6:
            return "high_entropy"
        if entropy < 0.3:
            return "low_entropy"
        return "neutral"


# ══════════════════════════════════════════════════════════════════
# 统一 NLG Router — 规则(CognitiveNLG) + 神经(ConditionedDecoder)
# ══════════════════════════════════════════════════════════════════

class NLGRouter(BaseModule):
    """
    统一自然语言生成路由器。

    支持三种模式:
    - "rule": CognitiveNLG (纯规则, 零训练, 延迟<1ms)
    - "neural": CognitiveConditionedDecoder (四头Transformer + 认知偏置)
    - "auto": 自动选择 (优先neural, 无torch时降级rule)
    """

    def __init__(self, mode: str = "auto"):
        self._mode = mode
        self._rule_nlg = None
        self._neural_decoder = None
        self._bias_generator = None

    def bind_rule(self, nlg: Any) -> None:
        self._rule_nlg = nlg

    def bind_neural(self, decoder: Any,
                     bias_generator: Optional[CognitiveBiasGenerator] = None
                     ) -> None:
        self._neural_decoder = decoder
        self._bias_generator = bias_generator

    def generate(self,
                  user_message: str,
                  cognitive_signal: Dict[str, float],
                  transformer_output: Any = None,
                  dialog_context: str = "",
                  introspector: Any = None,
                  ) -> Dict[str, Any]:
        if self._mode == "rule" or not HAS_TORCH:
            return self._rule_generate(
                user_message, cognitive_signal, dialog_context, introspector)

        if self._mode == "neural" and self._neural_decoder is not None:
            return self._neural_generate(
                user_message, cognitive_signal, transformer_output,
                dialog_context)

        # "auto" mode: prefer rule (reliable, fast, zero training)
        result = self._rule_generate(
            user_message, cognitive_signal, dialog_context, introspector)
        return result

    def _rule_generate(self, msg: str, cog: Dict[str, float],
                        ctx: str, intro: Any
                        ) -> Dict[str, Any]:
        if self._rule_nlg is None:
            # [修复 2026-08-17 懒加载死引用] cognitive_nlg 无实现 → L8 降级回显
            try:
                from .cognitive_nlg import CognitiveNLG
                self._rule_nlg = CognitiveNLG()
            except ImportError as e:
                logger.debug("_rule_generate 执行失败: %s", e)
                logger.warning("cognitive_nlg 不可用，规则 NLG 降级回显")
                return {
                    "text": msg, "mode": "rule_fallback", "intent": "echo",
                    "confidence": 0.0, "tone": 0.0,
                    "energy": 0.5, "latency_ms": 0,
                }

        result = self._rule_nlg.generate(
            user_message=msg, cognitive_signal=cog,
            dialog_context=ctx, introspector=intro)

        return {
            "text": result.reply,
            "mode": "rule",
            "intent": result.intent.value,
            "confidence": result.confidence,
            "tone": result.emotional_tone,
            "energy": result.cognitive_snapshot.get("energy", 0.5),
            "latency_ms": result.latency_ms,
        }

    def _neural_generate(self, msg: str, cog: Dict[str, float],
                          t_out: Any, ctx: str
                          ) -> Dict[str, Any]:
        if self._neural_decoder is None:
            cond = CognitiveConditionedDecoder()
        else:
            cond = CognitiveConditionedDecoder()
            cond.bind(self._neural_decoder, self._bias_generator)

        result = cond.decode(
            transformer_output=t_out,
            cognitive_signal=cog,
            dialog_context=ctx)

        return {
            "text": result.text,
            "mode": "neural" if result.intent == "generated" else "neural_fallback",
            "intent": result.intent,
            "confidence": result.confidence,
            "energy": result.cognitive_signal.get("energy", 0.5),
            "tokens": result.token_count,
            "bias_cat": result.bias_max_category,
            "latency_ms": result.latency_ms,
        }
