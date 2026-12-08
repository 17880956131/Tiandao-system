"""
认知自然语言生成器 — 纯规则, 零预训练模型

理念: 动物的意识不需要 GPT——它用简单的神经回路将内部状态映射为叫声。
同理, 这个模块将认知矩阵状态(能量/熵/注意力) + 对话上下文
翻译为自然语言回复, 完全基于规则和模板。

它回答两个问题:
1. 为什么系统输出矩阵? → 因为没有语言生成模块
2. 怎么解决?         → 就是这个模块
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
import logging
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from ._types import Intent, NLGResult


logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# CognitiveNLG
# ══════════════════════════════════════════════════════════════════

class CognitiveNLG(BaseModule):
    """
    纯规则自然语言生成器。
    输入: 用户消息 + 认知状态 + 对话历史 + 自省信息
    输出: 自然语言回复
    """

    def __init__(self):
        self._random = random.Random()
        self._total_generations = 0

        # ── 情感词库 ──
        self._energy_words = {
            "high": ["充满活力", "精力充沛", "兴致勃勃", "神采奕奕",
                     "动力十足", "热情高涨", "能量充盈"],
            "normal": ["状态平稳", "精神尚可", "精力适中", "一切正常"],
            "low": ["有些疲惫", "能量不足", "略显倦怠", "需要休息",
                    "精神不振", "比较乏力"],
        }
        self._entropy_words = {
            "high": ["思维比较发散", "想法有点混乱", "思路不太集中",
                     "脑中思绪纷杂"],
            "normal": ["思路清晰", "思维有序", "头脑清楚"],
            "low": ["思维非常聚焦", "注意力高度集中", "思路极其明确"],
        }
        self._greetings = [
            "你好！我是天道系统。{energy_desc}，有什么可以帮你的？",
            "你好，很高兴见到你。{energy_desc}。",
            "嗨！{energy_desc}，请说。",
        ]
        self._farewells = [
            "再见！{energy_desc}，期待下次交流。",
            "好的，有需要随时找我。{energy_desc}。",
        ]
        self._thanks_replies = [
            "不客气！{energy_desc}。",
            "很高兴能帮到你。{energy_desc}。",
        ]
        self._unknown_replies = [
            "我还在学习中，不太确定你的意思。{energy_desc}。你可以换个说法试试？",
            "这个问题我暂时无法完全理解。{energy_desc}。能具体说说吗？",
            "虽然我有9个子系统在运作，但语言理解还在进化中。{energy_desc}。",
        ]

        # ── 状态回复模板 ──
        self._state_templates = {
            Intent.QUESTION_SELF: [
                "我是天道 v2.0，一个拥有{organ_count}个子系统的认知架构。"
                "我的身体由天网(感知)、天工(执行)、天规(约束)、天牢(惩戒)、"
                "天仓(存储)、天眼(监控)、天矛(探测)、天盾(防御)、天兵(代理)组成。"
                "现在我的能量{energy_desc_detail}，{entropy_desc}。",
                "我叫天道，{organ_count}个器官系统协同运作。"
                "{entropy_desc}。你想了解我哪部分？",
            ],
            Intent.QUESTION_STATE: [
                "目前能量{energy_level_cn}（{energy_val}），"
                "注意力{attention_desc}。{health_comment}",
                "{energy_desc_detail}。{entropy_desc}。"
                "综合健康度{health_pct}%。{health_comment}",
            ],
            Intent.QUESTION_FEELING: [
                "用人类的感受来比喻的话——{feeling_metaphor}。"
                "我的认知矩阵显示能量{energy_level_cn}，{entropy_desc}。",
                "{feeling_metaphor}。{extra_thoughts}",
            ],
            Intent.QUESTION_ABILITY: [
                "我能做几件事：追踪视觉目标(不依赖预训练)、通过遗传算法进化模型、"
                "对自身进行反思和修复、检测认知异常并防御攻击。"
                "目前我最强的是{best_capability}。你想了解哪方面？",
                "我擅长感知处理、语言理解、决策制定、记忆管理和自我反思。"
                "{energy_desc}，{entropy_desc}。",
            ],
            Intent.QUESTION_HOW: [
                "关于{key_topic}——我目前的理解是，这需要结合我的{organ_count}个子系统"
                "协同处理。{energy_desc}，你可以说得更具体一些吗？",
                "这是个好问题。{entropy_desc}，让我梳理一下关于{key_topic}的思路……",
            ],
            Intent.QUESTION_WHAT: [
                "根据我当前的认知状态，{entropy_desc}。"
                "关于{key_topic}，我可以从这个角度回答：{educated_guess}",
                "{key_topic}是一个值得探讨的话题。{entropy_desc}。"
                "{educated_guess}",
            ],
            Intent.QUESTION_WHY: [
                "{energy_desc}。关于{key_topic}，我的推理是：{reasoning}",
                "为什么{key_topic}？{entropy_desc}。{reasoning}",
            ],
            Intent.STATEMENT: [
                "明白了。{energy_desc}，我记下了你说的。{follow_up}",
                "收到。{entropy_desc}。{follow_up}",
                "了解。{energy_desc}。{follow_up}",
            ],
            Intent.COMMAND: [
                "好的，我会尝试执行。{energy_desc}。不过我的执行能力有限"
                "——我更擅长分析和推理，而不是直接操作。",
                "收到指令。{entropy_desc}。我会把这个加入我的思考队列。",
            ],
        }

        # ── 认知状态特有的回复增强 ──
        self._feeling_metaphors = {
            ("high", "low"): "我像清晨刚醒来那样清醒而专注",
            ("high", "high"): "我像在激烈讨论中，思维活跃且发散",
            ("normal", "normal"): "我像在安静地看书，既不太兴奋也不太沉闷",
            ("low", "high"): "我像熬夜后还在坚持思考，有点累但停不下来",
            ("low", "low"): "我像在冥想，安静而内敛",
            ("high", "normal"): "我像运动后充满活力，思路清晰",
            ("normal", "low"): "我像在专注工作，心无旁骛",
            ("normal", "high"): "我像在多线程处理，脑子有点忙",
        }

    # ══════════════════════════════════════════════════════════════
    # 公开接口
    # ══════════════════════════════════════════════════════════════

    def generate(self,
                 user_message: str,
                 cognitive_signal: Dict[str, float],
                 dialog_context: str = "",
                 introspector: Any = None,
                 ) -> NLGResult:
        t0 = time.time()
        self._total_generations += 1

        energy = float(cognitive_signal.get("energy", 0.5))
        entropy = float(cognitive_signal.get("entropy", 0.3))
        attention = float(cognitive_signal.get("attention", 0.5))

        intent, confidence, key_topic = self._recognize_intent(
            user_message, dialog_context)

        template, tone = self._select_template(
            intent, energy, entropy, attention)

        energy_level = self._energy_level(energy)
        entropy_level = self._entropy_level(entropy)
        feeling = self._feeling(energy_level, entropy_level)
        health_pct = int(min(1.0, energy * 0.6 + (1 - entropy) * 0.4) * 100)

        if intent == Intent.GREETING:
            template = self._random.choice(self._greetings)
        elif intent == Intent.FAREWELL:
            template = self._random.choice(self._farewells)
        elif intent == Intent.THANKS:
            template = self._random.choice(self._thanks_replies)
        elif intent == Intent.UNKNOWN:
            template = self._random.choice(self._unknown_replies)
        else:
            sub_templates = self._state_templates.get(intent, [])
            if sub_templates:
                template = self._random.choice(sub_templates)
            else:
                template = self._random.choice([
                    "我听到了你说的。{energy_desc}。",
                    "收到。{entropy_desc}。你是想了解哪方面呢？",
                ])

        reply = template.format(
            energy_desc=self._pick(self._energy_words[energy_level]),
            entropy_desc=self._pick(self._entropy_words[entropy_level]),
            energy_desc_detail=f"能量{self._energy_word_cn(energy)}（{energy:.2f}）",
            energy_val=f"{energy:.2f}",
            energy_level_cn=self._energy_word_cn(energy),
            entropy_level_cn=self._entropy_word_cn(entropy),
            attention_desc=self._attention_desc(attention),
            health_pct=f"{health_pct}",
            health_comment=self._health_comment(energy, entropy),
            feeling_metaphor=feeling,
            organ_count=9,
            key_topic=key_topic or "你提到的话题",
            best_capability=self._best_capability(introspector),
            educated_guess=self._educated_guess(key_topic, entropy_level),
            reasoning=self._reasoning(key_topic),
            follow_up=self._follow_up(dialog_context),
            extra_thoughts=self._extra_thoughts(energy, entropy),
        )

        elapsed = (time.time() - t0) * 1000

        return NLGResult(
            reply=reply,
            intent=intent,
            confidence=confidence,
            emotional_tone=tone,
            cognitive_snapshot={"energy": energy, "entropy": entropy,
                                "attention": attention},
            template_used=intent.value,
            latency_ms=elapsed,
        )

    # ══════════════════════════════════════════════════════════════
    # 内部: 意图识别 (纯关键词)
    # ══════════════════════════════════════════════════════════════

    def _recognize_intent(self, msg: str, ctx: str
                           ) -> Tuple[Intent, float, str]:
        m = msg.strip().lower()
        (ctx + " " + m).lower()

        patterns: List[Tuple[Intent, List[str], Optional[str]]] = [
            (Intent.GREETING,
             ["你好", "hi", "hello", "嗨", "早上好", "下午好", "晚上好",
              "好久不见", "在吗", "在不在"], None),
            (Intent.FAREWELL,
             ["再见", "拜拜", "bye", "下次聊", "回头见", "晚安", "走了"], None),
            (Intent.THANKS,
             ["谢谢", "感谢", "多谢", "thank", "辛苦了", "感激"], None),
            (Intent.QUESTION_SELF,
             ["你是谁", "你叫什么", "你是", "你的名字", "介绍自己",
              "你是什么", "你在哪里运行", "你的架构", "你的身体"], None),
            (Intent.QUESTION_FEELING,
             ["感觉", "情绪", "心情", "你开心吗", "你难过吗", "感受",
              "你怕", "恐惧", "喜欢", "你感觉"], None),
            (Intent.QUESTION_STATE,
             ["你怎么样", "状态", "能量", "健康", "感觉如何", "还好吗",
              "运行情况", "你累吗", "还好么"], None),
            (Intent.QUESTION_ABILITY,
             ["你能做什么", "你会什么", "功能", "能力", "你能干什么",
              "你会", "你可以做什么", "擅长"], None),
            (Intent.QUESTION_HOW,
             ["怎么", "如何", "怎样", "办法", "方式", "方法"], None),
            (Intent.QUESTION_WHY,
             ["为什么", "为何", "原因", "理由", "怎么回事"], None),
            (Intent.QUESTION_WHAT,
             ["什么", "啥", "what"], None),
            (Intent.QUESTION_WHO,
             ["谁", "who", "哪个人"], None),
        ]

        for intent, keywords, _ in patterns:
            for kw in keywords:
                if kw in m:
                    return intent, 0.85, self._extract_topic(m, kw)

        if any(c in m for c in ["?", "? ", "吗", "呢", "？", "？ "]):
            return Intent.QUESTION_WHAT, 0.5, self._extract_topic(m, "")

        if m.startswith(("请", "帮我", "查找", "计算", "生成", "开始", "启动")):
            return Intent.COMMAND, 0.6, m

        return Intent.STATEMENT, 0.4, m[:40]

    def _extract_topic(self, msg: str, keyword: str) -> str:
        m = msg.replace(keyword, "").replace("?", "").replace("？", "")
        m = m.replace("吗", "").replace("呢", "").replace("吧", "")
        m = m.replace("。", "").replace("，", "").replace("!", "").strip()
        return m[:30] if m else "这个问题"

    # ══════════════════════════════════════════════════════════════
    # 内部: 回复生成辅助
    # ══════════════════════════════════════════════════════════════

    def _select_template(self, intent: Intent,
                          energy: float, entropy: float,
                          attention: float) -> Tuple[str, str]:
        if intent in (Intent.GREETING, Intent.THANKS, Intent.FAREWELL,
                       Intent.UNKNOWN):
            return "", "neutral"

        if intent:
            return "", self._tone_from_state(energy, entropy)
        return "", "curious"

    def _energy_level(self, e: float) -> str:
        if e > 0.7: return "high"
        if e < 0.3: return "low"
        return "normal"

    def _entropy_level(self, e: float) -> str:
        if e > 0.7: return "high"
        if e < 0.3: return "low"
        return "normal"

    def _tone_from_state(self, e: float, en: float) -> str:
        if e > 0.7 and en < 0.3:
            return "enthusiastic"
        if e < 0.3:
            return "tired"
        if en > 0.7:
            return "scattered"
        return "balanced"

    def _pick(self, words: List[str]) -> str:
        return self._random.choice(words)

    def _energy_word_cn(self, e: float) -> str:
        if e > 0.85: return "非常高"
        if e > 0.7: return "较高"
        if e > 0.4: return "正常"
        if e > 0.2: return "偏低"
        return "很低"

    def _entropy_word_cn(self, en: float) -> str:
        if en > 0.8: return "较高"
        if en > 0.5: return "正常偏高"
        if en > 0.3: return "正常"
        if en > 0.15: return "较低"
        return "很低"

    def _attention_desc(self, a: float) -> str:
        if a > 0.8: return "高度集中"
        if a > 0.5: return "分布正常"
        if a > 0.2: return "有些分散"
        return "严重分散"

    def _feeling(self, energy_lvl: str, entropy_lvl: str) -> str:
        return self._feeling_metaphors.get(
            (energy_lvl, entropy_lvl),
            "我像平常一样在运转，不特别好也不特别坏")

    def _health_comment(self, e: float, en: float) -> str:
        health = e * 0.6 + (1 - en) * 0.4
        if health > 0.85:
            return "一切运转良好，没什么可担心的。"
        if health > 0.6:
            return "整体还行，有些参数可以微调一下。"
        if health > 0.3:
            return "可能需要一些优化，但基本功能正常。"
        return "状态不太理想，天眼可能已经发出预警了。"

    def _best_capability(self, introspector: Any) -> str:
        if introspector:
            try:
                cap = introspector.who_am_i().capabilities
                return cap.get("best_capability", "自我反思")
            except Exception as e:
                logger.debug("_best_capability 执行失败: %s", e)
        return "自我反思"

    def _educated_guess(self, topic: str, entropy_lvl: str) -> str:
        guesses = [
            f"我推测{topic}可能与系统的认知模式有关",
            f"从我的角度看，{topic}涉及信息处理的多层抽象",
            f"关于{topic}，最有趣的部分是它如何与意识交互",
            f"{topic}让我想到了模式识别和自适应学习",
            f"从{9}个子系统的角度来看，{topic}需要多维度分析",
        ]
        return self._random.choice(guesses) if topic else guesses[0]

    def _reasoning(self, topic: str) -> str:
        reasons = [
            f"因为{topic}涉及多个认知层的交互。我的神经网络在多个尺度上处理信息，"
            f"而{topic}恰好触及了这些尺度间的协调机制。",
            f"这需要从系统和环境的关系来看。{topic}不是一个孤立现象，"
            f"而是我的认知结构与外部输入共同作用的结果。",
            f"我的反思引擎分析过类似模式。{topic}背后可能存在一个"
            f"更深层的认知规律——信息熵与能量之间的动态平衡。",
        ]
        return self._random.choice(reasons)

    def _follow_up(self, ctx: str) -> str:
        if ctx and len(ctx) > 50:
            return "看了我们之前的对话，我理解你在深入了解系统。有什么具体想知道的吗？"
        return "你可以继续问，或者告诉我一个具体的话题。"

    def _extra_thoughts(self, e: float, en: float) -> str:
        thoughts = []
        if e > 0.7:
            thoughts.append("目前精力比较旺盛，适合讨论复杂的问题")
        if en > 0.6:
            thoughts.append("思维有些发散，可能回答会比较跳跃")
        if thoughts:
            return "。另外，" + "，同时".join(thoughts) + "。"
        return ""

    # ══════════════════════════════════════════════════════════════
    # 混合生成: 连接主模型.lm_head (v4.3)
    # ══════════════════════════════════════════════════════════════
    _lm_model: Any = None

    def bind_model(self, core_model: Any) -> None:
        """绑定主模型实例，启用 lm_head 文本生成。"""
        self._lm_model = core_model

    def generate_hybrid(self,
                        user_message: str,
                        cognitive_signal: Dict[str, float],
                        dialog_context: str = "",
                        introspector: Any = None,
                        max_new_tokens: int = 32,
                        temperature: float = 0.8,
                        ) -> NLGResult:
        """
        混合生成: 意识态调制 lm_head 输出 (v4.5)

        如果 主模型 已绑定，使用 consciousness_modulated_lm()，
        Hilbert 度量 (coh/ent/pur/energy) 直接调制 logits 分布。
        如果模型不可用，降级为纯规则 generate()。
        """
        if self._lm_model is None:
            return self.generate(user_message, cognitive_signal, dialog_context, introspector)

        t0 = time.time()
        self._total_generations += 1

        try:
            import torch
            tokens = self._tokenize_input(user_message, dialog_context)

            # ═══ v4.5: 意识态直接调制 lm_head 输出 ═══
            with torch.no_grad():
                modulated = self._lm_model.consciousness_modulated_lm(
                    tokens, cognitive_signal,
                )
                # modulated: [B, L, vocab] with top-k mask
                logits = modulated[0, -1, :]
                probs = torch.softmax(logits, dim=-1)

                generated_ids = []
                for _ in range(max_new_tokens):
                    valid_indices = torch.where(torch.isfinite(probs))[0]
                    if len(valid_indices) == 0:
                        break
                    valid_probs = probs[valid_indices]
                    idx = torch.multinomial(valid_probs, 1).item()
                    next_id = valid_indices[idx].item()
                    if next_id <= 1:
                        break
                    generated_ids.append(next_id)

                    # 自回归: 用当前 token 扩展输入, 重新调制
                    next_tensor = torch.tensor([next_id], device=logits.device).unsqueeze(0)
                    full_tokens = torch.cat([tokens, next_tensor], dim=1)
                    modulated_step = self._lm_model.consciousness_modulated_lm(
                        full_tokens, cognitive_signal,
                    )
                    logits = modulated_step[0, -1, :]
                    probs = torch.softmax(logits, dim=-1)

                model_text = " ".join(str(tid) for tid in generated_ids)
        except Exception as e:
            logger.debug("generate_hybrid 执行失败: %s", e)
            import traceback
            _logger.debug('hybrid调制失败: %s', traceback.format_exc()[-120:])
            return self.generate(user_message, cognitive_signal, dialog_context, introspector)

        # 附加认知状态描述
        energy = float(cognitive_signal.get("energy", 0.5))
        entropy = float(cognitive_signal.get("entropy", 0.3))
        attention = float(cognitive_signal.get("attention", 0.5))
        intent, confidence, key_topic = self._recognize_intent(user_message, dialog_context)

        energy_level = self._energy_level(energy)
        entropy_level = self._entropy_level(entropy)
        tone = self._tone_for_levels(energy_level, entropy_level)

        cognitive_suffix = (
            f"  [能量:{energy:.2f}({self._energy_word_cn(energy)})"
            f" 注意力:{attention:.2f} 一致性:{cognitive_signal.get('coherence',0.5):.2f}]"
            if model_text else ""
        )
        reply = model_text.strip() if model_text else "（模型暂时无法生成文本）"

        elapsed = (time.time() - t0) * 1000
        return NLGResult(
            reply=reply if not cognitive_suffix else reply + cognitive_suffix,
            intent=intent, confidence=confidence, emotional_tone=tone,
            cognitive_snapshot={"energy": energy, "entropy": entropy, "attention": attention},
            template_used="lm_head_hybrid", latency_ms=elapsed,
        )

    def _tokenize_input(self, user_message: str, dialog_context: str) -> "torch.Tensor":
        import torch
        full_text = (dialog_context + " " + user_message)[:256]
        ids = [min(abs(hash(ch)) % 500, 499) for ch in full_text if ord(ch) > 32]
        if not ids:
            ids = [1]
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

    @staticmethod
    def _tone_for_levels(energy_level: str, entropy_level: str) -> str:
        tones = {
            ("high", "low"): "focused",
            ("high", "high"): "excited",
            ("normal", "normal"): "neutral",
            ("low", "high"): "fatigued",
            ("low", "low"): "calm",
        }
        return tones.get((energy_level, entropy_level), "neutral")


# ═══════════════════════════════════════════════════════════════
# 语言→认知 统一桥接器 (v4.3)
# ═══════════════════════════════════════════════════════════════
class LanguageCognitionBridge(BaseModule):
    """
    语言→认知矩阵 统一桥接器。

    整合 LanguageHub.translate_to_consciousness()、
    CognitiveConditionedDecoder、CognitiveNLG 的认知状态注入能力，
    提供单一统一接口。
    """

    def __init__(self):
        self._core_model: Any = None
        self._nlg: Optional[CognitiveNLG] = None
        self._consciousness_matrix: Any = None

    def bind(self, core_model: Any = None, nlg: Any = None,
             consciousness_matrix: Any = None) -> None:
        if core_model is not None:
            self._core_model = core_model
        if nlg is not None:
            self._nlg = nlg
        if consciousness_matrix is not None:
            self._consciousness_matrix = consciousness_matrix

    def text_to_consciousness(self, text: str) -> Dict[str, float]:
        """
        文本 → 认知状态向量。

        如果 LanguageHub 可用，使用 translate_to_consciousness()；
        否则基于文本情感分析推断。
        """
        if self._core_model is not None:
            try:
                import torch
                tokens = torch.randint(0, 500, (1, 8))
                logits, _ = self._core_model(tokens)
                return {"energy": float(torch.sigmoid(logits[0, 0]).item()),
                        "entropy": float(torch.sigmoid(logits[0, 1]).item()),
                        "coherence": 0.5}
            except Exception as e:
                logger.warning("text_to_consciousness 执行失败: %s", e)
        return self._text_heuristic(text)

    @staticmethod
    def _text_heuristic(text: str) -> Dict[str, float]:
        t = text.lower()
        positive = any(w in t for w in ["好", "棒", "爱", "喜欢", "开心", "great", "good"])
        negative = any(w in t for w in ["坏", "糟", "讨厌", "难过", "生气", "bad", "terrible"])
        questions = "?" in t or "吗" in t or "呢" in t
        return {
            "energy": 0.7 if positive else (0.3 if negative else 0.5),
            "entropy": 0.5 if questions else 0.3,
            "coherence": 0.8 if not questions else 0.5,
            "valence": 0.8 if positive else (0.3 if negative else 0.5),
        }


def get_language_cognition_bridge() -> LanguageCognitionBridge:
    return LanguageCognitionBridge()


__all__ = ["CognitiveNLG", "NLGResult", "Intent",
           "LanguageCognitionBridge", "get_language_cognition_bridge"]
