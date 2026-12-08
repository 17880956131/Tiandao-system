# -*- coding: utf-8 -*-
"""NL意图识别插件 — 模糊意图推理 + 自然语言指令端到端识别与执行

基于意图向量矩阵、四头Transformer和模糊推理引擎:
  混乱输入 → 文本归一化(纠错字/去噪音) → 四Pass级联消歧
          → 槽位填充 → 指令生成 → 认知矩阵更新 → 天工执行器调用

模糊推理架构 (处理普通用户的混乱语序/错别字/口语):
  Pass 0: 对话指代消解 ("那个" → 回查前文)
  Pass 1: 文本归一化 + 关键词匹配 (去填充词/纠错字后匹配)
  Pass 2: 语义原型向量余弦相似度 (核心——处理完全混乱的语序)
  Pass 3: 字符级n-gram模糊匹配 (极端情况兜底)
  Pass 4: 对话上下文推断 (跨轮意图延续)

与四头Transformer的I头联动:
  - 现有I头: 逐token计算意图倾向 → attention scores 中的 intent_scores
  - 本插件: 序列级意图分类 + 模糊消歧 → 全局意图类别 + 参数提取
  - 互补: I头提供细粒度调制, 本插件提供鲁棒语义理解和执行

认知矩阵联动:
  - energy → 调节分类温度 + 模糊消歧阈值
  - attention_vector → 影响意图分布
  - task_intent → 引导意图解析偏差
  - 失败反思 → 重新解析 + 置信度衰减

用法:
  from systems.tiandao.plugins.plugin_nl_intent import NLIntentRecognitionPlugin
  plugin = NLIntentRecognitionPlugin()
  plugin.initialize()
  result = plugin.execute({"text": "就那个...声音太响了你帮我弄小点吧"}, context)
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

# NLIntentRecognitionPlugin — NL意图识别插件
# 提升归位记录（2026-07-07，P2-2）：
#   原位置: common.L2_0_tools.plugins.plugin.nl.intent
#   新位置: common.L4_0_engines.plugins.nl.intent  (本文件)
#   原因:   AlgorithmPlugin 子类是行为类，应在 L4 引擎层而非 L2 工具层
#   原 L2 路径已替换为薄壳重导出，向后兼容旧 import。

import logging
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_0_engines.plugins.strip.rcnn.plugin import (
    AlgorithmPlugin, PluginContext)

# L4 模型组件依赖（可选 — 插件容错导入，缺失时降级）
# v2.0: 配置驱动工厂，消除硬编码变体接线
from common.L4_1_models.transformer import get_transformer_class
_logger = logging.getLogger(__name__)

try:
    IntentAwareWrapper = get_transformer_class("intent_aware_wrapper")
    IntentVectorMatrix = get_transformer_class("intent_vector_matrix")
    IntentClassificationHead = get_transformer_class("intent_classification_head")
except Exception as e:
    logger.warning("意图 Transformer 组件不可用: %s", e)
    IntentAwareWrapper = None  # type: ignore
    IntentVectorMatrix = None  # type: ignore
    IntentClassificationHead = None  # type: ignore

# IntentResult 与 DEFAULT_INTENT_CATEGORIES 非 Transformer 变体类，直接导入
try:
    from common.L1_0_definitions.types.modeling.transformer.intent_variant_types import IntentResult
except ImportError as e:
    _logger.debug("intent 执行失败: %s", e)
    IntentResult = None  # type: ignore
try:
    from common.L4_1_models.transformer.variants.intent import DEFAULT_INTENT_CATEGORIES
except ImportError as e:
    _logger.debug("intent 执行失败: %s", e)
    DEFAULT_INTENT_CATEGORIES = None  # type: ignore

try:
    from common.L4_1_models.cognitive.intent.parser import (
        IntentParser, SlotFiller, IntentInstructionBridge, ExecutableInstruction)
except ImportError as e:
    _logger.debug("intent 执行失败: %s", e)
    IntentParser = None  # type: ignore
    SlotFiller = None  # type: ignore
    IntentInstructionBridge = None  # type: ignore
    ExecutableInstruction = None  # type: ignore

try:
    from common.L3_0_base.models_cognitive.intent.fuzzy_parser import (
        FuzzyIntentEngine, FuzzyIntentResult, TextNormalizer,
        INTENT_PROTOTYPES, TYPO_MAP)
except ImportError as e:
    _logger.debug("intent 执行失败: %s", e)
    FuzzyIntentEngine = None  # type: ignore
    FuzzyIntentResult = None  # type: ignore
    TextNormalizer = None  # type: ignore
    INTENT_PROTOTYPES = None  # type: ignore
    TYPO_MAP = None  # type: ignore

try:
    from common.L4_1_models.cognitive.intent.trace import (
        IntentTraceTracker, IntentTraceSnapshot)
except ImportError as e:
    _logger.debug("intent 执行失败: %s", e)
    IntentTraceTracker = None  # type: ignore
    IntentTraceSnapshot = None  # type: ignore

try:
    from common.L4_1_models.reasoning.clarification_strategy import (
        ClarificationEngine, ClarificationQuestion, ClarificationType)
except ImportError as e:
    _logger.debug("intent 执行失败: %s", e)
    ClarificationEngine = None  # type: ignore
    ClarificationQuestion = None  # type: ignore
    ClarificationType = None  # type: ignore

try:
    from common.L4_1_models.cognitive.online.intent.learner import (
        OnlineIntentLearner, UserIntentProfile)
except ImportError as e:
    _logger.debug("intent 执行失败: %s", e)
    OnlineIntentLearner = None  # type: ignore
    UserIntentProfile = None  # type: ignore

logger = logging.getLogger("Plugin.NLIntent")

WEIGHT_FILE = path_canon.canonicalize("data/weights/plugins/nl_intent.npz")


class NLIntentRecognitionPlugin(AlgorithmPlugin):
    """自然语言意图识别插件 — 支持模糊推理

    端到端: 自然语言文本 → 多Pass意图消歧 → 参数提取 → 可执行指令

    在感知层(perceive)最先执行(priority=0)，确保后续插件
    能根据识别出的意图进行自适应路由。

    支持三种模式 (自动选择):
      - 嵌入模式: 使用IntentAwareWrapper的线性分类头 (有hidden_states时)
      - 模糊推理模式(新增): 四Pass级联消歧 (处理混乱输入)
      - 模式匹配降级: 正则槽位填充器兜底
    """

    plugin_id = "nl_intent.recognition"
    phase = "perceive"
    priority = 0
    max_memory_mb = 128
    standalone = False

    def __init__(self):
        super().__init__()
        self._wrapper: Optional[IntentAwareWrapper] = None
        self._parser: Optional[IntentParser] = None
        self._bridge: Optional[IntentInstructionBridge] = None
        self._fallback_slot_filler: Optional[SlotFiller] = None
        self._fallback_patterns: Dict[str, List[str]] = {}
        self._fuzzy_engine: Optional[FuzzyIntentEngine] = None
        self._normalizer: Optional[TextNormalizer] = None
        self._trace_tracker: Optional[IntentTraceTracker] = None
        self._clarification: Optional[ClarificationEngine] = None
        self._learner: Optional[OnlineIntentLearner] = None
        self._pending_qid: Optional[int] = None
        self._initialized = False
        self._total_steps = 0
        self._use_embedding = True
        self._use_fuzzy = True
        self._use_clarification = True
        self._hidden_dim = 512
        self._num_intents = 20
        self._text_entropy_history: List[float] = []

    def initialize(self, config: dict = None) -> bool:
        cfg = config or {}
        self._hidden_dim = cfg.get("hidden_dim", 512)
        self._num_intents = cfg.get("num_intents", 20)
        self._use_embedding = cfg.get("use_embedding", True)
        self._use_fuzzy = cfg.get("use_fuzzy", True)
        self._use_clarification = cfg.get("use_clarification", True)

        self._wrapper = IntentAwareWrapper(
            num_intents=self._num_intents,
            intent_dim=cfg.get("intent_dim", 128),
            hidden_dim=self._hidden_dim,
            categories=cfg.get("categories"),
            momentum=cfg.get("momentum", 0.9),
        )

        self._parser = IntentParser()
        self._bridge = IntentInstructionBridge(self._parser)
        self._fallback_slot_filler = SlotFiller()
        self._fallback_patterns = self._build_fallback_patterns()
        self._normalizer = TextNormalizer(cfg.get("typo_map"))

        categories = list(self._wrapper.intent_matrix.categories)
        intent_matrix = self._wrapper.intent_matrix.matrix.copy()
        prototypes = cfg.get("intent_prototypes", INTENT_PROTOTYPES)
        self._fuzzy_engine = FuzzyIntentEngine(
            intent_matrix=intent_matrix,
            categories=categories,
            intent_prototypes=prototypes,
            typo_map=cfg.get("typo_map"),
            pass1_threshold=cfg.get("fuzzy_pass1_threshold", 0.60),
            pass2_threshold=cfg.get("fuzzy_pass2_threshold", 0.40),
            pass3_threshold=cfg.get("fuzzy_pass3_threshold", 0.25),
        )

        self._trace_tracker = IntentTraceTracker(
            num_intents=self._num_intents,
            categories=categories,
            decay_rate=cfg.get("trace_decay_rate", 0.15),
            activation_threshold=cfg.get("trace_activation_threshold", 0.08),
        )

        self._clarification = ClarificationEngine(
            categories=categories,
        )

        self._learner = OnlineIntentLearner(
            wrapper=self._wrapper,
            trace_tracker=self._trace_tracker,
            clarification_engine=self._clarification,
            user_id=cfg.get("user_id", "default"),
            learning_rate=cfg.get("learning_rate", 0.03),
        )
        self._learner = OnlineIntentLearner.load(
            wrapper=self._wrapper,
            trace=self._trace_tracker,
            clarification=self._clarification,
            user_id=cfg.get("user_id", "default"),
        ) if os.path.exists(path_canon.canonicalize("data/weights/plugins/intent_profile.npz")) else self._learner

        if os.path.exists(WEIGHT_FILE):
            try:
                self._wrapper.load(WEIGHT_FILE, self._hidden_dim)
                logger.info("加载NL意图权重: %s", WEIGHT_FILE)
            except Exception as e:
                logger.warning("加载意图权重失败: %s", e)

        self._initialized = True
        logger.info("NL意图识别插件初始化完成: intents=%d hidden=%d embedding=%s fuzzy=%s",
                     self._num_intents, self._hidden_dim, self._use_embedding, self._use_fuzzy)
        return True

    def execute(self, input_data: dict, context: PluginContext) -> dict:
        """主执行: 文本 → 多Pass意图消歧 → 指令

        新增模糊推理管道:
          1. 计算文本熵 (判断模糊度)
          2. 嵌入模式 (有hidden_states, 低熵) → 精确分类
          3. 模糊模式 (高熵/无hidden_states) → 四Pass消歧
          4. 如果模糊结果也失败 → 需要澄清

        Args:
            input_data: {"text": "用户输入", "hidden_states": np.ndarray (可选)}
            context: PluginContext (energy, attention, extras)

        Returns:
            {"intent": ..., "instruction": ..., "fuzzy_info": ..., "needs_clarification": ...}
        """
        if not self._initialized:
            self.initialize()

        self._total_steps += 1
        text = self._extract_text(input_data, context)
        if not text:
            return {"status": "no_input", "intent": None, "instruction": None}

        energy = float(getattr(context, "energy", 0.5))
        hidden_states = input_data.get("hidden_states")
        extras = getattr(context, "extras", {}) or {}
        text_entropy = self._compute_text_entropy(text)

        needs_fuzzy = self._should_use_fuzzy(text_entropy, hidden_states is None)
        fuzzy_info = {}
        intent_result = None

        if not needs_fuzzy and self._use_embedding and hidden_states is not None:
            intent_result = self._classify_intent(hidden_states, energy, extras)
            mode = "embedding"
        elif self._use_fuzzy:
            fuzzy_result = self._fuzzy_engine.resolve(text)
            intent_result = self._fuzzy_to_intent_result(fuzzy_result)
            fuzzy_info = {
                "pass_level": fuzzy_result.pass_level,
                "normalized": fuzzy_result.normalized_text,
                "context_used": fuzzy_result.context_used,
                "text_entropy": round(text_entropy, 3),
            }
            mode = "fuzzy"
        else:
            intent_result = self._fallback_classify(text, extras)
            mode = "fallback"

        instruction = self._bridge.process(
            text, intent_result.intent_name, intent_result.confidence)

        self._trace_tracker.commit(
            intent_result.distribution,
            energy=energy,
            entities=instruction.params if instruction else None,
        )
        self._trace_tracker.capture_snapshot(energy=energy)

        self._learner.record_confidence(intent_result.confidence)

        clarification = None
        if self._use_clarification:
            should_clarify, reason = self._trace_tracker.should_trigger_clarification(
                energy)
            if should_clarify or (intent_result.confidence < self._learner.get_adapted_threshold()
                                   and intent_result.intent_name != "unknown"):
                clarification = self._clarification.generate_clarification(
                    intent_name=intent_result.intent_name,
                    confidence=intent_result.confidence,
                    distribution=intent_result.distribution,
                    missing_slots=instruction.params.get(
                        "_missing_slots", []) if instruction else [],
                    known_params=instruction.params if instruction else {},
                    trace_tracker=self._trace_tracker,
                    energy=energy,
                )
                if clarification:
                    self._pending_qid = self._clarification.register_pending(
                        clarification)

        self._fuzzy_engine.commit_turn(
            text, intent_result.intent_name,
            intent_result.confidence,
            instruction.to_dict(),
            instruction.params,
        )

        needs_clarification = (
            intent_result.confidence < 0.20 and
            intent_result.intent_name == "unknown"
        )

        if extras is not None:
            extras["_nl_intent"] = intent_result
            extras["_nl_instruction"] = instruction.to_dict()
            extras["_nl_fuzzy_info"] = fuzzy_info
            extras["_nl_needs_clarification"] = needs_clarification

        intent_categories = list(self._wrapper.intent_matrix.categories)
        trace_active = self._trace_tracker.get_active_intents()[:5]
        result = {
            "status": "needs_clarification" if needs_clarification else "ok",
            "text": text,
            "text_entropy": round(text_entropy, 3),
            "intent": {
                "name": intent_result.intent_name,
                "id": intent_result.intent_id,
                "confidence": round(intent_result.confidence, 4),
                "top_k": intent_result.top_k[:5],
                "distribution": intent_result.distribution.tolist(),
                "categories": intent_categories,
            },
            "instruction": instruction.to_dict(),
            "system_call": instruction.to_system_call(),
            "requires_confirm": instruction.requires_confirm,
            "needs_clarification": needs_clarification or clarification is not None,
            "mode": mode,
            "fuzzy_info": fuzzy_info,
            "clarification": clarification.to_dict() if clarification else None,
            "trace_active": [(n, round(v, 3)) for n, v in trace_active],
            "user_adapted_threshold": round(
                self._learner.get_adapted_threshold(), 3),
        }
        return result

    def _compute_text_entropy(self, text: str) -> float:
        """计算文本混乱度 (熵) — 判断是否需要模糊推理

        高熵 → 混乱输入 (口语化/错字多/语序乱) → 启用模糊引擎
        低熵 → 规范输入 → 直接精确分类

        熵计算: 字符分布熵 + 词长方差 + 填充词密度 + 标点混乱度
        """
        if len(text) < 3:
            return 0.0

        chars = list(text)
        char_counter = Counter(chars)
        total = len(chars)
        char_entropy = 0.0
        for count in char_counter.values():
            p = count / total
            char_entropy -= p * (p and math.log(p) or 0)

        words = [w for w in re.findall(r'[\u4e00-\u9fff]+|[a-z]+', text.lower())
                 if len(w) >= 2]
        if len(words) >= 2:
            word_lens = [len(w) for w in words]
            word_len_var = float(np.var(word_lens)) / max(np.mean(word_lens), 1)
        else:
            word_len_var = 0.0

        filler_count = sum(1 for f in ["那个", "这个", "就是", "嗯", "啊",
                                        "然后", "就是说", "觉得", "知道"])
        filler_density = filler_count / max(len(words), 1)

        punct_chars = sum(1 for c in text if c in "…~～.．,，。、！!？?")
        punct_chaos = punct_chars / max(total, 1)

        entropy = (char_entropy * 0.3 + word_len_var * 0.2 +
                    filler_density * 0.35 + punct_chaos * 0.15)
        entropy = min(entropy, 1.0)

        self._text_entropy_history.append(entropy)
        if len(self._text_entropy_history) > 100:
            self._text_entropy_history.pop(0)

        return round(entropy, 4)

    def _should_use_fuzzy(self, text_entropy: float,
                           no_hidden_states: bool) -> bool:
        """判断是否应启用模糊推理"""
        if not self._use_fuzzy:
            return False
        if no_hidden_states:
            return True
        if text_entropy > 0.55:
            return True
        if self._text_entropy_history:
            avg = float(np.mean(self._text_entropy_history[-10:]))
            if avg > 0.45:
                return True
        return False

    def _fuzzy_to_intent_result(self,
                                  fuzzy_result: FuzzyIntentResult) -> IntentResult:
        return IntentResult(
            intent_id=self._wrapper.intent_matrix.categories.index(
                fuzzy_result.intent_name)
            if fuzzy_result.intent_name in self._wrapper.intent_matrix.categories
            else 0,
            intent_name=fuzzy_result.intent_name,
            confidence=fuzzy_result.confidence,
            distribution=fuzzy_result.distribution.copy(),
            embedding=self._wrapper.intent_matrix.compose_context(
                fuzzy_result.distribution),
            top_k=fuzzy_result.alternatives[:5],
        )

    def _classify_intent(self, hidden_states: np.ndarray, energy: float,
                          extras: Dict[str, Any]) -> IntentResult:
        reflection_bias = extras.get("reflection_bias")
        return self._wrapper.process(
            hidden_states, energy=energy,
            reflection_bias=reflection_bias,
        )

    def _fallback_classify(self, text: str,
                            extras: Dict[str, Any]) -> IntentResult:
        text_lower = text.lower()
        scores = np.zeros(self._num_intents, dtype=np.float32)
        categories = list(self._wrapper.intent_matrix.categories)

        for intent_name, patterns in self._fallback_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    idx = categories.index(intent_name) if intent_name in categories else 0
                    scores[idx] += 1.0

        total = scores.sum()
        if total > 0:
            scores = scores / total
        else:
            unknown_idx = categories.index("unknown") if "unknown" in categories else 0
            scores[unknown_idx] = 1.0

        intent_id = int(np.argmax(scores))
        confidence = float(np.max(scores))
        top_indices = np.argsort(-scores)[:5]
        top_k = [(categories[int(i)], float(scores[int(i)])) for i in top_indices]

        I_ctx = self._wrapper.intent_matrix.compose_context(scores)

        return IntentResult(
            intent_id=intent_id,
            intent_name=categories[intent_id],
            confidence=confidence,
            distribution=scores,
            embedding=I_ctx.copy(),
            top_k=top_k,
        )

    def _build_fallback_patterns(self) -> Dict[str, List[str]]:
        return {
            "query_weather": [r'天气', r'下雨', r'气温', r'rain', r'weather'],
            "query_time": [r'几[点时]', r'时间', r'现在几点', r'calendar', r'clock'],
            "query_fact": [r'什么是', r'是谁', r'为什么', r'what is', r'who is'],
            "device_control": [r'音量|声音|亮度|温度|开关', r'打开|关闭',
                                r'调[高低大小]', r'volume|brightness'],
            "set_alarm": [r'闹钟', r'提醒我', r'定[个时]', r'alarm', r'remind'],
            "play_media": [r'播放|暂停|停止|下一首|上一首', r'放[首个]',
                            r'play|pause|stop|music|song'],
            "send_message": [r'发[条个]', r'发短信|发消息|发微信', r'send|message'],
            "make_call": [r'打电话', r'拨打', r'call|phone|dial'],
            "navigate": [r'导航|去[哪到]|怎么走|路线', r'navigate|direction|route'],
            "calculate": [r'计算|等于|算术|[+×÷]', r'calc|compute'],
            "translate": [r'翻译|译成|translate'],
            "summarize": [r'总结|概述|摘要|summarize|summary'],
            "search_info": [r'搜索|查[询找]|search|find|look up'],
            "greeting": [r'你好|早上好|晚上好|hello|hi|hey'],
            "confirmation": [r'[对好是]的*[！!。.]', r'yes|ok|sure|confirm'],
            "negation": [r'不[要是用行]|不要|取消', r'no|cancel|stop'],
            "request_info": [r'能[帮不]|可以|帮我', r'can you|could you|please'],
        }

    def _extract_text(self, input_data: dict, context: PluginContext) -> str:
        if isinstance(input_data, dict):
            text = input_data.get("text", "") or input_data.get("query", "")
            if text:
                return text
        query = getattr(context, "query", "")
        if query:
            return query
        extras = getattr(context, "extras", {}) or {}
        return extras.get("user_text", "") or extras.get("_raw_text", "")

    def on_learn(self, input_data: dict, context: PluginContext):
        """学习阶段: 根据执行结果微调意图 + 在线学习"""
        extras = getattr(context, "extras", {}) or {}
        intent = extras.get("_nl_intent")
        instruction = extras.get("_nl_instruction", {})
        success = extras.get("execution_success", True)
        user_feedback = extras.get("user_feedback", "")
        clarification_response = extras.get("clarification_response", "")

        if intent:
            if success:
                inst_params = instruction.get("params") if instruction else None
                self._learner.learn_with_reward(
                    intent.intent_name, reward=0.8,
                    params=inst_params)
            elif user_feedback:
                if clarification_response and self._pending_qid is not None:
                    resolved, is_confirmed = self._clarification.handle_response(
                        self._pending_qid, clarification_response)
                    if resolved and is_confirmed:
                        self._learner.learn_from_confirmation(
                            resolved, confidence=0.9)
                        self._pending_qid = None
                    elif not is_confirmed:
                        self._learner.learn_from_negation(intent.intent_name)
                        if self._pending_qid is not None:
                            self._clarification.handle_timeout(
                                self._pending_qid)
                        self._pending_qid = None
                else:
                    self._learner.learn_with_reward(
                        intent.intent_name, reward=-0.2)

            if not success and self._use_embedding:
                wrong_idx = intent.intent_id
                instruction_obj = ExecutableInstruction(
                    **instruction) if instruction else None
                if instruction_obj:
                    self._parser.refine_on_failure(instruction_obj,
                                                    user_feedback)
                if "no" in user_feedback.lower():
                    delta = -intent.distribution * 0.05
                    delta[wrong_idx] = 0
                    self._wrapper.intent_matrix.update_vector(
                        wrong_idx, delta, lr=0.02)

    def on_post_action(self, input_data: dict, context: PluginContext):
        """后处理: 定期持久化权重"""
        if self._total_steps % 500 == 0 and self._use_embedding:
            self.save_weights()

    def health_check(self) -> bool:
        return self._initialized and self._wrapper is not None

    def get_intent_embedding(self) -> np.ndarray:
        if self._wrapper:
            return self._wrapper.intent_matrix.matrix.copy()
        return np.zeros((0, 0), dtype=np.float32)

    def get_I_ctx(self, hidden_states: np.ndarray,
                   energy: float = 0.5) -> np.ndarray:
        result = self._wrapper.process(hidden_states, energy)
        return result.embedding

    def get_intent_bias(self, hidden_states: np.ndarray,
                         energy: float = 0.5,
                         seq_len: int = 10) -> np.ndarray:
        I_ctx = self.get_I_ctx(hidden_states, energy)
        return self._wrapper.compute_intent_bias(I_ctx, seq_len)

    def parse_text(self, text: str) -> ExecutableInstruction:
        if self._use_fuzzy and self._fuzzy_engine:
            fuzzy_result = self._fuzzy_engine.resolve(text)
            intent_name = fuzzy_result.intent_name
            confidence = fuzzy_result.confidence
        else:
            intent_result = self._fallback_classify(text, {})
            intent_name = intent_result.intent_name
            confidence = intent_result.confidence
        return self._bridge.process(text, intent_name, confidence)

    def get_conversation_state(self) -> Optional[Dict[str, Any]]:
        if self._fuzzy_engine:
            return self._fuzzy_engine.get_stats()
        return None

    def handle_clarification_response(self, user_response: str
                                       ) -> Optional[Dict[str, Any]]:
        """处理用户对澄清问句的回应

        Returns:
            {"resolved": True, "intent": "device_control"} 或 None (未解决)
        """
        if self._pending_qid is None or not self._clarification:
            return None
        resolved, is_confirmed = self._clarification.handle_response(
            self._pending_qid, user_response)
        if resolved and is_confirmed:
            self._learner.learn_from_confirmation(resolved, confidence=0.9)
            self._pending_qid = None
            return {"resolved": True, "intent": resolved, "confirmed": True}
        if not is_confirmed:
            self._learner.learn_from_negation(
                self._trace_tracker.get_dominant_intent()[0])
            self._pending_qid = None
            return {"resolved": False, "confirmed": False}
        return None

    def get_pending_clarification(self) -> Optional[Dict[str, Any]]:
        if self._pending_qid and self._clarification:
            q = self._clarification.get_pending_question(self._pending_qid)
            return q.to_dict() if q else None
        return None

    def get_user_profile(self) -> Optional[Dict[str, Any]]:
        if self._learner:
            return self._learner.get_user_profile().to_dict()
        return None

    def get_trace_stats(self) -> Optional[Dict[str, Any]]:
        if self._trace_tracker:
            return self._trace_tracker.get_stats()
        return None

    def save_all_weights(self):
        if self._wrapper:
            self._wrapper.save(WEIGHT_FILE)
        if self._learner:
            self._learner.save()
        logger.info("全部意图权重已保存")

    def reset(self):
        self._total_steps = 0
        self._text_entropy_history.clear()
        self._pending_qid = None
        if self._fuzzy_engine:
            self._fuzzy_engine.reset()
        if self._trace_tracker:
            self._trace_tracker.reset()
        if self._clarification:
            self._clarification.reset()
        if self._learner:
            self._learner.reset()
        if self._bridge:
            self._bridge._pending.clear()
            self._bridge._confirmed.clear()
            if hasattr(self._parser, '_history'):
                self._parser._history.clear()

    def get_pending_instructions(self) -> List[ExecutableInstruction]:
        return self._bridge.get_pending() if self._bridge else []

    def confirm_instruction(self, index: int = -1
                             ) -> Optional[ExecutableInstruction]:
        return self._bridge.confirm_pending(index) if self._bridge else None

    def save_weights(self, path: str = None):
        self.save_all_weights()

    def load_weights(self, path: str = None):
        if self._wrapper:
            target = path or WEIGHT_FILE
            if os.path.exists(target):
                self._wrapper.load(target, self._hidden_dim)

__all__ = ["NLIntentRecognitionPlugin"]

