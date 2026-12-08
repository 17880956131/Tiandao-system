"""
概念标签桥接 — 中文语义→认知状态 映射模块

核心理念: 概念与语言标签解耦。
  认知矩阵存储通用内部表征 (频率波动/能量/熵)
  自然语言只是这些内部表征的外部标签
  学会概念后, 中文/英文/任意语言只需学习标签映射

三组件:
  1. ConceptLabelRegistry   — 多语种标签注册表 (概念↔标签双向映射)
  2. ChineseLabelLearner     — 少样本交互学习 (用户说中文→系统关联概念)
  3. ChineseConceptBridge    — 顶层桥接 (中文描述解析→概念分解+状态调整)
"""
from __future__ import annotations
from common.L3_0_base import BaseModule
import logging
import re
import time
import warnings
warnings.warn(
    "This module is deprecated. Use common.L3_0_base.OmniCrossModalFusion instead.\n"
    "See foundation/omni_cross_modal.py for the unified cross-modal fusion API.",
    DeprecationWarning, stacklevel=2
)
# [架构修复 2026-08-30] ConceptLabels 已下沉到 L1，从 L1 导入，消除 L1→L4 反向依赖
from common.L1_0_definitions.types.concept.concept_labels import ConceptLabels

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init

# [dynamic] from .cognitive_wave_monitor import CognitiveWaveState
inject_locals(globals(), "core.wave_monitor", "CognitiveWaveState")
# [dynamic] from .prototype_convergence import PrototypeConvergenceTracker
inject_locals(globals(), "core.prototype_convergence", "PrototypeConvergenceTracker")

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════
# 1. 多语种标签注册表
# ══════════════════════════════════════════════════════════════════

class ConceptLabelRegistry(BaseModule):
    """
    多语种概念标签注册表 — 概念与语言标签之间的双向映射。

    核心: concept_id 是唯一标识, 多个语言标签指向同一个概念。
      概念"苹果"的结构:
        concept_id: "apple"
        chinese_labels: ["苹果"]
        english_labels: ["apple"]
        concept 的内部表征 (波值原型) 由 PrototypeConvergenceTracker 管理

    用法:
      registry = ConceptLabelRegistry()
      concept = registry.lookup("苹果", lang="zh")        # → "apple"
      concept = registry.lookup("apple", lang="en")       # → "apple" (same)
      labels  = registry.get_labels("apple", lang="zh")   # → ["苹果", "红苹果"]
      registry.register("apple", "苹果", lang="zh")       # 注册新标签
      registry.register("apple", "apple", lang="en")      # 同一概念, 不同语言
    """

    def __init__(self):
        self._concepts: Dict[str, ConceptLabels] = {}
        self._label_to_concept: Dict[str, str] = {}
        self._lang_label_to_concept: Dict[str, Dict[str, str]] = {}

    def register(self, concept_id: str, label: str,
                 lang: str = "zh", is_alias: bool = False,
                 category: str = "object",
                 confidence: float = 1.0,
                 attributes: Optional[Dict[str, Any]] = None) -> ConceptLabels:
        """
        注册一个语言标签到概念。

        Args:
            concept_id: 概念唯一ID (如 "apple", "dog", "red")
            label: 语言标签 (如 "苹果", "apple")
            lang: 语言代码 ("zh", "en", "ja", ...)
            is_alias: 是否为别名 (而非主要标签)
            category: 概念类别
            confidence: 映射置信度
            attributes: 概念属性 (颜色/形状等)
        """
        if concept_id not in self._concepts:
            self._concepts[concept_id] = ConceptLabels(
                concept_id=concept_id, category=category, confidence=confidence)
            self._concepts[concept_id].attributes = attributes or {}

        concept = self._concepts[concept_id]

        if lang == "zh":
            if is_alias:
                if label not in concept.chinese_aliases:
                    concept.chinese_aliases.append(label)
            else:
                if label not in concept.chinese_labels:
                    concept.chinese_labels.append(label)
        elif lang == "en":
            if is_alias:
                if label not in concept.english_aliases:
                    concept.english_aliases.append(label)
            else:
                if label not in concept.english_labels:
                    concept.english_labels.append(label)
        else:
            if lang not in concept.other_labels:
                concept.other_labels[lang] = []
            if label not in concept.other_labels[lang]:
                concept.other_labels[lang].append(label)

        self._label_to_concept[label.lower()] = concept_id
        if lang not in self._lang_label_to_concept:
            self._lang_label_to_concept[lang] = {}
        self._lang_label_to_concept[lang][label.lower()] = concept_id

        if confidence > 0:
            concept.confidence = confidence
        if attributes:
            concept.attributes.update(attributes)

        return concept

    def lookup(self, label: str, lang: Optional[str] = None) -> Optional[str]:
        """
        查找标签对应的概念ID。

        Args:
            label: 语言标签
            lang: 指定语言 (可选, 不指定则全文搜索)

        Returns:
            concept_id 或 None
        """
        label_lower = label.lower()

        if lang and lang in self._lang_label_to_concept:
            cid = self._lang_label_to_concept[lang].get(label_lower)
            if cid:
                return cid

        cid = self._label_to_concept.get(label_lower)
        if cid:
            return cid

        return None

    def get_concept(self, concept_id: str) -> Optional[ConceptLabels]:
        return self._concepts.get(concept_id)

    def get_labels(self, concept_id: str, lang: Optional[str] = None) -> List[str]:
        """获取概念在指定语言中的所有标签"""
        concept = self._concepts.get(concept_id)
        if concept is None:
            return []
        if lang == "zh":
            return list(concept.chinese_labels) + list(concept.chinese_aliases)
        elif lang == "en":
            return list(concept.english_labels) + list(concept.english_aliases)
        elif lang and lang in concept.other_labels:
            return list(concept.other_labels[lang])
        return concept.all_labels()

    def get_primary_label(self, concept_id: str, lang: str = "zh") -> str:
        concept = self._concepts.get(concept_id)
        if concept is None:
            return concept_id
        if lang == "zh":
            return concept.primary_chinese()
        elif lang == "en":
            return concept.primary_english()
        return concept.concept_id

    def has_language_support(self, concept_id: str, lang: str = "zh") -> bool:
        concept = self._concepts.get(concept_id)
        if concept is None:
            return False
        if lang == "zh":
            return len(concept.chinese_labels) > 0
        elif lang == "en":
            return len(concept.english_labels) > 0
        elif lang in concept.other_labels:
            return len(concept.other_labels[lang]) > 0
        return False

    def fuzzy_lookup(self, text: str, lang: str = "zh") -> List[Tuple[str, float]]:
        """
        模糊查找 — 在标签中查找包含关键词的概念。

        用于处理中文描述中的部分匹配, 如 "红苹果" → 找到 "苹果"。

        Returns:
            [(concept_id, match_score), ...] 按匹配分降序
        """
        text_lower = text.lower()
        results: List[Tuple[str, float]] = []

        for concept_id, concept in self._concepts.items():
            if lang == "zh":
                candidates = concept.chinese_labels + concept.chinese_aliases
            elif lang == "en":
                candidates = concept.english_labels + concept.english_aliases
            else:
                candidates = concept.all_labels()

            for candidate in candidates:
                cand_lower = candidate.lower()
                if cand_lower in text_lower:
                    score = len(cand_lower) / max(len(text_lower), 1)
                    results.append((concept_id, score))
                    break
                elif text_lower in cand_lower:
                    score = 0.5
                    results.append((concept_id, score))
                    break

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def list_concepts(self, lang: Optional[str] = "zh") -> List[Dict[str, Any]]:
        result = []
        for concept_id, concept in self._concepts.items():
            label = self.get_primary_label(concept_id, lang or "zh")
            result.append({
                "concept_id": concept_id,
                "primary_label": label,
                "category": concept.category,
                "has_zh": self.has_language_support(concept_id, "zh"),
                "has_en": self.has_language_support(concept_id, "en"),
                "confidence": concept.confidence,
                "learned_via_interaction": concept.learned_via_interaction,
            })
        return result

    def concept_count(self) -> int:
        return len(self._concepts)

    def labels_count(self, lang: Optional[str] = None) -> int:
        if lang and lang in self._lang_label_to_concept:
            return len(self._lang_label_to_concept[lang])
        return len(self._label_to_concept)

    def summary(self) -> Dict[str, Any]:
        zh_count = sum(1 for c in self._concepts.values() if c.chinese_labels)
        en_count = sum(1 for c in self._concepts.values() if c.english_labels)
        learned = sum(1 for c in self._concepts.values() if c.learned_via_interaction)
        return {
            "total_concepts": self.concept_count(),
            "total_labels": self.labels_count(),
            "zh_concepts": zh_count,
            "en_concepts": en_count,
            "interactively_learned": learned,
        }


# ══════════════════════════════════════════════════════════════════
# 2. 中文标签交互学习器
# ══════════════════════════════════════════════════════════════════

from common.L1_0_definitions.types.programming_types import LearningEpisode


class ChineseLabelLearner(BaseModule):
    """
    中文标签交互学习器 — 通过少样本交互建立中文标签→概念映射。

    三种学习模式:
      1. 直接教学: registry.register("apple", "苹果", lang="zh")
      2. 交互确认: 系统猜测概念, 用户确认/纠正
      3. 批量预载: 一次性导入基础词表

    用法:
      learner = ChineseLabelLearner(registry)
      learner.teach("apple", "苹果")                     # 模式1: 直接教学
      result = learner.guess_and_confirm("又大又红的苹果") # 模式2: 交互确认
      learner.preload_basic_vocabulary()                  # 模式3: 批量预载
    """

    MIN_CONFIDENCE_FOR_AUTO_ACCEPT = 0.8

    def __init__(self, registry: ConceptLabelRegistry):
        self._registry = registry
        self._episodes: List[LearningEpisode] = []
        self._pending_confirmations: Dict[str, List[Tuple[str, str, float]]] = {}

    def teach(self, concept_id: str, label: str,
              lang: str = "zh", source: str = "direct_teach") -> LearningEpisode:
        """
        直接教学 — 明确告知系统: 这个标签对应那个概念。

        Args:
            concept_id: 概念ID
            label: 语言标签
            lang: 语言
            source: 来源标记

        Returns:
            LearningEpisode 记录
        """
        existing = self._registry.lookup(label, lang=lang)
        if existing and existing != concept_id:
            logger.warning(f"标签 '{label}' 已映射到 '{existing}', "
                           f"现在重新映射到 '{concept_id}'")

        concept = self._registry.register(
            concept_id, label, lang=lang, confidence=1.0)
        concept.times_used += 1

        if source != "batch_preload":
            concept.learned_via_interaction = True

        episode = LearningEpisode(
            concept_id=concept_id, label=label, lang=lang, source=source)
        self._episodes.append(episode)
        return episode

    def teach_with_attributes(self, concept_id: str, label: str,
                              attributes: Dict[str, Any],
                              lang: str = "zh") -> LearningEpisode:
        """教学的同时注入概念属性 (如颜色/形状)"""
        concept = self._registry.register(
            concept_id, label, lang=lang,
            attributes=attributes, confidence=1.0)
        concept.learned_via_interaction = True
        episode = LearningEpisode(
            concept_id=concept_id, label=label, lang=lang,
            source="direct_teach_attributes")
        self._episodes.append(episode)
        return episode

    def teach_aliases(self, concept_id: str, aliases: List[str],
                      lang: str = "zh") -> List[LearningEpisode]:
        """教学同义词/别名"""
        episodes = []
        for alias in aliases:
            self._registry.register(concept_id, alias, lang=lang, is_alias=True)
            episode = LearningEpisode(
                concept_id=concept_id, label=alias, lang=lang,
                source="alias_teach")
            self._episodes.append(episode)
            episodes.append(episode)
        return episodes

    def guess_and_confirm(self, text: str, lang: str = "zh"
                          ) -> Dict[str, Any]:
        """
        交互确认模式 — 系统猜测文本中的概念, 返回结果供用户确认。

        流程:
          1. 解析中文文本
          2. 在注册表中模糊查找
          3. 找到 → 返回确认
          4. 找不到 → 返回提示教系统

        Returns:
            {"found": bool, "concept_id": str, "label": str,
             "confidence": float, "needs_teaching": bool}
        """
        text_stripped = text.strip()

        result = self._registry.lookup(text_stripped, lang=lang)
        if result:
            return {
                "found": True, "concept_id": result, "label": text_stripped,
                "confidence": 1.0, "needs_teaching": False,
            }

        fuzzy = self._registry.fuzzy_lookup(text_stripped, lang=lang)
        if fuzzy and fuzzy[0][1] > 0.6:
            best = fuzzy[0]
            return {
                "found": True, "concept_id": best[0], "label": text_stripped,
                "confidence": best[1], "needs_teaching": False,
                "fuzzy_match": True,
            }

        return {
            "found": False, "concept_id": "", "label": text_stripped,
            "confidence": 0.0, "needs_teaching": True,
        }

    def confirm(self, concept_id: str, label: str,
                accept: bool = True, lang: str = "zh") -> None:
        """用户确认/拒绝系统的猜测"""
        if accept:
            self.teach(concept_id, label, lang=lang, source="user_confirm")

    def preload_basic_vocabulary(self) -> int:
        """
        批量预载基础中文词表 — 快速启动中文支持。

        覆盖5大类: 物体/动物/颜色/形状/动作
        """
        vocab = {
            "apple":        ("苹果", "object",    {"可食": True, "颜色": ["红","绿","黄"]}),
            "banana":       ("香蕉", "object",    {"可食": True, "颜色": ["黄"]}),
            "orange":       ("橙子", "object",    {"可食": True, "颜色": ["橙"]}),
            "grape":        ("葡萄", "object",    {"可食": True, "颜色": ["紫","绿"]}),
            "watermelon":   ("西瓜", "object",    {"可食": True, "颜色": ["绿"]}),
            "pear":         ("梨",   "object",    {"可食": True, "颜色": ["黄","绿"]}),
            "dog":          ("狗",   "animal",    {"会叫": True, "四条腿": True}),
            "cat":          ("猫",   "animal",    {"会抓老鼠": True, "四条腿": True}),
            "bird":         ("鸟",   "animal",    {"会飞": True, "有翅膀": True}),
            "fish":         ("鱼",   "animal",    {"生活在水里": True}),
            "horse":        ("马",   "animal",    {"四条腿": True, "可骑": True}),
            "table":        ("桌子", "furniture", {"四条腿": True, "室内": True}),
            "chair":        ("椅子", "furniture", {"四条腿": True, "可坐": True}),
            "bed":          ("床",   "furniture", {"可躺": True, "室内": True}),
            "door":         ("门",   "furniture", {"可开": True}),
            "window":       ("窗户", "furniture", {"透明": True}),
            "car":          ("汽车", "vehicle",   {"有轮子": True, "可驾驶": True}),
            "bicycle":      ("自行车","vehicle",  {"有轮子": True, "人力": True}),
            "ball":         ("球",   "object",    {"圆的": True, "会滚": True}),
            "book":         ("书",   "object",    {"可读": True}),
            "cup":          ("杯子", "object",    {"可装水": True}),
            "red":          ("红色", "color",     {}),
            "blue":         ("蓝色", "color",     {}),
            "green":        ("绿色", "color",     {}),
            "yellow":       ("黄色", "color",     {}),
            "black":        ("黑色", "color",     {}),
            "white":        ("白色", "color",     {}),
            "round":        ("圆形", "shape",     {}),
            "square":       ("方形", "shape",     {}),
            "triangle":     ("三角形","shape",    {}),
            "oval":         ("椭圆形","shape",    {}),
            "fall":         ("掉落", "action",    {}),
            "roll":         ("滚动", "action",    {}),
            "open":         ("打开", "action",    {}),
            "close":        ("关闭", "action",    {}),
            "fly":          ("飞",   "action",    {}),
            "run":          ("跑",   "action",    {}),
            "energetic":    ("精力充沛","state",  {}),
            "tired":        ("疲惫", "state",     {}),
            "focused":      ("专注", "state",     {}),
            "curious":      ("好奇", "state",     {}),
            "excited":      ("兴奋", "state",     {}),
            "calm":         ("平静", "state",     {}),
        }

        count = 0
        for concept_id, (label, category, attrs) in vocab.items():
            self._registry.register(
                concept_id, label, lang="zh",
                category=category, attributes=attrs, confidence=1.0)
            self._registry.register(
                concept_id, concept_id, lang="en",
                category=category, confidence=1.0)
            count += 1

        return count

    def learning_progress(self) -> Dict[str, Any]:
        """报告学习进度"""
        return {
            "total_episodes": len(self._episodes),
            "total_concepts_learned": sum(
                1 for c in self._registry._concepts.values()
                if c.learned_via_interaction),
            "zh_vocabulary_size": self._registry.labels_count("zh"),
            "en_vocabulary_size": self._registry.labels_count("en"),
            "episodes": [e.to_dict() for e in self._episodes[-10:]],
        }

    def get_stats(self) -> Dict[str, Any]:
        return self.learning_progress()


# ══════════════════════════════════════════════════════════════════
# 3. 中文概念桥接
# ══════════════════════════════════════════════════════════════════

@dataclass
class ParsedDescription:
    """中文描述解析结果"""

    raw_text: str
    core_concept: str
    modifiers: List[str]
    concept_id: Optional[str]
    confidence: float
    cognitive_adjustment: Dict[str, float]
    parse_method: str
    needs_teaching: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw": self.raw_text,
            "core_concept": self.core_concept,
            "modifiers": self.modifiers,
            "concept_id": self.concept_id,
            "confidence": self.confidence,
            "cognitive_adjustment": self.cognitive_adjustment,
            "parse_method": self.parse_method,
            "needs_teaching": self.needs_teaching,
        }


class ChineseConceptBridge(BaseModule):
    """
    中文概念桥接 — 顶层: 中文描述 → 概念分解 → 认知状态调整。

    对接收到的中文进行语义解析, 将"又大又红的苹果"拆分为:
      - core_concept: "苹果" → concept_id: "apple"
      - modifiers: ["大", "红"]
      - 认知调整: 在原型波值基础上叠加修饰语的认知影响

    用法:
      bridge = ChineseConceptBridge(registry, tracker)
      parsed = bridge.parse("又大又红的苹果")
      wave = bridge.sense_from_text("又大又红的苹果")
    """

    MODIFIER_IMPLICATIONS = {
        "大":    {"energy": +0.10, "attention": +0.05},
        "巨大":  {"energy": +0.15, "attention": +0.10},
        "小":    {"energy": -0.05, "attention": +0.05},
        "微小":  {"energy": -0.10, "attention": +0.10},
        "红":    {"energy": +0.05},
        "鲜红":  {"energy": +0.10},
        "暗红":  {"energy": -0.05},
        "绿":    {"energy": +0.02},
        "蓝":    {"entropy":  -0.05},
        "黄":    {"energy": +0.05},
        "亮":    {"energy": +0.08, "attention": +0.05},
        "暗":    {"energy": -0.08},
        "新":    {"energy": +0.05, "entropy": -0.02},
        "旧":    {"energy": -0.05},
        "快":    {"energy": +0.10, "entropy": +0.05},
        "慢":    {"energy": -0.10, "entropy": -0.05},
        "热":    {"energy": +0.08},
        "冷":    {"energy": -0.08},
        "美":    {"energy": +0.10},
        "丑":    {"energy": -0.05},
        "好":    {"energy": +0.08},
        "坏":    {"energy": -0.08, "entropy": +0.05},
        "圆":    {"entropy":  -0.05},
        "方":    {"entropy":  -0.02},
        "软":    {"entropy":  -0.03},
        "硬":    {"attention": +0.05},
        "重":    {"energy":  -0.05},
        "轻":    {"energy":  +0.02},
    }

    COMMON_MODIFIER_PATTERNS = [
        "很大", "非常", "特别", "十分", "极其", "超级",
        "有点", "稍微", "比较", "相当",
        "鲜红", "暗红", "深红", "浅红",
        "深绿", "浅绿", "暗绿",
        "深蓝", "浅蓝", "天蓝",
        "金黄", "淡黄",
    ]

    def __init__(self, registry: ConceptLabelRegistry,
                 tracker: Optional[PrototypeConvergenceTracker] = None):
        self._registry = registry
        self._tracker = tracker

    def bind_tracker(self, tracker: PrototypeConvergenceTracker) -> None:
        self._tracker = tracker

    def parse(self, text: str) -> ParsedDescription:
        """
        解析中文描述为结构化成分。

        策略:
          1. 精确匹配 — 全文在注册表中
          2. 模式分解 — 修饰语+核心概念
          3. 字面模糊 — 逐字缩减查找
        """
        text = text.strip()
        if not text:
            return ParsedDescription(
                raw_text=text, core_concept="", modifiers=[],
                concept_id=None, confidence=0.0,
                cognitive_adjustment={}, parse_method="empty",
                needs_teaching=True)

        # 策略1: 精确匹配
        exact = self._registry.lookup(text, lang="zh")
        if exact:
            return ParsedDescription(
                raw_text=text, core_concept=text, modifiers=[],
                concept_id=exact, confidence=1.0,
                cognitive_adjustment={}, parse_method="exact_match",
                needs_teaching=False)

        # 策略2: 模式分解 — 查找已知修饰语+核心概念
        modifiers, core = self._extract_modifiers_and_core(text)
        if core:
            concept_id = self._registry.lookup(core, lang="zh")
            if concept_id:
                adjustment = self._compute_cognitive_adjustment(modifiers)
                return ParsedDescription(
                    raw_text=text, core_concept=core, modifiers=modifiers,
                    concept_id=concept_id, confidence=0.9,
                    cognitive_adjustment=adjustment,
                    parse_method="modifier_decomposition",
                    needs_teaching=False)

        # 策略3: 模糊查找 — 尝试在文本中找到已知概念标签
        fuzzy = self._registry.fuzzy_lookup(text, lang="zh")
        if fuzzy and fuzzy[0][1] > 0.3:
            best = fuzzy[0]
            concept = self._registry.get_concept(best[0])
            label = concept.primary_chinese() if concept else best[0]

            remaining = text
            for lang_label in (concept.all_labels() if concept else [label]):
                remaining = re.sub(re.escape(lang_label), "", remaining, flags=re.IGNORECASE)

            mods = self._extract_simple_modifiers(remaining.strip())
            adjustment = self._compute_cognitive_adjustment(mods)

            return ParsedDescription(
                raw_text=text, core_concept=label, modifiers=mods,
                concept_id=best[0], confidence=best[1],
                cognitive_adjustment=adjustment,
                parse_method="fuzzy_match",
                needs_teaching=False)

        return ParsedDescription(
            raw_text=text, core_concept=text, modifiers=[],
            concept_id=None, confidence=0.0,
            cognitive_adjustment={}, parse_method="unknown",
            needs_teaching=True)

    def _extract_modifiers_and_core(self, text: str) -> Tuple[List[str], str]:
        """从文本中提取修饰语列表和核心概念"""
        for i in range(len(text) - 1, 0, -1):
            suffix = text[i:]
            concept_id = self._registry.lookup(suffix, lang="zh")
            if concept_id:
                prefix = text[:i]
                mods = self._extract_simple_modifiers(prefix)
                return mods, suffix
        return [], ""

    def _extract_simple_modifiers(self, text: str) -> List[str]:
        """从文本中提取简单修饰语词"""
        if not text:
            return []

        # 检查复合修饰语模式
        found = []
        remaining = text
        for pattern in sorted(self.COMMON_MODIFIER_PATTERNS, key=len, reverse=True):
            if pattern in remaining:
                found.append(pattern)
                remaining = remaining.replace(pattern, "", 1)

        # 提取字符级修饰语
        for char in remaining:
            if char in self.MODIFIER_IMPLICATIONS and char not in found:
                found.append(char)
            elif len(char) == 2 and char in self.MODIFIER_IMPLICATIONS:
                found.append(char)

        return found

    def _compute_cognitive_adjustment(self, modifiers: List[str]
                                      ) -> Dict[str, float]:
        """根据修饰语计算认知状态的调整量"""
        adjustment: Dict[str, float] = {
            "energy": 0.0, "entropy": 0.0, "attention": 0.0,
        }
        for mod in modifiers:
            impl = self.MODIFIER_IMPLICATIONS.get(mod, {})
            for key, val in impl.items():
                adjustment[key] = adjustment.get(key, 0.0) + val
        return adjustment

    def sense_from_text(self, text: str,
                        base_energy: float = 0.6,
                        base_entropy: float = 0.25,
                        base_attention: float = 0.7) -> Tuple[ParsedDescription, CognitiveWaveState]:
        """
        从中文描述创建完整的认知波值。

        核心流程:
          1. parse(text) → 概念ID + 修饰语 + 认知调整
          2. 如果有追踪器, 使用原型波值作为基础
          3. 在基础波值上叠加修饰语的认知调整

        Returns:
            (ParsedDescription, CognitiveWaveState)
        """
        parsed = self.parse(text)

        if parsed.concept_id and self._tracker is not None:
            base_wave = self._tracker.get_prototype(parsed.concept_id)
            if base_wave is not None:
                energy = max(0.0, min(1.0, float(base_wave[0])
                              + parsed.cognitive_adjustment.get("energy", 0.0) * 0.3))
                entropy = max(0.0, min(1.0, float(base_wave[1])
                               + parsed.cognitive_adjustment.get("entropy", 0.0) * 0.3))
                attention = max(0.0, min(1.0, float(base_wave[2])
                                   + parsed.cognitive_adjustment.get("attention", 0.0) * 0.3))
                freq_x = float(base_wave[3])
                freq_y = float(base_wave[4])
                amp = float(base_wave[5])
                freq_val = float(base_wave[6])
                phase = float(base_wave[7])
                coh = float(base_wave[8])
            else:
                energy, entropy, attention = base_energy, base_entropy, base_attention
                freq_x, freq_y = 0.55, 0.50
                amp, freq_val = 0.45, 0.45
                phase, coh = 0.0, 0.65
        else:
            energy, entropy, attention = base_energy, base_entropy, base_attention
            freq_x, freq_y = 0.55, 0.50
            amp, freq_val = 0.45, 0.45
            phase, coh = 0.0, 0.65

        wave = CognitiveWaveState(
            energy=energy, entropy=entropy, attention=attention,
            dominant_freq_x=freq_x, dominant_freq_y=freq_y,
            fluctuation_amplitude=amp, fluctuation_frequency=freq_val,
            phase_shift=phase, coherence=coh,
            source="chinese_text_bridge",
            object_label=parsed.concept_id or text,
            metadata={
                "raw_text": text,
                "concept_id": parsed.concept_id,
                "modifiers": parsed.modifiers,
                "cognitive_adjustment": parsed.cognitive_adjustment,
                "confidence": parsed.confidence,
            },
        )

        return parsed, wave

    def export_state(self) -> Dict[str, Any]:
        return {
            "registry_summary": self._registry.summary(),
            "modifier_count": len(self.MODIFIER_IMPLICATIONS),
        }
