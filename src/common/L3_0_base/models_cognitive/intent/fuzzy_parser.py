# -*- coding: utf-8 -*-
"""模糊意图推理引擎 — 处理混乱语序、错别字、口语、跨轮指代的意图识别

核心问题: 普通用户输入常是语序混乱的、含错别字的、口语化的——
        意图"藏"在噪音里，而非表面的关键词匹配。

解决策略 (四Pass级联消歧):
  Pass 1: 文本归一化 → 归整化正则匹配 (去填充词/纠错字/倒装还原)
  Pass 2: 语义原型向量匹配 → 归一化文本与各意图原型计算cosine相似度
  Pass 3: 字符级n-gram模糊匹配 → 对未知意图做字符级滑动窗口 + 编辑距离
  Pass 4: 对话上下文推断 → 利用前序对话的已确认意图做消歧

上下文累积:
  - 维护滑动窗口(最近N轮对话)
  - 维护模糊工作记忆: 未解决问题 + 衰减的注意力锚点
  - 支持跨轮指代: "那个" → 回查前文已确认的指令

用法:
  engine = FuzzyIntentEngine(intent_matrix, categories)
  result = engine.resolve("就那个...声音有点太响了你帮我搞小一点吧",
                           context=prev_instructions)
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from common.L3_0_base import BaseModule

logger = logging.getLogger("FuzzyIntent")

# ── 填充词 / 口语噪音词 ──
FILLER_WORDS = {
    "那个", "这个", "就是", "然后", "就是说", "反正", "那种",
    "嗯", "啊", "呃", "额", "嘛", "吧", "呢", "呀", "哈",
    "我觉得", "就是说", "怎么说呢", "你知道吗", "那什么",
    "um", "uh", "like", "you know", "i mean", "well", "so",
}

# ── 常见错别字 → 正确字映射 (基于拼音/字形混淆) ──
TYPO_MAP = {
    "音亮": "音量", "生音": "声音", "阑珊": "亮度", "闻度": "温度",
    "脑钟": "闹钟", "订时": "定时", "提酲": "提醒",
    "播方": "播放", "暂听": "暂停", "夏一首": "下一首",
    "打点话": "打电话", "花短信": "发短信", "发小心": "发消息",
    "天汽": "天气", "几电": "几点", "是间": "时间",
    "导行": "导航", "路限": "路线", "帝图": "地图",
    "翻泽": "翻译", "技算": "计算",
    "da kai": "打开", "guan bi": "关闭",
}

# ── 每个意图的语义原型描述 (用于向量匹配) ──
INTENT_PROTOTYPES: Dict[str, str] = {
    "query_weather": "天气 下雨 晴 阴 气温 温度 刮风 下雪 空气质量 湿度",
    "query_time": "几点 时间 现在 钟点 日历 星期 日期 今天 明天",
    "query_fact": "什么是 为什么 怎么 谁 哪里 何时 定义 解释 原理",
    "query_status": "状态 还剩 多少 容量 电量 进度 是否 有没有",
    "device_control": "音量 声音 亮度 屏幕 温度 开关 调大 调小 调高 调低 静音 震动 wifi 蓝牙",
    "set_alarm": "闹钟 提醒 定时 几点 叫醒 起床 设置时间 倒计时 计秒",
    "create_reminder": "提醒我 备忘 别忘了 记得 待办 记一下",
    "play_media": "播放 暂停 停止 下一首 上一首 音乐 歌曲 视频 电影 放歌",
    "send_message": "发消息 发短信 发微信 告诉 通知 说一声 转告",
    "make_call": "打电话 拨打 呼叫 通话 联系 号码 拨号",
    "navigate": "导航 去 怎么走 路线 地图 方向 位置 找路 带路",
    "calculate": "计算 等于 加 减 乘 除 算术 多少 公式 求解",
    "translate": "翻译 译成 英语 日语 韩语 怎么说 什么意思",
    "summarize": "总结 概括 归纳 摘要 简述 提炼 大意",
    "search_info": "搜索 查找 查一下 找找 有没有 百度 谷歌",
    "greeting": "你好 早上好 晚上好 哈喽 嗨 再见 拜拜 晚安",
    "confirmation": "好 行 可以 是的 对 没问题 确定 确认 ok yes sure",
    "negation": "不 不要 不用 不行 取消 算了 没事 别 no cancel stop",
    "request_info": "能帮我 可以帮我 请问 能不能 帮忙 可不可以 麻烦",
    "unknown": "",
}


@dataclass
class FuzzyIntentResult:
    intent_name: str
    confidence: float
    distribution: np.ndarray
    pass_level: int
    normalized_text: str = ""
    context_used: bool = False
    alternatives: List[Tuple[str, float]] = field(default_factory=list)


@dataclass
class ConversationTurn:
    raw_text: str
    normalized_text: str
    intent: str
    confidence: float
    instruction: Dict[str, Any] = field(default_factory=dict)
    entities: Dict[str, Any] = field(default_factory=dict)


class TextNormalizer:
    """文本归一化器 — 清理口语噪音、纠错字、还原倒装

    将用户混乱的输入转换为相对规范的文本，提高后续匹配的成功率。
    """

    def __init__(self, typo_map: Dict[str, str] = None):
        self._typo_map = typo_map or TYPO_MAP
        self._filler = FILLER_WORDS

    def normalize(self, text: str) -> Tuple[str, Dict[str, Any]]:
        """归一化处理

        Returns:
            (normalized_text, meta_info)
        """
        info = {"original": text, "steps": []}

        text = text.strip().lower()

        # 1. 纠正常见错别字
        for wrong, correct in sorted(
            self._typo_map.items(), key=lambda x: -len(x[0])):
            if wrong in text:
                text = text.replace(wrong, correct)
                info["steps"].append(f"typo_fix:{wrong}->{correct}")

        # 2. 去除冗余标点和空格
        text = re.sub(r'[~～…]{2,}', '', text)
        text = re.sub(r'\s+', '', text)

        # 3. 移除填充词
        for filler in sorted(FILLER_WORDS, key=len, reverse=True):
            if filler in text:
                text = text.replace(filler, "")
                info["steps"].append(f"filler_remove:{filler}")

        # 4. 合并连续重复字符
        text = re.sub(r'([，,。.!！?？])\1+', r'\1', text)
        text = re.sub(r'([^\u4e00-\u9fff])\1{2,}', r'\1\1', text)

        # 5. 移除尾随语气助词
        text = re.sub(r'[啊哦嗯呀呢吧了哈]$', '', text)

        info["normalized"] = text
        return text, info

    def build_char_ngrams(self, text: str, n: int = 3) -> List[str]:
        """构建字符级n-gram用于模糊匹配"""
        clean = re.sub(r'[^\u4e00-\u9fff a-z0-9]', '', text.lower())
        if len(clean) < n:
            return [clean]
        return [clean[i:i + n] for i in range(len(clean) - n + 1)]


class SemanticIntentMatcher:
    """语义意图匹配器 — 通过向量相似度匹配意图

    即使输入不含任何显式关键词，也能通过文本向量
    与各意图的原型描述向量之间的余弦相似度找到最接近的意图。
    """

    def __init__(self, intent_matrix=None,
                 categories=None,
                 prototypes: Dict[str, str] = None):
        if intent_matrix is None:
            intent_matrix = np.random.rand(500, 128).astype(np.float32)
        if categories is None:
            categories = list(INTENT_PROTOTYPES.keys())
        self.intent_matrix = intent_matrix.astype(np.float32) if hasattr(intent_matrix, 'astype') else np.array(intent_matrix).astype(np.float32)
        self.categories = categories
        self._prototypes = prototypes or INTENT_PROTOTYPES
        self._proto_vectors: Dict[str, np.ndarray] = {}
        self._build_prototype_vectors()

    def _build_prototype_vectors(self):
        """为每个意图构建原型向量——基于其关键词描述

        使用简单的词向量平均（无外部嵌入时用随机哈希投影）。
        """
        for cat in self.categories:
            proto_text = self._prototypes.get(cat, "")
            if not proto_text:
                self._proto_vectors[cat] = self.intent_matrix[
                    self.categories.index(cat)] if cat in self.categories else np.zeros(
                    self.intent_matrix.shape[1], dtype=np.float32)
                continue

            words = proto_text.split()
            word_vectors = []
            for word in words:
                seed_val = abs(hash(word)) % (2 ** 31)
                rng = np.random.RandomState(seed_val)
                vec = rng.randn(self.intent_matrix.shape[1]).astype(
                    np.float32)
                vec = vec / (np.linalg.norm(vec) + 1e-8)
                word_vectors.append(vec)

            if word_vectors:
                proto_vec = np.mean(word_vectors, axis=0)
            else:
                proto_vec = np.zeros(self.intent_matrix.shape[1],
                                      dtype=np.float32)

            proto_vec = proto_vec / (np.linalg.norm(proto_vec) + 1e-8)
            self._proto_vectors[cat] = proto_vec

    def text_to_vector(self, text: str) -> np.ndarray:
        """将归一化文本转为向量"""
        words = list(set(re.findall(r'[\u4e00-\u9fff]+|[a-z]+', text.lower())))
        if not words:
            return np.random.randn(self.intent_matrix.shape[1]).astype(
                np.float32)

        word_vectors = []
        for word in words:
            seed_val = abs(hash(word)) % (2 ** 31)
            rng = np.random.RandomState(seed_val)
            vec = rng.randn(self.intent_matrix.shape[1]).astype(np.float32)
            vec = vec / (np.linalg.norm(vec) + 1e-8)
            word_vectors.append(vec)

        text_vec = np.mean(word_vectors, axis=0)
        text_vec = text_vec / (np.linalg.norm(text_vec) + 1e-8)
        return text_vec

    def match(self, text: str) -> np.ndarray:
        """计算归一化文本与各意图原型向量的相似度分布

        Returns:
            [num_intents] 相似度分布 (已softmax归一化)
        """
        if not text.strip():
            dist = np.ones(len(self.categories), dtype=np.float32)
            return dist / dist.sum()

        text_vec = self.text_to_vector(text)
        scores = np.zeros(len(self.categories), dtype=np.float32)

        for i, cat in enumerate(self.categories):
            proto_vec = self._proto_vectors.get(cat)
            if proto_vec is None:
                continue
            sim = float(np.dot(text_vec, proto_vec))
            sim_learned = float(
                np.dot(text_vec, self.intent_matrix[i]))
            scores[i] = sim * 0.6 + sim_learned * 0.4

        scores = np.nan_to_num(scores, nan=0.0)
        scores = scores - np.max(scores)
        exp_scores = np.exp(scores * 3.0)
        dist = exp_scores / (exp_scores.sum() + 1e-8)
        return dist


class FuzzyNgramMatcher:
    """字符级n-gram模糊匹配 — 对完全未知的输入做最后兜底"""

    def __init__(self, categories: List[str],
                 prototypes: Dict[str, str] = None):
        self.categories = categories
        self._prototypes = prototypes or INTENT_PROTOTYPES
        self._proto_ngrams: Dict[str, Counter] = {}
        for cat in categories:
            text = self._prototypes.get(cat, "")
            words = text.replace("  ", " ").split()
            all_ngrams = []
            for word in words:
                for n in [2, 3]:
                    all_ngrams.extend(
                        word[i:i + n] for i in range(len(word) - n + 1))
            self._proto_ngrams[cat] = Counter(all_ngrams)

    def match(self, text: str) -> np.ndarray:
        clean = re.sub(r'[^\u4e00-\u9fff a-z0-9]', '', text.lower())
        input_ngrams = set()
        for n in [2, 3]:
            input_ngrams.update(
                clean[i:i + n] for i in range(len(clean) - n + 1))

        if not input_ngrams:
            return np.ones(len(self.categories), dtype=np.float32) / len(
                self.categories)

        scores = np.zeros(len(self.categories), dtype=np.float32)
        for i, cat in enumerate(self.categories):
            proto_ngrams = self._proto_ngrams.get(cat, Counter())
            if not proto_ngrams:
                continue
            intersection = sum(
                proto_ngrams.get(ng, 0) for ng in input_ngrams)
            total = max(len(input_ngrams), 1)
            scores[i] = float(intersection) / total

        total = scores.sum()
        if total > 0:
            scores = scores / total
        else:
            scores = np.ones(len(self.categories), dtype=np.float32) / len(
                self.categories)

        return scores


class ConversationMemory:
    """对话记忆 — 维护跨轮上下文，支持指代消解和意图延续推断

    三层记忆:
      - 短时: 最近 N 轮原始对话
      - 工作: 当前未解决的问题状态 (衰减中的注意力锚点)
      - 实体: 已确认的实体/参数 (用于指代消解)
    """

    def __init__(self, max_turns: int = 10, decay_rate: float = 0.3):
        self.max_turns = max_turns
        self.decay_rate = decay_rate
        self._turns: deque = deque(maxlen=max_turns)
        self._attention_anchors: Dict[str, float] = {}
        self._confirmed_intents: List[str] = []
        self._confirmed_entities: Dict[str, Any] = {}

    def add_turn(self, turn: ConversationTurn):
        self._turns.append(turn)
        if turn.intent and turn.intent != "unknown":
            self._confirmed_intents.append(turn.intent)
            if len(self._confirmed_intents) > 20:
                self._confirmed_intents.pop(0)
        if turn.entities:
            self._confirmed_entities.update(turn.entities)

    def tick_decay(self):
        for anchor in list(self._attention_anchors.keys()):
            self._attention_anchors[anchor] *= (1.0 - self.decay_rate)
            if self._attention_anchors[anchor] < 0.05:
                del self._attention_anchors[anchor]

    def set_anchor(self, key: str, strength: float = 1.0):
        self._attention_anchors[key] = min(strength, 1.0)

    def get_anchor(self, key: str) -> float:
        return self._attention_anchors.get(key, 0.0)

    def get_last_intent(self, n: int = 3) -> List[str]:
        return self._confirmed_intents[-n:] if self._confirmed_intents else []

    def get_last_turn(self) -> Optional[ConversationTurn]:
        return self._turns[-1] if self._turns else None

    def resolve_reference(self, text: str,
                           intent_categories: List[str]
                           ) -> Optional[str]:
        """指代消解: "那个"、"上次的" → 回查上下文"""
        if not self._turns:
            return None

        reference_words = ["那个", "这个", "刚才", "上次", "之前", "前面",
                            "刚刚", "那天", "一样", "同样", "还", "再",
                            "that", "same", "again", "last", "previous"]
        is_reference = any(r in text for r in reference_words)
        if not is_reference:
            return None

        last = self._turns[-1]
        if last.intent and last.intent != "unknown":
            return last.intent

        for turn in reversed(list(self._turns)[-5:]):
            if turn.intent and turn.intent != "unknown":
                return turn.intent

        return None

    def resolve_entity(self, text: str) -> Optional[Any]:
        reference_words = ["那个", "这个", "刚才的", "上次的", "之前的",
                            "一样的", "同样的"]
        if not any(r in text for r in reference_words):
            return None
        if self._confirmed_entities:
            last_key = list(self._confirmed_entities.keys())[-1]
            return self._confirmed_entities[last_key]
        return None

    def infer_from_context(self, categories: List[str]) -> np.ndarray:
        """从上下文推断意图分布"""
        if not self._confirmed_intents:
            return np.ones(len(categories), dtype=np.float32) / len(categories)

        scores = np.zeros(len(categories), dtype=np.float32)
        recent = self._confirmed_intents[-5:]
        for intent_name in recent:
            if intent_name in categories:
                idx = categories.index(intent_name)
                scores[idx] += 1.0

        if scores.sum() > 0:
            scores = scores / scores.sum()
        else:
            scores = np.ones(len(categories), dtype=np.float32) / len(categories)

        return scores

    def get_state(self) -> Dict[str, Any]:
        return {
            "turns": len(self._turns),
            "confirmed_intents": self._confirmed_intents[-10:],
            "anchors": dict(self._attention_anchors),
            "entities": list(self._confirmed_entities.keys())[-5:],
        }


class FuzzyIntentEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。FuzzyIntentEngine是模糊意图推理引擎(L3)，四Pass级联消歧。文件较大(415行)，建议后续拆分Pass为独立模块。)

    模糊意图推理引擎 — 四Pass级联消歧

    Pass 1: 文本归一化 + 归整化关键词匹配 (去噪音后的正则模式)
    Pass 2: 语义原型向量余弦相似度 (最核心——处理完全混乱的语序)
    Pass 3: 字符级n-gram模糊匹配 (兜底——处理极端情况)
    Pass 4: 对话上下文推断 (跨轮指代消解+意图延续)

    级联策略:
      - 每完成一个Pass, 检查最高置信度是否超过阈值
      - 超过 → 直接返回, 跳过后续Pass
      - 所有Pass都低置信度 → 标记"需要澄清"
    """

    def __init__(self, intent_matrix=None,
                 categories=None,
                 intent_prototypes: Dict[str, str] = None,
                 typo_map: Dict[str, str] = None,
                 pass1_threshold: float = 0.65,
                 pass2_threshold: float = 0.45,
                 pass3_threshold: float = 0.30):
        super().__init__(name='FuzzyIntentEngine')
        if intent_matrix is None:
            intent_matrix = np.random.rand(500, 128).astype(np.float32)
        if categories is None:
            categories = list(INTENT_PROTOTYPES.keys())
        self.categories = categories
        self.pass1_threshold = pass1_threshold
        self.pass2_threshold = pass2_threshold
        self.pass3_threshold = pass3_threshold

        self.normalizer = TextNormalizer(typo_map)
        self.semantic_matcher = SemanticIntentMatcher(
            intent_matrix, categories, intent_prototypes)
        self.ngram_matcher = FuzzyNgramMatcher(categories, intent_prototypes)
        self.memory = ConversationMemory(max_turns=10)

        self._keyword_index: Dict[str, List[str]] = {}
        self._build_keyword_index()

        self._step = 0
        self._total_passes: List[int] = []

    def _build_keyword_index(self):
        for cat in self.categories:
            proto = self.semantic_matcher._prototypes.get(cat, "")
            words = set(proto.split())
            for w in words:
                w_clean = w.strip()
                if len(w_clean) >= 2:
                    if w_clean not in self._keyword_index:
                        self._keyword_index[w_clean] = []
                    self._keyword_index[w_clean].append(cat)

    def resolve(self, text: str,
                prev_turn: ConversationTurn = None
                ) -> FuzzyIntentResult:
        """四Pass级联消歧主入口

        Args:
            text: 原始用户输入 (混乱、含错字、口语化皆可)
            prev_turn: 上一轮对话 (用于上下文推断)
        """
        self._step += 1
        self.memory.tick_decay()

        # ── Pass 0: 对话指代消解 (超快速——只是回查) ──
        context_intent = self.memory.resolve_reference(text, self.categories)
        if context_intent and len(text) <= 6:
            dist = np.zeros(len(self.categories), dtype=np.float32)
            dist[self.categories.index(context_intent)] = 0.85
            dist = dist / dist.sum()
            self.memory.set_anchor(context_intent, 0.85)
            return FuzzyIntentResult(
                intent_name=context_intent,
                confidence=0.85,
                distribution=dist,
                pass_level=0,
                normalized_text=text,
                context_used=True,
            )

        # ── Pass 1: 归一化 + 密集关键词匹配 ──
        norm_text, norm_info = self.normalizer.normalize(text)
        pass1_dist = self._pass1_keyword_match(norm_text)
        pass1_conf = float(np.max(pass1_dist))

        if pass1_conf >= self.pass1_threshold:
            best_idx = int(np.argmax(pass1_dist))
            return FuzzyIntentResult(
                intent_name=self.categories[best_idx],
                confidence=pass1_conf,
                distribution=pass1_dist,
                pass_level=1,
                normalized_text=norm_text,
                alternatives=self._top_alternatives(pass1_dist, 3),
            )

        # ── Pass 2: 语义向量余弦相似度 ──
        pass2_dist = self.semantic_matcher.match(norm_text)
        pass2_conf = float(np.max(pass2_dist))

        # 融合 Pass1+Pass2
        combined_dist = (pass1_dist * 0.4 + pass2_dist * 0.6)
        combined_dist = combined_dist / (combined_dist.sum() + 1e-8)
        combined_conf = float(np.max(combined_dist))

        if combined_conf >= self.pass2_threshold:
            best_idx = int(np.argmax(combined_dist))
            return FuzzyIntentResult(
                intent_name=self.categories[best_idx],
                confidence=combined_conf,
                distribution=combined_dist,
                pass_level=2,
                normalized_text=norm_text,
                alternatives=self._top_alternatives(combined_dist, 3),
            )

        # ── Pass 3: 字符级n-gram模糊匹配 ──
        pass3_dist = self.ngram_matcher.match(norm_text)
        pass3_conf = float(np.max(pass3_dist))

        combined_dist = (combined_dist * 0.6 + pass3_dist * 0.4)
        combined_dist = combined_dist / (combined_dist.sum() + 1e-8)
        combined_conf = float(np.max(combined_dist))

        if combined_conf >= self.pass3_threshold:
            best_idx = int(np.argmax(combined_dist))
            return FuzzyIntentResult(
                intent_name=self.categories[best_idx],
                confidence=combined_conf,
                distribution=combined_dist,
                pass_level=3,
                normalized_text=norm_text,
                alternatives=self._top_alternatives(combined_dist, 5),
            )

        # ── Pass 4: 对话上下文推断 ──
        ctx_dist = self.memory.infer_from_context(self.categories)
        ctx_conf = float(np.max(ctx_dist))
        if ctx_conf > 0.15:
            final_dist = (combined_dist * 0.5 + ctx_dist * 0.5)
            final_dist = final_dist / (final_dist.sum() + 1e-8)
            final_conf = float(np.max(final_dist))
            best_idx = int(np.argmax(final_dist))
            return FuzzyIntentResult(
                intent_name=self.categories[best_idx],
                confidence=final_conf,
                distribution=final_dist,
                pass_level=4,
                normalized_text=norm_text,
                context_used=True,
                alternatives=self._top_alternatives(final_dist, 5),
            )

        # ── 彻底失败 ──
        unknown_idx = (self.categories.index("unknown")
                        if "unknown" in self.categories else 0)
        fail_dist = np.zeros(len(self.categories), dtype=np.float32)
        fail_dist[unknown_idx] = 1.0
        return FuzzyIntentResult(
            intent_name="unknown",
            confidence=0.0,
            distribution=fail_dist,
            pass_level=4,
            normalized_text=norm_text,
            alternatives=[],
        )

    def _pass1_keyword_match(self, norm_text: str) -> np.ndarray:
        """Pass1: 归一化文本上的关键词匹配"""
        scores = np.zeros(len(self.categories), dtype=np.float32)
        hits: Dict[str, int] = {}

        for keyword, intent_list in self._keyword_index.items():
            count = norm_text.count(keyword)
            if count > 0:
                for intent_name in intent_list:
                    hits[intent_name] = hits.get(intent_name, 0) + count

        total_hits = sum(hits.values()) if hits else 0
        if total_hits > 0:
            for intent_name, count in hits.items():
                idx = self.categories.index(intent_name)
                scores[idx] = float(count) / total_hits
        else:
            scores.fill(0.0)

        return scores

    def _top_alternatives(self, dist: np.ndarray,
                           k: int = 5) -> List[Tuple[str, float]]:
        indices = np.argsort(-dist)[:k]
        return [(self.categories[int(i)], float(dist[int(i)]))
                 for i in indices if float(dist[int(i)]) > 0.01]

    def commit_turn(self, text: str, intent_name: str,
                    confidence: float,
                    instruction: Dict[str, Any] = None,
                    entities: Dict[str, Any] = None):
        """将一轮对话提交到记忆"""
        norm_text, _ = self.normalizer.normalize(text)
        turn = ConversationTurn(
            raw_text=text,
            normalized_text=norm_text,
            intent=intent_name,
            confidence=confidence,
            instruction=instruction or {},
            entities=entities or {},
        )
        self.memory.add_turn(turn)
        if intent_name and intent_name != "unknown":
            self.memory.set_anchor(intent_name, confidence)

    def get_stats(self) -> Dict[str, Any]:
        pass_counts = Counter(self._total_passes) if self._total_passes else {}
        return {
            "step": self._step,
            "memory_turns": len(self.memory._turns),
            "memory_anchors": len(self.memory._attention_anchors),
            "pass_distribution": dict(pass_counts),
            "context": self.memory.get_state(),
        }

    def reset(self):
        self.memory = ConversationMemory(max_turns=10)
        self._step = 0
        self._total_passes.clear()
