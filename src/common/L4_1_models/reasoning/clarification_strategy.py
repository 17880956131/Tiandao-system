# -*- coding: utf-8 -*-
"""主动澄清策略引擎 — 从模糊意图到精准对话

当意图置信度不足或缺关键参数时, 系统不直接猜错,
而是生成精准的澄清问句, 与用户交互消歧。

三种澄清模式:
  1. 最小澄清 (confirm): 置信度中等 → "你是想XXX吗?" → 用户只需确认
  2. 选项澄清 (select): 多意图并列 → "你想A、B还是C?" → 用户选择
  3. 补全提示 (complete): 意图清晰但缺参数 → "请告诉我具体时间" → 引导补充

澄清生命周期:
  发起澄清 → 存入pending → 等待用户回应 → 
  用户说"对"/"确认" → 执行 → 学习反馈 → 移除pending
  用户说"不是" → 降低该意图权重 → 重新消歧
  超时无回应 → 主动重问 → 3次后放弃

与认知矩阵联动:
  - 从意图痕迹中获取候选意图
  - 澄清确认后 → 强化对应意图痕迹
  - 澄清被否定 → 衰减对应意图并触发重新解析

用法:
  engine = ClarificationEngine(categories, templates)
  question = engine.generate_clarification(
      intent_result, missing_slots, trace_tracker)
  # → ClarificationQuestion(type="confirm", text="你是想设置闹钟吗?")
"""


from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.reasoning.clarification_types import ClarificationType

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("Clarification")


@dataclass
class ClarificationQuestion:
    q_type: ClarificationType
    text: str
    intent_candidates: List[str] = field(default_factory=list)
    missing_slots: List[str] = field(default_factory=list)
    confidence: float = 0.0
    step: int = 0
    retry_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.q_type.value,
            "text": self.text,
            "intent_candidates": self.intent_candidates,
            "missing_slots": self.missing_slots,
            "confidence": self.confidence,
        }


CLARIFICATION_TEMPLATES = {
    "confirm": [
        "你是想{action}吗？",
        "你的意思是{action}？",
        "确认一下：是要{action}对吧？",
        "{action}，是这样吗？",
        "我理解你是想{action}，对吗？",
    ],
    "select": [
        "你是想{candidates}？",
        "请问你是要{candidates}还是其他？",
        "你的意思可能是{candidates}，哪一个更接近？",
        "没太听清楚，你能再说一下是要{candidates}吗？",
    ],
    "complete": [
        "请告诉我{slots}。",
        "还需要知道{slots}，能补充一下吗？",
        "好的，不过{slots}是什么呢？",
        "明白了，但{slots}还不太清楚，能说一下吗？",
    ],
    "rephrase": [
        "抱歉我没听懂，能换个方式再说一遍吗？",
        "不好意思，没理解你的意思，能再说一次吗？",
        "我没太明白，能重新描述一下吗？",
    ],
}

INTENT_NATURAL_NAMES = {
    "query_weather": "查询天气",
    "query_time": "查时间",
    "query_fact": "查资料",
    "query_status": "查状态",
    "device_control": "调节设备",
    "set_alarm": "设置闹钟",
    "create_reminder": "创建提醒",
    "play_media": "播放音乐",
    "send_message": "发消息",
    "make_call": "打电话",
    "navigate": "导航",
    "calculate": "计算",
    "translate": "翻译",
    "summarize": "总结",
    "search_info": "搜索",
    "greeting": "打招呼",
    "confirmation": "确认",
    "negation": "取消",
    "request_info": "咨询",
    "unknown": "其他",
}

SLOT_NATURAL_NAMES = {
    "time": "具体时间",
    "number": "数值",
    "target": "目标",
    "location": "地点",
    "target_extra": "额外信息",
}

ACTION_VERB_PAIRS = {
    "query_weather": "查询天气",
    "query_time": "查询时间",
    "query_fact": "查一下{target}",
    "device_control": "调节{target}",
    "set_alarm": "设置{time}的闹钟",
    "create_reminder": "创建{time}的提醒",
    "play_media": "播放{target}",
    "send_message": "给{target}发消息",
    "make_call": "给{target}打电话",
    "navigate": "导航到{location}",
    "calculate": "计算{target}",
    "translate": "翻译{target}",
    "summarize": "总结{target}",
    "search_info": "搜索{target}",
}


class ClarificationEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。ClarificationEngine是主动澄清策略引擎，支持COMPLETE/CONFIRM/SELECT/REPHRASE四种澄清模式。)

    主动澄清策略引擎

    根据意图置信度、缺失槽位、意图痕迹状态,
    决定澄清类型并生成自然语言澄清问句。

    决策逻辑:
      - 高置信度 + 缺槽位 → COMPLETE (补全提示)
      - 中置信度 + 槽位全 → CONFIRM (最小澄清)
      - 中置信度 + 多候选 → SELECT (选项澄清)
      - 低置信度 → REPHRASE (要求重述)
    """

    def __init__(self, categories: List[str] = None,
                 templates: Dict[str, List[str]] = None,
                 intent_names: Dict[str, str] = None):
        self.categories = categories or []
        self._templates = templates or CLARIFICATION_TEMPLATES
        self._intent_names = intent_names or INTENT_NATURAL_NAMES

        self._pending: Dict[int, ClarificationQuestion] = {}
        self._pending_counter = 0
        self._retry_counts: Dict[int, int] = {}
        self._max_retries = 3
        self._history: List[ClarificationQuestion] = []

    def generate_clarification(
        self,
        intent_name: str,
        confidence: float,
        distribution: np.ndarray = None,
        missing_slots: List[str] = None,
        known_params: Dict[str, Any] = None,
        trace_tracker: Any = None,
        energy: float = 0.5,
    ) -> Optional[ClarificationQuestion]:
        """生成最佳的澄清问句

        Args:
            intent_name: 当前最佳意图名称
            confidence: 意图置信度 0~1
            distribution: 意图分布 [num_intents]
            missing_slots: 缺失槽位列表
            known_params: 已知参数 {target: "音量", ...}
            trace_tracker: IntentTraceTracker 实例(获取历史候选)
            energy: 认知能量

        Returns:
            ClarificationQuestion 或 None (不需要澄清时)
        """
        missing = missing_slots or []
        params = known_params or {}

        # 决策树: 选择澄清类型
        if confidence < 0.12:
            return self._rephrase()

        if missing and confidence >= 0.45:
            return self._complete(intent_name, missing, params)

        if confidence >= 0.65 and not missing:
            return None

        if confidence < 0.65 and confidence >= 0.35:
            candidates = self._get_candidates(intent_name, distribution, trace_tracker)
            if len(candidates) >= 3:
                return self._select(candidates, params)
            return self._confirm(intent_name, params)

        if confidence < 0.35 and confidence >= 0.12:
            candidates = self._get_candidates(intent_name, distribution, trace_tracker)
            if len(candidates) >= 3:
                return self._select(candidates, params)
            return self._confirm(intent_name, params)

        return None

    def _confirm(self, intent_name: str,
                  params: Dict[str, Any] = None) -> ClarificationQuestion:
        params = params or {}
        action_text = self._format_action(intent_name, params)
        template = self._pick_template("confirm")
        text = template.format(action=action_text)
        return self._make_question(ClarificationType.CONFIRM, text, [intent_name])

    def _select(self, candidates: List[str],
                 params: Dict[str, Any] = None) -> ClarificationQuestion:
        params = params or {}
        names = [self._intent_names.get(c, c) for c in candidates[:4]]

        if len(names) == 1:
            candidate_text = names[0]
        elif len(names) == 2:
            candidate_text = f"{names[0]}还是{names[1]}"
        else:
            candidate_text = "、".join(names[:-1]) + f"还是{names[-1]}"

        template = self._pick_template("select")
        text = template.format(candidates=candidate_text)
        return self._make_question(ClarificationType.SELECT, text, candidates)

    def _complete(self, intent_name: str,
                   missing: List[str],
                   params: Dict[str, Any] = None) -> ClarificationQuestion:
        params = params or {}
        slot_texts = [SLOT_NATURAL_NAMES.get(s, s) for s in missing]

        if len(slot_texts) == 1:
            slots_str = slot_texts[0]
        elif len(slot_texts) == 2:
            slots_str = f"{slot_texts[0]}和{slot_texts[1]}"
        else:
            slots_str = "、".join(slot_texts)

        template = self._pick_template("complete")
        text = template.format(slots=slots_str)
        return self._make_question(
            ClarificationType.COMPLETE, text, [intent_name], missing)

    def _rephrase(self) -> ClarificationQuestion:
        template = self._pick_template("rephrase")
        return self._make_question(ClarificationType.REPHRASE, template, [])

    def _get_candidates(self, primary: str,
                         distribution: np.ndarray = None,
                         trace_tracker: Any = None) -> List[str]:
        candidates = [primary] if primary else []

        if distribution is not None:
            dist = np.atleast_1d(distribution)
            top_indices = np.argsort(-dist)[:5]
            for i in top_indices:
                name = self.categories[int(i)] if i < len(self.categories) else ""
                if name and name != primary and name != "unknown":
                    candidates.append(name)

        if trace_tracker is not None:
            active = trace_tracker.get_active_intents(threshold=0.08)
            for name, _ in active:
                if name not in candidates and name != "unknown":
                    candidates.append(name)

        seen = set()
        unique = []
        for c in candidates:
            if c not in seen:
                seen.add(c)
                unique.append(c)

        return unique[:4]

    def _format_action(self, intent_name: str,
                        params: Dict[str, Any]) -> str:
        verb = ACTION_VERB_PAIRS.get(
            intent_name, self._intent_names.get(intent_name, intent_name))
        try:
            return verb.format(**{k: str(v) for k, v in params.items()})
        except (KeyError, ValueError) as e:
            logger.warning("_format_action 执行失败: %s", e)
            return self._intent_names.get(intent_name, intent_name)

    def _pick_template(self, t_type: str) -> str:
        templates = self._templates.get(t_type, [""])
        return templates[hash(str(self._pending_counter)) % len(templates)]

    def _make_question(self, q_type: ClarificationType, text: str,
                        candidates: List[str] = None,
                        missing_slots: List[str] = None) -> ClarificationQuestion:
        self._pending_counter += 1
        q = ClarificationQuestion(
            q_type=q_type,
            text=text,
            intent_candidates=candidates or [],
            missing_slots=missing_slots or [],
            confidence=0.0,
            step=self._pending_counter,
        )
        return q

    def register_pending(self, question: ClarificationQuestion) -> int:
        qid = question.step
        self._pending[qid] = question
        self._retry_counts[qid] = 0
        return qid

    def handle_response(self, qid: int, user_response: str
                         ) -> Tuple[Optional[str], bool]:
        """处理用户对澄清的回应

        Returns:
            (resolved_intent_or_None, is_confirmed)
            - 确认: ("device_control", True)
            - 否定: (None, False)
            - 选择: candidate中匹配的意图名
        """
        if qid not in self._pending:
            return None, False

        question = self._pending[qid]
        resp_lower = user_response.lower().strip()

        positive_words = {"对", "是", "好", "行", "可以", "嗯", "是的", "对的",
                           "没错", "确认", "ok", "yes", "sure", "yep", "yeah"}
        negative_words = {"不", "不是", "不对", "不行", "错了", "no", "nope",
                           "cancel", "不要", "取消", "算了"}

        if resp_lower in positive_words or resp_lower.startswith(
            tuple(positive_words)):
            resolved = (question.intent_candidates[0]
                         if question.intent_candidates else None)
            self._remove_pending(qid)
            self._history.append(question)
            return resolved, True

        if resp_lower in negative_words or resp_lower.startswith(
            tuple(negative_words)):
            self._remove_pending(qid)
            return None, False

        for candidate in question.intent_candidates:
            cn_name = self._intent_names.get(candidate, candidate)
            if cn_name in user_response or candidate in resp_lower:
                self._remove_pending(qid)
                self._history.append(question)
                return candidate, True

        self._retry_counts[qid] = self._retry_counts.get(qid, 0) + 1
        if self._retry_counts[qid] >= self._max_retries:
            self._remove_pending(qid)
            return None, False

        return None, False

    def handle_timeout(self, qid: int) -> Optional[ClarificationQuestion]:
        if qid not in self._pending:
            return None
        self._retry_counts[qid] = self._retry_counts.get(qid, 0) + 1
        if self._retry_counts[qid] >= self._max_retries:
            self._remove_pending(qid)
            return None
        question = self._pending[qid]
        question.retry_count += 1
        return question

    def _remove_pending(self, qid: int):
        self._pending.pop(qid, None)
        self._retry_counts.pop(qid, None)

    def has_pending(self) -> bool:
        return len(self._pending) > 0

    def get_pending(self) -> List[ClarificationQuestion]:
        return list(self._pending.values())

    def get_pending_question(self, qid: int = None
                              ) -> Optional[ClarificationQuestion]:
        if qid is not None:
            return self._pending.get(qid)
        values = list(self._pending.values())
        return values[0] if values else None

    def get_stats(self) -> Dict[str, Any]:
        return {
            "pending_count": len(self._pending),
            "total_generated": self._pending_counter,
            "history_count": len(self._history),
            "retry_distribution": dict(self._retry_counts),
        }

    def reset(self):
        self._pending.clear()
        self._retry_counts.clear()
        self._history.clear()
        self._pending_counter = 0
