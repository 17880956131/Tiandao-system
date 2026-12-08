# -*- coding: utf-8 -*-
"""意图解析器 — 意图→指令映射 + 槽位填充 + 结构化指令生成

将意图类别和参数槽位转换为系统可执行指令:
  intent_result + raw_text → IntentParser → ExecutableInstruction

三层映射:
  1. 槽位填充: 正则模式从文本中提取参数 (时间/地点/数值/目标)
  2. 意图→动作: 意图类别映射到可调用的系统函数
  3. 指令生成: 结构化输出 → 执行器/插件管理器调用

与认知矩阵联动:
  - 解析结果更新 cognitive_state.intent_layer
  - 置信度影响执行优先级
  - 失败反馈触发反思→重新解析

用法:
  parser = IntentParser()
  instruction = parser.parse("帮我把音量调高两格", intent_result)
  # → ExecutableInstruction(action="device_control", params={...})
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("IntentParser")

TIME_PATTERNS = [
    (r'(\d{1,2})[点时:](\d{1,2})(?:分)?', 'time_hhmm'),
    (r'明天(?:上午|下午)?\s*(\d{1,2})[点时]', 'tomorrow_time'),
    (r'(?:今天)?(?:上午|下午)?\s*(\d{1,2})[点时]', 'today_time'),
    (r'(\d+)秒[钟后]?', 'after_seconds'),
    (r'(\d+)分[钟后]?', 'after_minutes'),
    (r'(\d+)小?时[后]?', 'after_hours'),
    (r'(\d+)天[后]?', 'after_days'),
]

NUMBER_PATTERNS = [
    (r'([+-]?\d+(?:\.\d+)?)', 'number'),
    (r'[一二三四五六七八九十百千]+(\d+)?', 'chinese_number'),
]

TARGET_PATTERNS = [
    (r'(音量|声音|亮度|温度|速度)', 'device_target'),
    (r'(播放|暂停|停止|下一首|上一首)', 'media_action'),
    (r'(闹钟|提醒|定时器|倒计时)', 'reminder_type'),
    (r'(打电话|发短信|发消息)给\s*(.+)', 'contact_action'),
    (r'(打开|启动|关闭|退出)\s*(.+)', 'app_action'),
    (r'导航到\s*(.+)', 'navigate_target'),
    (r'(天气|时间|日期|新闻|股票)', 'query_target'),
    (r'(翻译|总结|计算)\s*(.+)', 'compute_target'),
]

LOCATION_PATTERNS = [
    (r'在\s*(.+?)(?:的|附近|周围)', 'location'),
    (r'(北京|上海|广州|深圳|杭州|成都|武汉|南京)', 'city'),
]


@dataclass
class ExecutableInstruction:
    action: str
    action_fn: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    raw_input: str = ""
    confidence: float = 0.5
    intent_name: str = ""
    requires_confirm: bool = False

    def to_system_call(self) -> str:
        params_str = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        fn = self.action_fn or self.action
        return f"{fn}({params_str})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "action_fn": self.action_fn,
            "params": self.params,
            "raw_input": self.raw_input,
            "confidence": self.confidence,
            "intent_name": self.intent_name,
            "requires_confirm": self.requires_confirm,
        }


class SlotFiller(BaseModule):
    """槽位填充器 — 从文本中提取结构化参数

    支持: 时间提取、数值提取、目标提取、位置提取
    """

    def __init__(self):
        self._time_re = [(re.compile(p), e) for p, e in TIME_PATTERNS]
        self._num_re = [(re.compile(p), e) for p, e in NUMBER_PATTERNS]
        self._target_re = [(re.compile(p), e) for p, e in TARGET_PATTERNS]
        self._loc_re = [(re.compile(p), e) for p, e in LOCATION_PATTERNS]

    def extract(self, text: str) -> Dict[str, Any]:
        slots = {}
        slots.update(self._extract_time(text))
        slots.update(self._extract_number(text))
        slots.update(self._extract_target(text))
        slots.update(self._extract_location(text))
        return slots

    def _extract_time(self, text: str) -> Dict[str, Any]:
        for regex, entity in self._time_re:
            m = regex.search(text)
            if m:
                return {"time": m.group(0).strip(), "time_entity": entity}
        return {}

    def _extract_number(self, text: str) -> Dict[str, Any]:
        for regex, entity in self._num_re:
            m = regex.search(text)
            if m:
                raw = m.group(0)
                try:
                    val = m.group(1)
                    if val is not None:
                        return {"number": float(val), "number_entity": entity}
                    return {"number_str": raw, "number_entity": entity}
                except (ValueError, TypeError) as e:
                    logger.warning("_extract_number 执行失败: %s", e)
                    return {"number_str": raw, "number_entity": entity}
        return {}

    def _extract_target(self, text: str) -> Dict[str, Any]:
        result = {}
        for regex, entity in self._target_re:
            m = regex.search(text)
            if m:
                groups = m.groups()
                result["target_entity"] = entity
                if len(groups) == 1:
                    result["target"] = groups[0].strip()
                elif len(groups) >= 2:
                    result["target"] = groups[0].strip()
                    result["target_extra"] = groups[1].strip()
                break
        return result

    def _extract_location(self, text: str) -> Dict[str, Any]:
        for regex, entity in self._loc_re:
            m = regex.search(text)
            if m:
                return {"location": m.group(1).strip(),
                        "location_entity": entity}
        return {}


class IntentParser(BaseModule):
    """意图解析器 — 意图分类 + 槽位填充 → 可执行指令

    intent_to_action 映射表定义每类意图对应的系统动作。
    支持反思闭环: 执行失败→重新解析→调整置信度。
    """

    def __init__(self):
        self.slot_filler = SlotFiller()
        self.intent_to_action: Dict[str, Callable] = self._build_action_map()
        self._intent_required_slots: Dict[str, List[str]] = {
            "device_control": ["target", "number"],
            "set_alarm": ["time"],
            "create_reminder": ["time", "target"],
            "play_media": ["target"],
            "send_message": ["target"],
            "make_call": ["target"],
            "navigate": ["location"],
            "translate": ["target"],
            "calculate": ["target"],
        }
        self._step = 0
        self._history: List[ExecutableInstruction] = []

    def _build_action_map(self) -> Dict[str, Callable]:
        return {
            "query_weather": lambda s: self._gen("weather_api.get", s, "location"),
            "query_time": lambda s: self._gen("time_api.get_current", s),
            "query_fact": lambda s: self._gen("knowledge_base.query", s, "target"),
            "query_status": lambda s: self._gen("system_api.status", s, "target"),
            "device_control": lambda s: self._gen("adjust_device", s,
                                                   "target", "number"),
            "set_alarm": lambda s: self._gen("alarm_manager.set", s, "time"),
            "create_reminder": lambda s: self._gen("reminder_manager.create", s,
                                                    "time", "target"),
            "play_media": lambda s: self._gen("media_player.control", s, "target"),
            "send_message": lambda s: self._gen("messaging.send", s, "target"),
            "make_call": lambda s: self._gen("phone.dial", s, "target"),
            "navigate": lambda s: self._gen("navigation.route_to", s, "location"),
            "calculate": lambda s: self._gen("calculator.eval", s, "target"),
            "translate": lambda s: self._gen("translator.translate", s, "target"),
            "summarize": lambda s: self._gen("summarizer.summarize", s, "target"),
            "search_info": lambda s: self._gen("search_engine.query", s, "target"),
            "greeting": lambda s: self._gen("system_api.respond", s),
            "confirmation": lambda s: self._gen("system_api.confirm", s),
            "negation": lambda s: self._gen("system_api.negate", s),
            "request_info": lambda s: self._gen("system_api.request_info", s),
        }

    def _gen(self, fn: str, slots: Dict[str, Any],
              *param_keys: str) -> ExecutableInstruction:
        params = {}
        for key in param_keys:
            if key in slots:
                params[key] = slots[key]
        return ExecutableInstruction(
            action=fn,
            action_fn=fn.split(".")[0],
            params=params,
        )

    def parse(self, text: str, intent_name: str,
              confidence: float = 0.5) -> ExecutableInstruction:
        """解析自然语言文本 → 可执行指令

        Args:
            text: 用户输入文本
            intent_name: 识别的意图类别 (如 "device_control")
            confidence: 意图置信度 0~1

        Returns:
            ExecutableInstruction
        """
        self._step += 1

        slots = self.slot_filler.extract(text)
        slots["_raw_text"] = text
        slots["_intent_confidence"] = confidence

        action_fn = self.intent_to_action.get(intent_name)
        if action_fn is None:
            result = ExecutableInstruction(
                action="unknown_handler.handle",
                action_fn="unknown_handler",
                params={"text": text, "intent": intent_name},
                raw_input=text,
                confidence=confidence,
                intent_name=intent_name,
            )
        else:
            result = action_fn(slots)
            result.raw_input = text
            result.confidence = confidence
            result.intent_name = intent_name

        required = self._intent_required_slots.get(intent_name, [])
        missing = [s for s in required if s not in result.params
                    or result.params[s] is None]
        if missing:
            result.requires_confirm = True
            result.params["_missing_slots"] = missing
            logger.debug("指令 %s 缺少槽位: %s", intent_name, missing)

        self._history.append(result)
        if len(self._history) > 100:
            self._history.pop(0)

        return result

    def parse_with_distribution(self, text: str,
                                 intent_dist: np.ndarray,
                                 intent_names: List[str]
                                 ) -> ExecutableInstruction:
        """从意图分布中解析指令

        Args:
            text: 用户输入文本
            intent_dist: [num_intents] 意图概率分布
            intent_names: 意图类别名称列表
        """
        intent_id = int(np.argmax(intent_dist))
        confidence = float(np.max(intent_dist))
        intent_name = intent_names[intent_id]
        return self.parse(text, intent_name, confidence)

    def refine_on_failure(self, prev_instruction: ExecutableInstruction,
                           user_feedback: str = ""
                           ) -> ExecutableInstruction:
        """反思机制: 执行失败后根据反馈重新解析"""
        original_text = prev_instruction.raw_input
        lower_feedback = user_feedback.lower() if user_feedback else ""

        if "不是" in lower_feedback or "不对" in lower_feedback or "no" in lower_feedback:
            prev_instruction.confidence *= 0.3
            logger.info("反思: 用户否定意图 '%s'，置信度降至 %.2f",
                         prev_instruction.intent_name, prev_instruction.confidence)

        if "再说" in lower_feedback or "重复" in lower_feedback or "repeat" in lower_feedback:
            return self.parse(original_text, prev_instruction.intent_name,
                               prev_instruction.confidence * 0.9)

        return prev_instruction

    def get_history(self, n: int = 10) -> List[ExecutableInstruction]:
        return self._history[-n:]


class IntentInstructionBridge(BaseModule):
    """意图→指令桥接器 — 连接意图识别与天工执行器

    将意图解析结果写入认知矩阵的意图层，
    触发插件管理器调用对应功能插件。
    """

    def __init__(self, parser: IntentParser = None):
        self.parser = parser or IntentParser()
        self._pending: List[ExecutableInstruction] = []
        self._confirmed: List[ExecutableInstruction] = []

    def process(self, text: str, intent_name: str,
                confidence: float = 0.5) -> ExecutableInstruction:
        instruction = self.parser.parse(text, intent_name, confidence)

        if instruction.requires_confirm and confidence < 0.75:
            self._pending.append(instruction)
        else:
            self._confirmed.append(instruction)

        return instruction

    def confirm_pending(self, index: int = -1) -> Optional[ExecutableInstruction]:
        if not self._pending:
            return None
        inst = self._pending.pop(index)
        inst.requires_confirm = False
        self._confirmed.append(inst)
        return inst

    def cancel_pending(self, index: int = -1) -> Optional[ExecutableInstruction]:
        if not self._pending:
            return None
        return self._pending.pop(index)

    def get_pending(self) -> List[ExecutableInstruction]:
        return list(self._pending)

    def get_last_confirmed(self) -> Optional[ExecutableInstruction]:
        return self._confirmed[-1] if self._confirmed else None

    def update_cognitive_matrix(self, cognitive_matrix: Any,
                                 instruction: ExecutableInstruction):
        """更新认知矩阵的意图层"""
        try:
            if hasattr(cognitive_matrix, "update_intent"):
                cognitive_matrix.update_intent(
                    instruction.intent_name,
                    instruction.confidence,
                    instruction.params,
                )
        except Exception as e:
            logger.debug("认知矩阵更新意图失败: %s", e)
