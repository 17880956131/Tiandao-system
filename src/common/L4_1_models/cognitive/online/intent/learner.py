# -*- coding: utf-8 -*-
"""在线意图学习器 — 澄清反馈驱动I头权重微调 + 用户画像积累

核心功能:
  1. Hebbian微调 — 用户确认意图 → 强化对应意图向量 (正反馈),
     用户否定 → 衰减对应意图向量 (负反馈)
  2. 用户画像积累 — 记录用户表达习惯: 常用意图、省略模式、偏好澄清类型,
     用于自适应调节澄清阈值和置信度基线
  3. 自适应澄清阈值 — 对"老用户"(已积累足够交互)降低澄清阈值,
     对新用户保持保守
  4. 直观反馈: 用户说"对"/"确认"→正反馈, "不是"/"不对"→负反馈

学习公式:
  正反馈: I_vec[intent] += lr * (user_dist - I_vec[intent])
  负反馈: I_vec[wrong_intent] -= lr * I_vec[wrong_intent] * error_scale

用户画像结构:
  {
    user_id: str,
    total_interactions: int,
    intent_frequencies: { intent_name: count },
    average_confidence: float,
    clarification_accepted: int,
    clarification_rejected: int,
    preferred_intent_order: [intent_name, ...],
    slot_omission_patterns: { intent_name: [missing_slot, ...] },
    adapted_threshold: float,         # 个性化的澄清阈值
    last_active: timestamp,
  }

与认知矩阵联动:
  - 学习结果写入 self._wrapper.intent_matrix 的权重
  - 用户画像影响 should_trigger_clarification 的阈值
  - 学习历史持久化到 weights/plugins/intent_profile.npz

用法:
  learner = OnlineIntentLearner(wrapper, trace_tracker)
  learner.learn_from_feedback("device_control", confirmed=True)
  learner.learn_from_negation("query_time")
  profile = learner.get_user_profile()
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR

logger = logging.getLogger("IntentLearner")

PROFILE_FILE = str(WEIGHTS_DIR / "plugins" / "intent_profile.npz")


@dataclass
class UserIntentProfile:
    user_id: str = "default"
    total_interactions: int = 0
    intent_frequencies: Dict[str, int] = field(default_factory=dict)
    clarification_accepted: int = 0
    clarification_rejected: int = 0
    slot_omissions: Dict[str, List[str]] = field(default_factory=dict)
    adapted_confidence_threshold: float = 0.40
    adapted_fuzzy_threshold: float = 0.60
    avg_confidence_history: List[float] = field(default_factory=list)
    last_active: float = 0.0
    created_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "total": self.total_interactions,
            "frequencies": self.intent_frequencies,
            "clarify_ok": self.clarification_accepted,
            "clarify_ng": self.clarification_rejected,
            "omissions": self.slot_omissions,
            "adapted_thresh": self.adapted_confidence_threshold,
            "fuzzy_thresh": self.adapted_fuzzy_threshold,
            "avg_conf_history": self.avg_confidence_history[-20:],
        }


class OnlineIntentLearner(BaseModule):
    """在线意图学习器

    两阶段学习:
      即时反馈 → Hebbian微调意图向量 (即时生效)
      累计反馈 → 用户画像阈值自适应 (达到N次交互后触发)
    """

    def __init__(self,
                 wrapper: Any = None,
                 trace_tracker: Any = None,
                 clarification_engine: Any = None,
                 user_id: str = "default",
                 learning_rate: float = 0.03,
                 profile_update_interval: int = 10):
        self._wrapper = wrapper
        self._trace = trace_tracker
        self._clarification = clarification_engine

        self.user_id = user_id
        self.lr = learning_rate
        self.lr_decay = 0.95
        self.profile_update_interval = profile_update_interval

        self._profile = UserIntentProfile(user_id=user_id)
        self._profile.created_at = time.time()

        self._batch_feedback: List[Tuple[str, float]] = []
        self._step = 0
        self._loaded_from_disk = False
        self.name = self.__class__.__name__

    def learn_from_confirmation(self, confirmed_intent: str,
                                 confidence: float = 0.0,
                                 params: Dict[str, Any] = None):
        """正面反馈: 用户确认了某个意图

        Hebbian: 强化该意图向量
        公式: W[intent] += lr * (target - W[intent])
        """
        self._step += 1
        self._profile.total_interactions += 1
        self._profile.intent_frequencies[confirmed_intent] = (
            self._profile.intent_frequencies.get(confirmed_intent, 0) + 1)
        self._profile.clarification_accepted += 1

        if self._wrapper is not None:
            try:
                target_dist = np.zeros(
                    self._wrapper.intent_matrix.num_intents, dtype=np.float32)
                if confirmed_intent in self._wrapper.intent_matrix.categories:
                    idx = self._wrapper.intent_matrix.categories.index(
                        confirmed_intent)
                    target_dist[idx] = 1.0

                current_vec = self._wrapper.intent_matrix.get_by_name(
                    confirmed_intent)
                target_vec = self._wrapper.intent_matrix.compose_context(
                    target_dist)
                delta = target_vec - current_vec
                self._wrapper.intent_matrix.update_vector(
                    self._wrapper.intent_matrix.categories.index(
                        confirmed_intent),
                    delta * self.lr, lr=1.0)

                logger.debug("在线学习(确认): %s, lr=%.4f",
                              confirmed_intent, self.lr)
            except Exception as e:
                logger.debug("学习微调失败: %s", e)

        self._batch_feedback.append((confirmed_intent, 1.0))
        self._maybe_update_profile()

    def learn_from_negation(self, wrong_intent: str):
        """负面反馈: 用户否定了某个意图

        衰减该意图向量, 降低未来误判概率。
        """
        self._step += 1
        self._profile.total_interactions += 1
        self._profile.clarification_rejected += 1

        if self._wrapper is not None and wrong_intent in \
            self._wrapper.intent_matrix.categories:
            try:
                current_vec = self._wrapper.intent_matrix.get_by_name(
                    wrong_intent)
                delta = -current_vec * (self.lr * 2.0)
                self._wrapper.intent_matrix.update_vector(
                    self._wrapper.intent_matrix.categories.index(wrong_intent),
                    delta, lr=0.5)

                logger.debug("在线学习(否定): %s, lr=%.4f",
                              wrong_intent, self.lr)
            except Exception as e:
                logger.debug("衰减失败: %s", e)

        self._batch_feedback.append((wrong_intent, -0.3))
        self._maybe_update_profile()

    def learn_with_reward(self, intent_name: str,
                           reward: float,
                           params: Dict[str, Any] = None):
        """带奖励信号的学习 (通用接口)

        reward > 0 → 正面 (类似确认)
        reward < 0 → 负面 (类似否定)
        reward = 0 → 中性 (不更新)
        """
        if reward > 0.05:
            self.learn_from_confirmation(intent_name, reward, params)
        elif reward < -0.05:
            self.learn_from_negation(intent_name)

    def record_omission(self, intent_name: str, missing_slots: List[str]):
        """记录用户省略模式"""
        if intent_name not in self._profile.slot_omissions:
            self._profile.slot_omissions[intent_name] = []
        for slot in missing_slots:
            if slot not in self._profile.slot_omissions[intent_name]:
                self._profile.slot_omissions[intent_name].append(slot)

    def record_confidence(self, confidence: float):
        self._profile.avg_confidence_history.append(confidence)
        if len(self._profile.avg_confidence_history) > 100:
            self._profile.avg_confidence_history.pop(0)

    def _maybe_update_profile(self):
        """周期性地根据累计数据更新用户画像阈值"""
        if len(self._batch_feedback) < self.profile_update_interval:
            return

        positive_ratio = sum(1 for _, r in self._batch_feedback if r > 0
                              ) / max(len(self._batch_feedback), 1)

        freq = self._profile.intent_frequencies
        if freq:
            total = sum(freq.values())
            top_freq = max(freq.values()) / max(total, 1)
        else:
            total = 0
            top_freq = 0.0

        interactions = self._profile.total_interactions
        base_thresh = 0.40
        interaction_bonus = min(0.15, max(0, (interactions - 5) * 0.005))
        frequency_bonus = min(0.10, top_freq * 0.15)
        positive_bonus = min(0.08, positive_ratio * 0.10)

        new_threshold = max(0.20, base_thresh - interaction_bonus
                             - frequency_bonus - positive_bonus)
        self._profile.adapted_confidence_threshold = round(new_threshold, 4)

        new_fuzzy = max(0.35, 0.60 - interaction_bonus * 1.5)
        self._profile.adapted_fuzzy_threshold = round(new_fuzzy, 4)

        self._batch_feedback.clear()
        self._profile.last_active = time.time()
        self.lr = max(0.005, self.lr * self.lr_decay)

        logger.debug("用户画像更新: thresh=%.3f fuzzy=%.3f lr=%.4f",
                      new_threshold, new_fuzzy, self.lr)

    def get_user_profile(self) -> UserIntentProfile:
        return self._profile

    def get_adapted_threshold(self) -> float:
        """获取适应用户的澄清阈值"""
        return self._profile.adapted_confidence_threshold

    def get_adapted_fuzzy_threshold(self) -> float:
        return self._profile.adapted_fuzzy_threshold

    def get_frequent_intents(self, top_k: int = 5) -> List[Tuple[str, int]]:
        freq = self._profile.intent_frequencies
        return sorted(freq.items(), key=lambda x: -x[1])[:top_k]

    def get_omission_pattern(self, intent_name: str) -> List[str]:
        return self._profile.slot_omissions.get(intent_name, [])

    def get_avg_confidence(self) -> float:
        history = self._profile.avg_confidence_history
        return float(np.mean(history)) if history else 0.0

    def should_skip_clarification(self, intent_name: str,
                                   confidence: float) -> bool:
        """判断是否可跳过澄清 (对老用户降低门槛)"""
        threshold = self.get_adapted_threshold()
        is_top = intent_name in dict(self.get_frequent_intents(3))
        if is_top and confidence > threshold * 0.75:
            return True
        return confidence > threshold * 1.3

    def get_known_omissions(self, intent_name: str) -> List[str]:
        """获取某意图已知的用户常用省略槽位"""
        return self._profile.slot_omissions.get(intent_name, [])

    def get_stats(self) -> Dict[str, Any]:
        return {
            "step": self._step,
            **self._profile.to_dict(),
            "lr": round(self.lr, 5),
            "batch_size": len(self._batch_feedback),
        }

    def save(self, path: str = None):
        target = path or PROFILE_FILE
        os.makedirs(os.path.dirname(target), exist_ok=True)
        profile_dict = self._profile.to_dict()
        np.savez_compressed(
            target,
            user_id=self.user_id,
            total=np.int32(self._profile.total_interactions),
            clarify_ok=np.int32(self._profile.clarification_accepted),
            clarify_ng=np.int32(self._profile.clarification_rejected),
            adapted_thresh=np.float32(self._profile.adapted_confidence_threshold),
            fuzzy_thresh=np.float32(self._profile.adapted_fuzzy_threshold),
            step=np.int32(self._step),
            allow_pickle=True,
        )

    @classmethod
    def load(cls, path: str = None, wrapper: Any = None,
              trace: Any = None, clarification: Any = None,
              user_id: str = "default") -> OnlineIntentLearner:
        target = path or PROFILE_FILE
        if not os.path.exists(target):
            return cls(wrapper, trace, clarification, user_id)

        data = np.load(target, allow_pickle=True)
        inst = cls(wrapper, trace, clarification,
                    user_id=str(data.get("user_id", user_id)))
        inst._profile.total_interactions = int(data.get("total", 0))
        inst._profile.clarification_accepted = int(data.get("clarify_ok", 0))
        inst._profile.clarification_rejected = int(data.get("clarify_ng", 0))
        inst._profile.adapted_confidence_threshold = float(
            data.get("adapted_thresh", 0.40))
        inst._profile.adapted_fuzzy_threshold = float(
            data.get("fuzzy_thresh", 0.60))
        inst._step = int(data.get("step", 0))
        inst._loaded_from_disk = True
        logger.info("加载用户画像: %s (interactions=%d)",
                     inst.user_id, inst._profile.total_interactions)
        return inst

    def reset(self):
        self._profile = UserIntentProfile(user_id=self.user_id)
        self._batch_feedback.clear()
        self._step = 0
        self.lr = 0.03
