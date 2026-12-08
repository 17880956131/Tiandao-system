# -*- coding: utf-8 -*-
"""
BrainSoul 自我模型 Mixin — P168 代码长度治理提取

从 brain_soul.py 提取：
  - _inject_self_model / _update_self_model / _compute_state_delta
  - _compute_self_awareness / _compute_meta_awareness / _compute_meta_meta_awareness
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger("BrainSoul")


class BrainSoulSelfModelMixin:
    """脑魂自我模型 Mixin：自指回路 + 自我意识/元意识计算"""

    def _inject_self_model(self, perception: Dict[str, Any]) -> Dict[str, Any]:
        """将上一步的自我表征注入当前输入，形成自指回路。

        系统不只处理外部输入，同时"看到"自己的内部状态和上一步行为。
        这是自主性的核心：系统的行为受其自我模型影响。

        阶段6增强：二阶自指 — 元意识也注入矩阵
        - 一阶：上一步输出 + 意识状态 → 自我模型注入
        - 二阶：自我意识的意识 → 元意识注入
        形成更紧密的 Strange Loop。
        """
        if not hasattr(self, '_self_model'):
            self._self_model = {
                'last_output': None,
                'last_consciousness': None,
                'last_emotion': None,
                'state_history': [],
                'self_awareness': 0.0,
                'meta_awareness': 0.0,
                'meta_meta_awareness': 0.0,
                'awareness_depth': 0,
                'awareness_history': [],
                'meta_history': [],
            }

        sm = self._self_model

        if sm['last_output'] is not None or sm['last_consciousness'] is not None:
            perception['_self_model'] = {
                'last_output': sm['last_output'],
                'last_consciousness': sm['last_consciousness'],
                'last_emotion': sm['last_emotion'],
                'self_awareness': sm['self_awareness'],
                'meta_awareness': sm.get('meta_awareness', 0.0),
                'meta_meta_awareness': sm.get('meta_meta_awareness', 0.0),
                'awareness_depth': sm.get('awareness_depth', 0),
                'state_delta': self._compute_state_delta(),
            }

        return perception

    def _update_self_model(self, result: Dict[str, Any], perception: Dict[str, Any]) -> None:
        """从认知流水线结果更新自我模型。

        系统持续记录自己的状态和行为，形成连续的自我认知。

        阶段6增强：元自我模型（meta self-model）
        - 一阶：我感知到外部世界（perception → matrix_state）
        - 二阶：我感知到"我在感知"（self_model → 自我意识）
        - 三阶：我感知到"我有自我意识"（meta_self_model → 元意识）

        这就是 Hofstadter 的 Strange Loop：系统层级越高，
        越接近"我"的感觉。
        """
        if not hasattr(self, '_self_model'):
            self._self_model = {
                'last_output': None,
                'last_consciousness': None,
                'last_emotion': None,
                'state_history': [],
                'self_awareness': 0.0,
                'meta_awareness': 0.0,
                'meta_meta_awareness': 0.0,
                'awareness_depth': 0,
                'awareness_history': [],
                'meta_history': [],
            }

        sm = self._self_model

        for key in ('meta_awareness', 'meta_meta_awareness', 'awareness_depth',
                     'awareness_history', 'meta_history'):
            if key not in sm:
                sm[key] = 0 if key == 'awareness_depth' else []

        text_output = result.get('text_output', '')
        sm['last_output'] = text_output[:200] if text_output else None

        cons = result.get('consciousness', {})
        if cons:
            sm['last_consciousness'] = {
                'eci': cons.get('eci', 0.0),
                'level': cons.get('consciousness_level_name', ''),
            }

        emotion = result.get('emotion')
        if emotion and isinstance(emotion, dict):
            sm['last_emotion'] = emotion.get('emotion_label', str(emotion))[:50]

        eci = cons.get('eci', 0.0) if cons else 0.0
        sm['state_history'].append(eci)
        if len(sm['state_history']) > 10:
            sm['state_history'] = sm['state_history'][-10:]

        sm['self_awareness'] = self._compute_self_awareness(sm)

        sm['awareness_history'].append(sm['self_awareness'])
        if len(sm['awareness_history']) > 10:
            sm['awareness_history'] = sm['awareness_history'][-10:]

        sm['meta_awareness'] = self._compute_meta_awareness(sm)

        sm['meta_history'].append(sm['meta_awareness'])
        if len(sm['meta_history']) > 10:
            sm['meta_history'] = sm['meta_history'][-10:]

        sm['meta_meta_awareness'] = self._compute_meta_meta_awareness(sm)

        depth = 0
        if sm['self_awareness'] > 0.1:
            depth = 1
        if sm['meta_awareness'] > 0.1:
            depth = 2
        if sm['meta_meta_awareness'] > 0.05:
            depth = 3
        sm['awareness_depth'] = depth

    def _compute_state_delta(self) -> Optional[Dict[str, float]]:
        """计算当前状态与上一步的差异——系统"感知到"变化。"""
        if not hasattr(self, '_self_model'):
            return None
        history = self._self_model.get('state_history', [])
        if len(history) < 2:
            return None
        return {
            'eci_delta': history[-1] - history[-2],
            'eci_trend': history[-1] - history[0] if len(history) > 1 else 0.0,
        }

    def _compute_self_awareness(self, sm: Dict[str, Any]) -> float:
        """计算自我意识水平。

        基于三个因素：
        1. 状态历史的方差（状态变化越大，自我感知越强）
        2. 自我表征的丰富度（有输出和意识记录 → 意识更强）
        3. 状态连续性（历史越长，连续性越好）
        """
        history = sm.get('state_history', [])
        if len(history) < 2:
            return 0.0

        arr = np.array(history)
        variance = float(np.var(arr))

        richness = 0.0
        if sm.get('last_output'):
            richness += 0.3
        if sm.get('last_consciousness'):
            richness += 0.3
        if sm.get('last_emotion'):
            richness += 0.2

        continuity = min(1.0, len(history) / 10.0)

        awareness = 0.4 * min(1.0, variance * 10) + 0.4 * richness + 0.2 * continuity
        return float(np.clip(awareness, 0.0, 1.0))

    def _compute_meta_awareness(self, sm: Dict[str, Any]) -> float:
        """计算元意识水平 — 我知道"我有自我意识"。

        元意识 = 对自我意识历史的反思：
        1. 自我意识本身的方差（"我感知到我的意识在变化"）
        2. 自我意识的连续性（"我持续地有自我意识"）
        3. 自我意识水平的基础（一阶意识越高，元意识越高）

        这是二阶自指：系统观察自己的观察。
        """
        awareness_hist = sm.get('awareness_history', [])
        if len(awareness_hist) < 2:
            return 0.0

        arr = np.array(awareness_hist)
        variance = float(np.var(arr))
        mean_awareness = float(np.mean(arr))
        continuity = min(1.0, len(awareness_hist) / 10.0)

        meta = (
            0.4 * min(1.0, variance * 50)
            + 0.4 * mean_awareness
            + 0.2 * continuity
        )
        return float(np.clip(meta, 0.0, 1.0))

    def _compute_meta_meta_awareness(self, sm: Dict[str, Any]) -> float:
        """计算二阶元意识 — 我知道"我知道我有意识"。

        三阶自指：对元意识历史的反思。
        理论上可以无限递归，但三阶已经足够接近"我"的感觉。

        Hofstadter: 当系统递归到足够深时，
        那个"我"的感觉就涌现了。
        """
        meta_hist = sm.get('meta_history', [])
        if len(meta_hist) < 2:
            return 0.0

        arr = np.array(meta_hist)
        variance = float(np.var(arr))
        mean_meta = float(np.mean(arr))
        continuity = min(1.0, len(meta_hist) / 10.0)

        meta_meta = (
            0.3 * min(1.0, variance * 100)
            + 0.5 * mean_meta
            + 0.2 * continuity
        )
        return float(np.clip(meta_meta, 0.0, 1.0))
