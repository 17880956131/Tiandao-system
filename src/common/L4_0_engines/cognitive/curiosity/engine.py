# -*- coding: utf-8 -*-
"""
好奇心引擎 CuriosityEngine v1.0

核心思想: 系统的"兴趣"来源于感知信号的**变化和新颖性**

算法:
  1. 维持一个感知历史缓冲区 (percept_history)
  2. 计算当前感知与历史的 KL 散度 = 新颖性 (novelty)
  3. 新颖性 → 好奇心权重 → 驱动'好奇''探索''发现'等概念
  4. 熵变化检测: 熵显著上升 → '发现''新''学习'概念激活

输出的概念权重直接注入到 Hilbert 空间的 combined_concepts
"""

import sys
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognitive.curiosity_types import CuriosityState
import logging
_logger = logging.getLogger(__name__)


class CuriosityEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。)
    启发式新颖度度量（CuriosityEngine）: 从感知信号的时间变化中生成"兴趣"概念权重。

    [B线查重 2026-11-09 正名] 本类是**机械/启发式实现**：novelty 由人工系数
    （diff_sum*5、EMA 0.7/0.3、阈值 0.15、概念权重 0.7/0.6/0.5...）算出，
    无可训练参数，不是权重化内驱奖励。它在训练路径中活着
    （unified_phase_patch.py:242 硬 import 懒建单例 → build_concepts_from_perception
    → compute() → exploration_drive）。权重化预测误差实现在
    learning_tree/curiosity_engine.py（注册键 curiosity_engine_trainable，当前未接线）。

    设计原则:
      - 变化大 → 好奇心强 → '好奇''探索''发现''新'概念权重高
      - 熵上升 → 系统在学习/理解中 → '学习''发现''知识'权重高
      - 静止/无变化 → 好奇心低 → '静''熟悉'权重高
    """

    def __init__(self, history_size: int = 20, name: str = None):
        self.name = name or self.__class__.__name__
        self._initialized = False
        self._is_shutdown = False
        self.history_size = history_size
        self._percept_history: List[Dict[str, float]] = []
        self._entropy_history: List[float] = []
        self._avg_concept_magnitude = 0.0
        self._novelty_ema = 0.0  # 指数移动平均

        # 阈值
        self.novelty_threshold = 0.15
        self.entropy_change_threshold = 0.3

        # 统计
        self.novelty_count = 0
        self.total_steps = 0

        # [P410] 感知→概念字典构建器状态（配置驱动，阈值见 configure_concept_builder）
        # _prev_frames：跨步保存上一帧（按模态），用于帧间差分=运动/变化检测
        self._prev_frames: Dict[str, np.ndarray] = {}
        self._cb: Dict[str, Any] = {
            "enabled": True,
            "bright_threshold": 150.0,   # 0-255 亮度 ≥ 此值 → '亮'
            "dark_threshold": 80.0,      # 0-255 亮度 ≤ 此值 → '暗'
            "loud_threshold": 0.15,      # 音频 RMS ≥ 此值 → '响'
            "quiet_threshold": 0.03,     # 音频 RMS ≤ 此值 → '静'
            "motion_gate": 0.05,         # 归一化帧间差分 ≥ 此值 → '运动'/'变化'
        }
        self._perceptual_entropy: float = 0.5  # 最近一次感知熵（供 compute 的 current_entropy）

    # ── [P410] 概念构建器配置（配置驱动，禁止硬编码阈值） ──
    def configure_concept_builder(self, cfg: Optional[Dict[str, Any]]) -> None:
        """从 unified_training_merged.yaml curiosity.concept_builder 段读阈值（P363）。"""
        if not isinstance(cfg, dict):
            return
        self._cb["enabled"] = bool(cfg.get("enabled", self._cb["enabled"]))
        for k in ("bright_threshold", "dark_threshold", "loud_threshold",
                  "quiet_threshold", "motion_gate"):
            if k in cfg:
                try:
                    self._cb[k] = float(cfg[k])
                except (TypeError, ValueError) as e:
                    _logger.warning("configure_concept_builder 执行失败: %s", e)

    # ── [P410] 感知批次 → 概念字典 ───────────────────────────
    def build_concepts_from_perception(self, batch: Dict[str, Any]) -> Optional[Dict[str, float]]:
        """把真实感知批次（vision/audio/touch numpy 数组）转成 CuriosityEngine 可消费的
        概念字典 {亮/暗/颜色/运动/响/静/变化/触碰...}，对齐 generate_curiosity_concepts
        的感知概念域。

        输入：RealtimeTrainingData.perception_batch() 返回的 dict（键 vision/audio/touch），
              或 {"vision": sensory_vector} 回退。
        输出：概念字典（权重 0~1）；感知完全不可用（全 None/空）→ None（L8 降级空字典语义）。

        同时把感知 Shannon 熵写入 self._perceptual_entropy，供 compute(current_entropy) 使用，
        替代原来硬编码的 0.5 熵值。
        """
        if not self._cb.get("enabled", True) or not isinstance(batch, dict):
            return None
        vision = batch.get("vision")
        audio = batch.get("audio")
        touch = batch.get("touch")
        if vision is None and audio is None and touch is None:
            return None

        cb = self._cb
        concepts: Dict[str, float] = {}
        entropies: List[float] = []

        # ── 视觉：亮度 / 颜色方差 / 运动(帧间差分) ──
        if vision is not None:
            v = np.asarray(vision, dtype=np.float32)
            vmax = float(np.nanmax(np.abs(v.reshape(-1)))) if v.size else 0.0
            img_scale = 255.0 if vmax > 1.5 else 1.0   # 图像0-255 vs 向量0~1
            lum = float(v.mean()) / img_scale
            cvar = float(v.std()) / img_scale
            bt = cb["bright_threshold"] / 255.0
            dt = cb["dark_threshold"] / 255.0
            if lum >= bt:
                concepts["亮"] = round(lum, 3)
            elif lum <= dt:
                concepts["暗"] = round(float(np.clip(1.0 - lum, 0, 1)), 3)
            else:
                concepts["中光"] = round(float(np.clip(1.0 - abs(lum - 0.5) * 2, 0, 1)), 3)
            if cvar > 0.15:
                concepts["颜色"] = round(cvar, 3)
            entropies.append(self._shannon_entropy(v))
            m = self._motion_score("vision", v)
            if m is not None and m >= cb["motion_gate"]:
                concepts["运动"] = round(m, 3)
                concepts["变化"] = round(m, 3)

        # ── 音频：RMS 能量 → 响/静；波形差分 → 变化 ──
        if audio is not None:
            a = np.asarray(audio, dtype=np.float32).reshape(-1)
            rms = float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0
            if rms >= cb["loud_threshold"]:
                concepts["响"] = round(float(np.clip(rms / 0.5, 0, 1)), 3)
            elif rms <= cb["quiet_threshold"]:
                concepts["静"] = round(
                    float(np.clip(1.0 - rms / max(cb["quiet_threshold"], 1e-6), 0, 1)), 3)
            entropies.append(self._shannon_entropy(a))
            ma = self._motion_score("audio", a)
            if ma is not None and ma >= cb["motion_gate"]:
                concepts["变化"] = max(concepts.get("变化", 0.0), round(ma, 3))

        # ── 触觉：压力均值 → 触碰 ──
        if touch is not None:
            t = np.asarray(touch, dtype=np.float32).reshape(-1)
            press = float(np.mean(t)) if t.size else 0.0
            if press > 0.2:
                concepts["触碰"] = round(float(np.clip(press, 0, 1)), 3)

        if not concepts:
            return None
        self._perceptual_entropy = float(np.mean(entropies)) if entropies else 0.5
        return concepts

    def _motion_score(self, modal: str, frame: np.ndarray) -> Optional[float]:
        """帧间差分（L1 归一化）。首帧/形状不一致 → None（不算运动）。"""
        flat = frame.reshape(-1).astype(np.float32)
        prev = self._prev_frames.get(modal)
        self._prev_frames[modal] = flat.copy()
        if prev is None or prev.shape != flat.shape:
            return None
        scale = 255.0 if float(np.nanmax(np.abs(flat))) > 1.5 else 1.0
        return float(np.mean(np.abs(flat - prev))) / scale

    @staticmethod
    def _shannon_entropy(arr: np.ndarray) -> float:
        """数组分布的 Shannon 熵（nats，16 bin）。空数组 → 0.5。"""
        flat = np.asarray(arr, dtype=np.float32).reshape(-1)
        if flat.size == 0:
            return 0.5
        hist, _ = np.histogram(flat, bins=16)
        p = hist.astype(np.float64) / max(int(hist.sum()), 1)
        p = p[p > 0]
        return float(-(p * np.log(p + 1e-12)).sum())

    # ── 核心: 计算好奇心状态 ──────────────────────────────────
    def compute(self, current_concepts: Dict[str, float],
                current_entropy: float) -> CuriosityState:
        """
        基于当前感知 + 历史, 计算好奇心状态

        步骤:
          1. 概念集差异 → 新颖性 (KL divergence 简化版)
          2. 熵变化趋势 → 系统是否在理解/学习
          3. 综合 → 探索驱动力
        """
        self.total_steps += 1

        # 1. 新颖性: 当前概念 vs 历史概念的平均差异
        if self._percept_history:
            # 合并历史为平均概念分布
            avg_concepts: Dict[str, float] = {}
            for hist in self._percept_history:
                for k, v in hist.items():
                    avg_concepts[k] = avg_concepts.get(k, 0) + v
            n = len(self._percept_history)
            avg_concepts = {k: v/n for k, v in avg_concepts.items()}

            # 计算当前与历史的差异 (简化版 JS-divergence)
            all_keys = set(current_concepts.keys()) | set(avg_concepts.keys())
            diff_sum = 0.0
            for k in all_keys:
                c = current_concepts.get(k, 0)
                a = avg_concepts.get(k, 0)
                diff_sum += abs(c - a)
            novelty = min(1.0, diff_sum / max(len(all_keys), 1) * 5)
        else:
            novelty = 0.3  # 首次感知 → 中等新颖性

        # 指数移动平均
        self._novelty_ema = 0.7 * self._novelty_ema + 0.3 * novelty

        # 2. 熵变化趋势
        if self._entropy_history:
            avg_entropy = sum(self._entropy_history) / len(self._entropy_history)
            entropy_trend = (current_entropy - avg_entropy) / max(avg_entropy, 0.1)
        else:
            entropy_trend = 0.0

        # 3. 探索驱动力 = 新颖性 + 熵上升
        exploration = (self._novelty_ema + max(0, entropy_trend) * 0.5) / 1.5
        exploration = min(1.0, exploration)

        # 4. 注意力集中度 = 当前概念集中在少数几个上的程度
        if current_concepts:
            vals = sorted(current_concepts.values(), reverse=True)
            top3_sum = sum(vals[:3])
            attention = top3_sum / max(sum(vals), 0.001)
        else:
            attention = 0.0

        # 更新历史
        self._percept_history.append(dict(current_concepts))
        if len(self._percept_history) > self.history_size:
            self._percept_history.pop(0)

        self._entropy_history.append(current_entropy)
        if len(self._entropy_history) > self.history_size:
            self._entropy_history.pop(0)

        if self._novelty_ema > self.novelty_threshold:
            self.novelty_count += 1

        return CuriosityState(
            novelty_score=novelty,
            entropy_trend=entropy_trend,
            exploration_drive=exploration,
            attention_focus=attention,
            history_size=len(self._percept_history),
        )

    # ── 生成好奇心驱动的概念权重 ────────────────────────────────
    def generate_curiosity_concepts(self, state: CuriosityState) -> Dict[str, float]:
        """
        根据好奇心状态生成概念权重, 注入 Hilbert 空间

        输出的是**元感知概念**: '好奇''探索''发现''新''注意''学习''未知'
        这些是系统对自身感知状态的"内省"概念
        """
        concepts = {}

        # 新颖性 → '新''发现''好奇''未知'
        if state.novelty_score > self.novelty_threshold:
            concepts['新'] = state.novelty_score * 0.7
            concepts['发现'] = state.novelty_score * 0.6
            concepts['好奇'] = state.novelty_score * 0.5
            concepts['未知'] = state.novelty_score * 0.4
            concepts['变化'] = state.novelty_score * 0.5

        # 探索驱动力 → '探索''好奇''注意'
        if state.exploration_drive > 0.2:
            concepts['探索'] = concepts.get('探索', 0) + state.exploration_drive * 0.8
            concepts['好奇'] = concepts.get('好奇', 0) + state.exploration_drive * 0.6
            concepts['注意'] = concepts.get('注意', 0) + state.exploration_drive * 0.5

        # 熵上升 → '学习''理解''知识' (系统正在"学习"新事物)
        if state.entropy_trend > self.entropy_change_threshold:
            concepts['学习'] = state.entropy_trend * 0.5
            concepts['理解'] = state.entropy_trend * 0.4
            concepts['知识'] = state.entropy_trend * 0.3

        # 注意力高度集中 → '专注''发现'
        if state.attention_focus > 0.7 and state.novelty_score > 0.1:
            concepts['专注'] = state.attention_focus * state.novelty_score * 0.4
            concepts['发现'] = concepts.get('发现', 0) + state.attention_focus * 0.3

        return concepts

    # ── 报告 ─────────────────────────────────────────────────
    def report(self) -> str:
        """返回好奇心引擎的运行统计"""
        if self.total_steps == 0:
            return '好奇心引擎: 未运行'

        novelty_freq = self.novelty_count / self.total_steps
        return (f'好奇心统计: 步数={self.total_steps}, '
                f'新颖率={novelty_freq:.2f}, '
                f'EMA={self._novelty_ema:.3f}')


__all__ = ['CuriosityEngine', 'CuriosityState']


if __name__ == '__main__':
    print('═' * 60)
    print('  CuriosityEngine 测试 — 好奇心驱动机制验证')
    print('═' * 60)

    engine = CuriosityEngine()

    # 模拟: 前3步静态 → 中间4步变化 → 后3步静态
    test_cases = [
        ({'暗': 0.4, '静止': 0.3}, 1.0, '静态: 暗光+静止'),
        ({'暗': 0.4, '静止': 0.3}, 1.0, '静态 (重复)'),
        ({'暗': 0.4, '静止': 0.3}, 1.0, '静态 (重复)'),
        ({'亮': 0.6, '运动': 0.5, '暖': 0.3}, 1.8, '变化: 灯亮了+运动!'),
        ({'亮': 0.55, '运动': 0.45, '颜色': 0.3}, 2.0, '持续变化'),
        ({'响': 0.6, '运动': 0.4, '变化': 0.5}, 2.2, '声音事件!'),
        ({'响': 0.5, '声音': 0.6, '节奏': 0.4}, 2.5, '持续声音'),
        ({'暗': 0.5, '静': 0.4, '静止': 0.3}, 1.3, '又静下来了'),
        ({'暗': 0.5, '静': 0.4}, 1.1, '熟悉的静止'),
        ({'暗': 0.5, '静': 0.4}, 1.0, '熟悉的静止'),
    ]

    for concepts, entropy, label in test_cases:
        state = engine.compute(concepts, entropy)
        curiosity = engine.generate_curiosity_concepts(state)
        top_cur = sorted(curiosity.items(), key=lambda x: -x[1])[:4]
        print(f'  [{label}]')
        print(f'      新颖性={state.novelty_score:.2f}, 探索驱动={state.exploration_drive:.2f}, '
              f'熵趋势={state.entropy_trend:+.2f}')
        if top_cur:
            print(f'      好奇概念: {top_cur}')
        else:
            print(f'      好奇概念: (无 — 环境熟悉)')

    print()
    print(f'  {engine.report()}')
    print('  测试完成 ✓')
