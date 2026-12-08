"""
原型波值收敛追踪器 + 认知状态驱动修饰语选择器

核心理念:
  - 同一对象多次感知 → 波值逐渐收敛到稳定原型 (具身认知)
  - 不同对象 → 各自形成独立原型
  - 认知状态(能量/熵/注意力) → 驱动修饰语选择 (状态调制语言)

与静态嵌入的本质区别:
  - 传统LLM: "苹果"一词永远映射到同一向量
  - 本系统: 第1次见苹果 → 第20次见苹果 → 波值从发散到收敛, 原型涌现
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from common.L2_0_tools.importer.dynamic import resolve, inject_locals, init

# [dynamic] from .cognitive_wave_monitor import CognitiveWaveState
inject_locals(globals(), "core.wave_monitor", "CognitiveWaveState")

logger = logging.getLogger(__name__)


@dataclass
class PrototypeState:
    """对象类别的原型收敛状态 — 由多次感知统计涌现"""

    object_label: str
    sample_count: int = 0
    running_mean: Optional[np.ndarray] = None
    running_m2: Optional[np.ndarray] = None
    convergence_rate: float = 0.0
    stability: float = 1.0
    last_mean_delta: float = float('inf')
    samples: List[CognitiveWaveState] = field(default_factory=list)
    evolution_history: List[Dict[str, Any]] = field(default_factory=list)
    first_seen: float = field(default_factory=time.time)

    @property
    def running_var(self) -> Optional[np.ndarray]:
        if self.running_m2 is None or self.sample_count < 2:
            return None
        return self.running_m2 / (self.sample_count - 1)

    @property
    def running_std(self) -> Optional[np.ndarray]:
        var = self.running_var
        if var is None:
            return None
        return np.sqrt(np.maximum(var, 0))

    @property
    def prototype_vector(self) -> Optional[np.ndarray]:
        return self.running_mean

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_label": self.object_label,
            "sample_count": self.sample_count,
            "prototype_mean": (
                self.running_mean.tolist()[:9]
                if self.running_mean is not None else None),
            "convergence_rate": round(self.convergence_rate, 6),
            "stability": round(self.stability, 6),
            "last_mean_delta": round(self.last_mean_delta, 6),
            "evolution_steps": len(self.evolution_history),
            "first_seen": self.first_seen,
        }


class L4PrototypeConvergenceTracker(BaseModule):
    """
    原型收敛追踪器 — 追踪同一对象多次感知的波值收敛全过程

    Welford在线算法: 无需存储全部历史即可维护精确的运行均值/方差
    收敛速率: 最近N步均值变化量 → 量化收敛速度

    用法:
      tracker = PrototypeConvergenceTracker()
      state = tracker.ingest(apple_wave_1)   # 第1次看到苹果
      state = tracker.ingest(apple_wave_2)   # 第2次看到苹果
      ...
      proto = tracker.get_prototype("苹果")   # 获取稳定原型
      curve = tracker.convergence_curve("苹果")  # 收敛曲线
    """

    DEFAULT_MAX_SAMPLES = 200
    DEFAULT_CONVERGENCE_WINDOW = 5
    STABILITY_THRESHOLD = 0.02

    def __init__(self,
                 max_samples_per_object: int = DEFAULT_MAX_SAMPLES,
                 convergence_window: int = DEFAULT_CONVERGENCE_WINDOW):
        self._max_samples = max_samples_per_object
        self._window = convergence_window
        self._prototypes: Dict[str, PrototypeState] = {}
        self._total_ingested = 0

    def ingest(self, actual: CognitiveWaveState) -> PrototypeState:
        """
        摄入一次感知的波值, 更新对应对象的原型统计。

        Args:
            actual: 一次感知的认知波值状态

        Returns:
            更新后的 PrototypeState
        """
        label = actual.object_label or "unknown"
        vec = actual.to_vector()
        self._total_ingested += 1

        if label not in self._prototypes:
            self._prototypes[label] = PrototypeState(object_label=label)

        proto = self._prototypes[label]
        n = proto.sample_count

        # Welford在线算法: 更新运行均值与M2
        if proto.running_mean is None:
            proto.running_mean = vec.copy()
            proto.running_m2 = np.zeros_like(vec)
        else:
            prev_mean = proto.running_mean.copy()
            delta = vec - proto.running_mean
            proto.running_mean = proto.running_mean + delta / (n + 1)
            delta2 = vec - proto.running_mean
            proto.running_m2 = proto.running_m2 + delta * delta2

            proto.last_mean_delta = float(
                np.linalg.norm(proto.running_mean - prev_mean))

        proto.sample_count = n + 1
        proto.samples.append(actual)
        if len(proto.samples) > self._max_samples:
            proto.samples = proto.samples[-self._max_samples:]

        # 收敛速率: 最近window步均值变化量平均
        proto.convergence_rate = self._compute_convergence(proto)

        # 稳定性: 1 / (1 + 平均方差)
        proto.stability = self._compute_stability(proto)

        # 记录进化快照 (每5步)
        if proto.sample_count % 5 == 0 or proto.sample_count <= 3:
            proto.evolution_history.append({
                "step": proto.sample_count,
                "mean_norm": float(np.linalg.norm(proto.running_mean)),
                "std_norm": (
                    float(np.linalg.norm(proto.running_std))
                    if proto.running_std is not None else 0.0),
                "convergence_rate": proto.convergence_rate,
                "stability": proto.stability,
                "timestamp": time.time(),
            })

        return proto

    def _compute_convergence(self, proto: PrototypeState) -> float:
        if proto.sample_count < 2:
            return 2.0
        history = proto.evolution_history
        if len(history) < 2:
            return proto.last_mean_delta
        recent = min(self._window, len(history))
        rates = []
        for i in range(1, recent):
            prev_m = history[-i-1].get("mean_norm", 0)
            curr_m = history[-i].get("mean_norm", 0)
            if prev_m > 0:
                rates.append(abs(curr_m - prev_m) / prev_m)
        if rates:
            return sum(rates) / len(rates)
        mean_norm = float(np.linalg.norm(proto.running_mean)) if proto.running_mean is not None else 1.0
        return proto.last_mean_delta / (mean_norm + 1e-8)

    def _compute_stability(self, proto: PrototypeState) -> float:
        if proto.running_std is None:
            return 1.0
        avg_std = float(np.mean(proto.running_std))
        return 1.0 / (1.0 + avg_std)

    def get_prototype(self, object_label: str) -> Optional[np.ndarray]:
        """获取某对象的当前原型波值向量 (运行均值)"""
        proto = self._prototypes.get(object_label)
        if proto is None or proto.running_mean is None:
            return None
        return proto.running_mean.copy()

    def get_prototype_state(self, object_label: str) -> Optional[PrototypeState]:
        """获取某对象的完整原型状态"""
        return self._prototypes.get(object_label)

    def convergence_curve(self, object_label: str) -> List[float]:
        """返回对象原型的收敛曲线 (各步的 running_mean 范数变化率)"""
        proto = self._prototypes.get(object_label)
        if proto is None or not proto.evolution_history:
            return []
        return [h["convergence_rate"] for h in proto.evolution_history]

    def evolution_curve(self, object_label: str) -> List[Dict[str, Any]]:
        """返回对象原型的完整进化曲线数据"""
        proto = self._prototypes.get(object_label)
        if proto is None:
            return []
        return [
            {"step": h["step"], "mean_norm": h["mean_norm"],
             "std_norm": h["std_norm"],
             "convergence_rate": h["convergence_rate"],
             "stability": h["stability"]}
            for h in proto.evolution_history
        ]

    def distance_to_prototype(self, actual: CognitiveWaveState) -> float:
        """计算一次感知的波值到其对应原型的欧氏距离"""
        label = actual.object_label or "unknown"
        proto_vec = self.get_prototype(label)
        if proto_vec is None:
            return float('inf')
        return float(np.linalg.norm(actual.to_vector() - proto_vec))

    def is_stable(self, object_label: str,
                  threshold: float = STABILITY_THRESHOLD) -> bool:
        """判断某对象的原型是否已稳定收敛"""
        proto = self._prototypes.get(object_label)
        if proto is None:
            return False
        return proto.convergence_rate < threshold and proto.sample_count >= 5

    def between_object_boundary(self, obj_a: str, obj_b: str) -> float:
        """计算两个对象原型之间的余弦距离 (概念边界)"""
        pa = self._prototypes.get(obj_a)
        pb = self._prototypes.get(obj_b)
        if pa is None or pb is None:
            return 1.0
        if pa.running_mean is None or pb.running_mean is None:
            return 1.0
        cos = np.dot(pa.running_mean, pb.running_mean) / (
            np.linalg.norm(pa.running_mean)
            * np.linalg.norm(pb.running_mean) + 1e-8)
        return 1.0 - float(cos)

    def fuzzy_match(self, actual: CognitiveWaveState,
                    top_k: int = 3) -> List[Tuple[str, float]]:
        """
        模糊匹配 — 将一个感知波值与所有已知原型比对。

        Returns:
            [(object_label, cosine_similarity), ...] 按相似度降序
        """
        vec = actual.to_vector()
        scores = []
        for label, proto in self._prototypes.items():
            if proto.running_mean is None:
                continue
            sim = np.dot(vec, proto.running_mean) / (
                np.linalg.norm(vec) * np.linalg.norm(proto.running_mean) + 1e-8)
            scores.append((label, float(sim)))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def export_report(self) -> Dict[str, Any]:
        """导出所有追踪对象的收敛报告"""
        objects = {}
        for label, proto in self._prototypes.items():
            objects[label] = proto.to_dict()
        return {
            "total_ingested": self._total_ingested,
            "total_objects": len(self._prototypes),
            "objects": objects,
            "timestamp": time.time(),
        }

    def list_objects(self) -> List[str]:
        """列出所有已追踪的对象标签"""
        return sorted(self._prototypes.keys())


# ══════════════════════════════════════════════════════════════════
# 认知状态驱动的修饰语选择器
# ══════════════════════════════════════════════════════════════════


@dataclass
class ModifierCandidate:
    """修饰语候选项 — 包含词、强度和触发条件"""
    word: str
    strength: float
    category: str

    def __repr__(self):
        return f"{self.word}({self.strength:.2f})"


class ModifierSelector(BaseModule):
    """
    认知状态驱动的修饰语选择器。

    核心: 根据当前认知波值(能量/熵/注意力)选择最贴切的修饰语。
    高能量 → 强烈/诱人/兴奋的形容
    低能量 → 普通/一般/平淡的形容
    高熵   → 多样/复杂/丰富的形容
    低熵   → 单一/简单/清晰的形容
    高注意 → 精确/详细/仔细的形容

    用法:
      selector = ModifierSelector()
      words = selector.select("苹果", {"energy": 0.85, "entropy": 0.2, "attention": 0.9})
      # → ["鲜红的", "诱人的"]
      desc = selector.describe("苹果", {"energy": 0.85, "entropy": 0.2, "attention": 0.9})
      # → "鲜红诱人的苹果"
    """

    # 修饰语词库 (按类别和状态区间组织)
    DEFAULT_MODIFIERS: Dict[str, Dict[str, List[Tuple[str, float]]]] = {
        "visual": {
            "high_energy": [
                ("鲜红的", 0.9), ("明亮的", 0.85), ("闪亮的", 0.8),
                ("艳丽的", 0.75), ("璀璨的", 0.7),
            ],
            "mid_energy": [
                ("红色的", 0.5), ("自然的", 0.45), ("均匀的", 0.4),
            ],
            "low_energy": [
                ("暗红的", 0.3), ("灰暗的", 0.25), ("暗淡的", 0.2),
                ("褪色的", 0.15),
            ],
        },
        "emotional": {
            "high_energy": [
                ("诱人的", 0.95), ("迷人的", 0.85), ("令人兴奋的", 0.8),
                ("美味的", 0.75), ("令人愉悦的", 0.7),
            ],
            "mid_energy": [
                ("可口的", 0.5), ("不错的", 0.45), ("普通的", 0.4),
            ],
            "low_energy": [
                ("平淡的", 0.3), ("无味的", 0.25), ("寡淡的", 0.2),
                ("乏味的", 0.15),
            ],
        },
        "precision": {
            "high_attention": [
                ("轮廓分明的", 0.9), ("细节清晰的", 0.85), ("纹理可见的", 0.8),
                ("精准的", 0.75),
            ],
            "mid_attention": [
                ("清晰的", 0.5), ("可辨的", 0.45),
            ],
            "low_attention": [
                ("模糊的", 0.3), ("朦胧的", 0.25), ("粗略的", 0.2),
                ("隐约的", 0.15),
            ],
        },
        "complexity": {
            "high_entropy": [
                ("多层次的", 0.9), ("丰富的", 0.85), ("复杂的", 0.8),
                ("多样的", 0.75),
            ],
            "mid_entropy": [
                ("均衡的", 0.5), ("适中的", 0.45),
            ],
            "low_entropy": [
                ("简洁的", 0.3), ("单一的", 0.25), ("纯净的", 0.2),
                ("极简的", 0.15),
            ],
        },
        "evaluative": {
            "high_energy_high_attention": [
                ("完美的", 0.95), ("极佳的", 0.9), ("卓越的", 0.85),
            ],
            "high_energy_low_attention": [
                ("冲动的", 0.7), ("热烈的", 0.65),
            ],
            "low_energy_high_attention": [
                ("冷静的", 0.6), ("谨慎的", 0.55),
            ],
            "low_energy_low_attention": [
                ("漠然的", 0.3), ("麻木的", 0.25),
            ],
        },
    }

    # 对象专属修饰语覆盖
    OBJECT_SPECIFIC: Dict[str, Dict[str, List[Tuple[str, float]]]] = {
        "苹果": {
            "visual": [
                ("青涩的", 0.4), ("熟透的", 0.85), ("红彤彤的", 0.9),
                ("带斑点的", 0.5),
            ],
            "emotional": [
                ("脆甜的", 0.9), ("多汁的", 0.85), ("酸甜的", 0.7),
                ("爽口的", 0.8),
            ],
        },
        "狗": {
            "emotional": [
                ("忠诚的", 0.9), ("活泼的", 0.85), ("温顺的", 0.7),
                ("机敏的", 0.8),
            ],
            "visual": [
                ("毛茸茸的", 0.85), ("矫健的", 0.75), ("灵巧的", 0.7),
            ],
        },
        "花": {
            "visual": [
                ("绽放的", 0.9), ("含苞的", 0.5), ("娇艳的", 0.8),
                ("芬芳的", 0.85),
            ],
            "emotional": [
                ("美丽的", 0.8), ("优雅的", 0.85), ("清新的", 0.7),
            ],
        },
    }

    def __init__(self):
        self._modifiers: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
        for cat, zones in self.DEFAULT_MODIFIERS.items():
            self._modifiers[cat] = {}
            for zone, words in zones.items():
                self._modifiers[cat][zone] = list(words)
        self._object_specific: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
        for obj, cats in self.OBJECT_SPECIFIC.items():
            self._object_specific[obj] = {}
            for cat, words in cats.items():
                self._object_specific[obj][cat] = list(words)

    def register_modifiers(self, category: str,
                           modifiers: Dict[str, List[Tuple[str, float]]]) -> None:
        """注册自定义修饰语类别"""
        if category not in self._modifiers:
            self._modifiers[category] = {}
        for zone, words in modifiers.items():
            self._modifiers[category][zone] = list(words)

    def register_object_modifiers(self, object_label: str,
                                  category: str,
                                  modifiers: List[Tuple[str, float]]) -> None:
        """注册对象专属修饰语"""
        if object_label not in self._object_specific:
            self._object_specific[object_label] = {}
        self._object_specific[object_label][category] = list(modifiers)

    def _energy_zone(self, energy: float) -> str:
        if energy > 0.7:
            return "high_energy"
        elif energy < 0.35:
            return "low_energy"
        return "mid_energy"

    def _attention_zone(self, attention: float) -> str:
        if attention > 0.7:
            return "high_attention"
        elif attention < 0.35:
            return "low_attention"
        return "mid_attention"

    def _entropy_zone(self, entropy: float) -> str:
        if entropy > 0.6:
            return "high_entropy"
        elif entropy < 0.3:
            return "low_entropy"
        return "mid_entropy"

    def _eval_zone(self, energy: float, attention: float) -> str:
        if energy > 0.6:
            zone = "high_energy_"
        else:
            zone = "low_energy_"
        if attention > 0.5:
            zone += "high_attention"
        else:
            zone += "low_attention"
        return zone

    def _collect_candidates(self, object_label: str,
                            cognitive_state: Dict[str, float],
                            ) -> List[ModifierCandidate]:
        energy = cognitive_state.get("energy", 0.5)
        entropy = cognitive_state.get("entropy", 0.3)
        attention = cognitive_state.get("attention", 0.5)

        candidates: List[ModifierCandidate] = []

        zones = {
            "visual": self._energy_zone(energy),
            "emotional": self._energy_zone(energy),
            "precision": self._attention_zone(attention),
            "complexity": self._entropy_zone(entropy),
            "evaluative": self._eval_zone(energy, attention),
        }

        for category, zone in zones.items():
            pool = self._modifiers.get(category, {}).get(zone, [])
            for word, base_strength in pool:
                adjusted = base_strength * self._category_modulation(
                    category, energy, entropy, attention)
                candidates.append(ModifierCandidate(
                    word=word, strength=adjusted, category=category))

        # 对象专属修饰语
        obj_mods = self._object_specific.get(object_label, {})
        for category, zone in zones.items():
            pool = obj_mods.get(category, [])
            for word, base_strength in pool:
                adjusted = base_strength * self._category_modulation(
                    category, energy, entropy, attention)
                candidates.append(ModifierCandidate(
                    word=word, strength=adjusted, category=category))

        return candidates

    def _category_modulation(self, category: str,
                             energy: float, entropy: float,
                             attention: float) -> float:
        mod = 1.0
        if category == "emotional":
            mod *= 0.6 + 0.8 * energy
        elif category == "precision":
            mod *= 0.4 + 1.2 * attention
        elif category == "complexity":
            mod *= 0.3 + 1.4 * entropy
        elif category == "evaluative":
            mod *= 0.5 + 0.5 * energy + 0.5 * attention
        return mod

    def select(self, object_label: str,
               cognitive_state: Dict[str, float],
               count: int = 2) -> List[str]:
        """
        根据认知状态选择最匹配的修饰语。

        Args:
            object_label: 对象名称
            cognitive_state: {"energy": 0.85, "entropy": 0.2, "attention": 0.9}
            count: 返回的修饰语数量

        Returns:
            修饰语单词列表 (按匹配强度降序)
        """
        candidates = self._collect_candidates(object_label, cognitive_state)
        candidates.sort(key=lambda c: c.strength, reverse=True)

        seen = set()
        result = []
        for c in candidates:
            if c.word not in seen:
                seen.add(c.word)
                result.append(c.word)
            if len(result) >= count:
                break
        return result

    def select_with_details(self, object_label: str,
                            cognitive_state: Dict[str, float],
                            count: int = 5
                            ) -> List[ModifierCandidate]:
        """返回详细修饰语信息 (包含强度和类别)"""
        candidates = self._collect_candidates(object_label, cognitive_state)
        candidates.sort(key=lambda c: c.strength, reverse=True)
        return candidates[:count]

    def describe(self, object_label: str,
                 cognitive_state: Dict[str, float],
                 modifier_count: int = 2) -> str:
        """
        生成认知状态调制的完整描述。

        Args:
            object_label: 对象名称
            cognitive_state: 认知状态字典
            modifier_count: 使用的修饰语数量

        Returns:
            自然语言描述, 如 "鲜红诱人的苹果"
        """
        words = self.select(object_label, cognitive_state, count=modifier_count)
        return "".join(words) + object_label

    def compare_describe(self, object_label: str,
                         state_a: Dict[str, float],
                         state_b: Dict[str, float],
                         label_a: str = "状态A",
                         label_b: str = "状态B") -> Dict[str, str]:
        """
        比较同对象在不同认知状态下的描述差异。

        Returns:
            {label_a: "描述A", label_b: "描述B", "diff": "差异说明"}
        """
        desc_a = self.describe(object_label, state_a)
        desc_b = self.describe(object_label, state_b)

        energy_a = state_a.get("energy", 0.5)
        energy_b = state_b.get("energy", 0.5)
        entropy_a = state_a.get("entropy", 0.3)
        entropy_b = state_b.get("entropy", 0.3)

        diffs = []
        if abs(energy_a - energy_b) > 0.3:
            diffs.append("兴奋度差异显著" if energy_a > energy_b else "平静度差异显著")
        if abs(entropy_a - entropy_b) > 0.3:
            diffs.append("思维发散度不同")
        if not diffs:
            diffs.append("整体认知状态接近")

        return {
            label_a: desc_a,
            label_b: desc_b,
            "diff": "；".join(diffs),
        }

    def get_state_profile(self, cognitive_state: Dict[str, float]) -> Dict[str, Any]:
        """
        获取当前认知状态的完整特征画像。
        用于解释"为什么选择了这些修饰语"。
        """
        energy = cognitive_state.get("energy", 0.5)
        entropy = cognitive_state.get("entropy", 0.3)
        attention = cognitive_state.get("attention", 0.5)

        return {
            "energy_level": (
                "高涨" if energy > 0.7 else "低迷" if energy < 0.35 else "中等"),
            "entropy_level": (
                "发散" if entropy > 0.6 else "收敛" if entropy < 0.3 else "均衡"),
            "attention_level": (
                "专注" if attention > 0.7 else "分散" if attention < 0.35 else "普通"),
            "dominant_tendency": (
                "兴奋探索型" if energy > 0.6 and entropy > 0.5
                else "专注分析型" if energy > 0.6 and attention > 0.6
                else "平静观察型" if energy < 0.4 and entropy < 0.4
                else "疲惫模糊型" if energy < 0.4 and attention < 0.4
                else "平衡状态"),
            "suggested_tone": (
                "热烈" if energy > 0.7
                else "冷静" if energy < 0.35
                else "平和"),
            "suggested_detail": (
                "细致" if attention > 0.7
                else "粗略" if attention < 0.35
                else "一般"),
        }
