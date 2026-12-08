
from __future__ import annotations

from common.L3_0_base import BaseModule

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DreamNoiseEvent:
    event_id: str = ""
    event_type: str = "noise"
    intensity: float = 0.0
    target_domain: str = ""
    narrative: str = ""
    original_memory: str = ""
    mutated_concept: str = ""
    is_nightmare: bool = False
    novelty_score: float = 0.0
    timestamp: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.event_id[:12],
            "type": self.event_type,
            "intensity": round(self.intensity, 3),
            "domain": self.target_domain,
            "nightmare": self.is_nightmare,
            "novelty": round(self.novelty_score, 3),
            "original": self.original_memory[:80],
            "mutated": self.mutated_concept[:80],
        }


_NOISE_MUTATIONS = {
    "merge": "将两个无关概念融合为一个新概念",
    "reversal": "反转因果关系或时序",
    "substitution": "用相邻领域的概念替换关键元素",
    "amplification": "将某个特征的强度放大3-5倍",
    "negation": "否定原本的前提或假设",
    "superposition": "将多个状态叠加为一个量子态",
    "temporal_warp": "压缩或拉伸时间尺度",
    "cross_domain": "跨领域强制嫁接",
    "abstraction_ladder": "上拉或下拉抽象层次",
    "scale_shift": "改变尺度（微观↔宏观）",
}

_NIGHTMARE_TEMPLATES = [
    "系统检测到记忆碎片中的悖论：{concept_a} 与 {concept_b} 存在不可调和的矛盾。",
    "权重矩阵发生异常振荡，{domain} 区域出现前所未见的梯度断层。",
    "知识图谱中出现一条不可能的边：{concept_a} → {concept_b}，违背了已知的因果律。",
    "隔离囚室的边界开始模糊，{domain} 的概念正试图逃逸到相邻认知空间。",
    "意识连续性检测到一次前所未有的断裂——记忆的时间戳是 {timestamp}，但因果链暗示它来自未来。",
    "拓扑空间的深处，一个未知的基准点正在 {domain} 附近坍缩，吸引了所有近邻概念。",
]


class DreamCreativityBooster(BaseModule):

    NIGHTMARE_PROBABILITY = 0.05
    DEFAULT_NOISE_RANGE = (0.1, 0.4)

    def __init__(self, anchoring_system: Any = None,
                   dream_topology: Any = None,
                   nightmare_probability: float = None,
                   noise_range: Tuple[float, float] = None):
        self._anchoring = anchoring_system
        self._topology = dream_topology
        self.nightmare_probability = nightmare_probability or self.NIGHTMARE_PROBABILITY
        self.noise_range = noise_range or self.DEFAULT_NOISE_RANGE

        self._noise_events: List[DreamNoiseEvent] = []
        self._event_count = 0
        self._nightmare_count = 0

    def should_generate_nightmare(self) -> bool:
        return np.random.random() < self.nightmare_probability

    def inject_noise(self, memory_text: str,
                       domain: str = "",
                       tags: List[str] = None,
                       force_intensity: float = None) -> DreamNoiseEvent:
        self._event_count += 1
        eid = hashlib.md5(
            f"{memory_text[:100]}_{time.time_ns()}".encode(),
        ).hexdigest()[:16]

        tags = tags or []
        if not domain and tags:
            domain = tags[0]

        is_nightmare = self.should_generate_nightmare()
        intensity = force_intensity or np.random.uniform(
            self.noise_range[0], self.noise_range[1],
        )
        if is_nightmare:
            intensity = min(1.0, intensity * 2.0)
            self._nightmare_count += 1

        mutation_type = np.random.choice(list(_NOISE_MUTATIONS.keys()))

        if is_nightmare:
            narrative = self._generate_nightmare_narrative(
                memory_text, domain, tags,
            )
        else:
            narrative = self._generate_noise_narrative(
                memory_text, domain, mutation_type,
            )

        mutated = self._apply_mutation(memory_text, mutation_type, domain, tags)

        event = DreamNoiseEvent(
            event_id=eid,
            event_type="nightmare" if is_nightmare else "noise",
            intensity=intensity,
            target_domain=domain,
            narrative=narrative,
            original_memory=memory_text[:200],
            mutated_concept=mutated[:200],
            is_nightmare=is_nightmare,
            novelty_score=intensity,
            timestamp=time.time(),
            metadata={
                "mutation_type": mutation_type,
                "tags": tags,
                "nightmare_template": "",
            },
        )

        self._noise_events.append(event)
        if len(self._noise_events) > 500:
            self._noise_events = self._noise_events[-500:]

        return event

    def _generate_nightmare_narrative(self, memory: str,
                                         domain: str,
                                         tags: List[str]) -> str:
        template = np.random.choice(_NIGHTMARE_TEMPLATES)
        timestamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        tags_sample = tags[:3] if tags else [domain, "unknown"]
        return template.format(
            concept_a=tags_sample[0] if len(tags_sample) > 0 else domain,
            concept_b=tags_sample[1] if len(tags_sample) > 1 else "unknown",
            domain=domain,
            timestamp=timestamp,
        )

    def _generate_noise_narrative(self, memory: str,
                                     domain: str,
                                     mutation_type: str) -> str:
        mutation_desc = _NOISE_MUTATIONS.get(mutation_type, "概念重组")
        return (
            f"梦境拓扑中检测到 {domain} 区域的活动异常。"
            f"噪声注入器启动了「{mutation_type}」操作：{mutation_desc}。"
            f"原始记忆片段被重新编码。"
        )

    def _apply_mutation(self, memory: str, mutation_type: str,
                           domain: str, tags: List[str]) -> str:
        words = memory.split()
        if not words:
            return "[empty_noise]"

        if mutation_type == "merge":
            if len(tags) >= 2:
                return f"{tags[0]}-{tags[1]} 融合体"
            return f"{domain} 粒子对撞产物"

        if mutation_type == "reversal":
            if len(words) >= 3:
                return f"逆向: {' '.join(reversed(words[:5]))}"
            return f"因果反转: {memory[:80]}"

        if mutation_type == "substitution":
            return f"替代品: {tags[0] if tags else domain} → {np.random.choice(list(_NOISE_MUTATIONS.keys()))}"

        if mutation_type == "amplification":
            return f"放大: {memory[:100]} × {np.random.randint(3, 6)}"

        if mutation_type == "negation":
            return f"否定: NOT({memory[:100]})"

        if mutation_type == "superposition":
            states = [tags[i] for i in range(min(3, len(tags)))] if tags else [domain]
            return " | ".join(states) + " 量子叠加态"

        if mutation_type == "temporal_warp":
            past_future = np.random.choice(["过去", "未来"])
            return f"{past_future}的{domain}: {memory[:80]}"

        if mutation_type == "cross_domain":
            cross = np.random.choice(list(_NOISE_MUTATIONS.keys()))
            return f"{domain}×{cross}: {memory[:80]}"

        return f"噪声化-{domain}: {memory[:100]}"

    def get_unexplored_domain_noise(self, unexplored_domains: List[str],
                                       n_events: int = 3) -> List[DreamNoiseEvent]:
        events: List[DreamNoiseEvent] = []
        for domain in unexplored_domains[:n_events]:
            event = self.inject_noise(
                memory_text=f"未探索领域: {domain}",
                domain=domain,
                tags=[domain],
                force_intensity=0.6 + np.random.random() * 0.4,
            )
            events.append(event)
        return events

    def get_nightmare_statistics(self) -> Dict[str, Any]:
        total = max(self._event_count, 1)
        return {
            "total_events": self._event_count,
            "nightmares": self._nightmare_count,
            "nightmare_rate": round(self._nightmare_count / total, 3),
            "target_rate": self.nightmare_probability,
            "recent_events": [e.to_dict() for e in self._noise_events[-10:]],
            "mutation_types": list(_NOISE_MUTATIONS.keys()),
        }

    def get_statistics(self) -> Dict[str, Any]:
        return self.get_nightmare_statistics()


__all__ = [
    "DreamCreativityBooster",
    "DreamNoiseEvent",
]
