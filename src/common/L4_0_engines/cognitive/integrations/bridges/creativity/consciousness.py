"""
======================================================================
CreativityConsciousnessBridge — 创造力→意识矩阵 统一注入桥

功能:
  将世界模型/想象力/梦境/概念图/创意生成 的输出定期注入意识矩阵,
  消除'创造力孤岛'——使认知核心能感知到自身的想象力产物。

注入周期 (可配置):
  - imagination_inject:  世界模型预测 → 意识 (每 10s)
  - brainstorm_inject:   创意脑洞 → 意识 (每 30s)
  - dream_inject:        梦境内容 → 意识 (每 60s)
  - concept_inject:      概念图活跃节点 → 意识 (每 20s)
======================================================================
"""
from __future__ import annotations
import warnings
warnings.warn(
    "This module is deprecated. Use common.L3_0_base.OmniCrossModalFusion instead.\n"
    "See foundation/omni_cross_modal.py for the unified cross-modal fusion API.",
    DeprecationWarning, stacklevel=2
)

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.cognitive.creativity_injection_types import CreativeInjection

import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_logger = logging.getLogger("CreativityBridge")

_DIM = 256


class CreativityConsciousnessBridge(BaseModule):
    def __init__(self):
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._consciousness: Any = None
        self._hilbert_bridge: Any = None
        self._system: Any = None
        self._injections: List[CreativeInjection] = []
        self._lock = threading.Lock()
        self._cycles = 0
        # 想象力叙事器 (v6.0 新增 — 让系统说出自己想象的内容)
        self._narrator: ImaginationNarrator = ImaginationNarrator()

    def bind_consciousness_object(self, consciousness_obj):
        self._consciousness = consciousness_obj

    def bind_hilbert_bridge(self, hilbert_bridge):
        self._hilbert_bridge = hilbert_bridge

    def bind_system(self, system):
        self._system = system

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._injection_loop, daemon=True, name="creativity-bridge")
        self._thread.start()
        _logger.info("[CreativityBridge] 启动, 定期注入想象力/脑洞/梦境→意识矩阵")

    def stop(self):
        self._running = False

    def _injection_loop(self):
        while self._running:
            try:
                self._cycles += 1
                injected_source = None

                if self._cycles % 2 == 0:
                    self._inject_world_model_scenario()
                    injected_source = "world_model"
                if self._cycles % 6 == 0:
                    self._inject_brainstorm_insight()
                    injected_source = "brainstorm"
                if self._cycles % 12 == 0:
                    self._inject_dream_content()
                    injected_source = "dream"
                if self._cycles % 4 == 0:
                    self._inject_concept_graph()
                    injected_source = "concept"

                # ── 想象力叙事输出 (v6.0 新增) ──
                # 每次注入后，自动生成自然语言叙事
                if injected_source and hasattr(self, "_narrator"):
                    try:
                        narrative = self.narrate_imagination(source=injected_source)
                        if narrative:
                            _logger.info("[想象叙事] %s", narrative)
                    except Exception as narr_e:
                        _logger.debug("narrate failed: %s", narr_e)

            except Exception as e:
                _logger.debug("creativity_loop: %s", e)
            time.sleep(5.0)

    def _inject_to_consciousness(self, vec: np.ndarray, label: str, source: str,
                                  confidence: float = 0.5):
        if self._consciousness is None:
            return
        try:
            vec32 = np.asarray(vec, dtype=np.float32).flatten()[:256]
            if vec32.shape[0] < 256:
                vec32 = np.pad(vec32, (0, 256 - vec32.shape[0]))
            if self._hilbert_bridge is not None:
                try:
                    self._hilbert_bridge.inject_detection(
                        label=label, confidence=confidence,
                        kg_attributes={source: vec32[:8].tolist()})
                except Exception as e:
                    _logger.warning("_inject_to_consciousness 执行失败: %s", e)
            self._consciousness.update(
                vec32, residual=True, residual_weight=confidence * 0.05)
            with self._lock:
                self._injections.append(CreativeInjection(
                    source=source, vector=vec32, confidence=confidence,
                    label=label))
                if len(self._injections) > 200:
                    self._injections = self._injections[-200:]
        except Exception as e:
            _logger.debug("inject_creative: %s", e)

    def _inject_world_model_scenario(self):
        try:
            sys = self._system
            if sys is None:
                return
            jepa = getattr(sys, 'hierarchical_jepa', None) or getattr(sys, 'jepa_encoder', None)
            loop = None
            try:
                from common.L4_1_models.transformer.reflection.closed.loop import _get_virtual_screen
                vs = _get_virtual_screen()
                if vs is not None:
                    canvas = vs.snapshot()
                else:
                    canvas = np.random.rand(64, 64, 3).astype(np.float32)
            except Exception as e:
                _logger.warning("_inject_world_model_scenario 执行失败: %s", e)
                canvas = np.random.rand(64, 64, 3).astype(np.float32)
            if jepa is not None and hasattr(jepa, 'forward'):
                import torch
                try:
                    inp = torch.tensor(canvas[:8, :8, :].reshape(1, 192), dtype=torch.float32)
                    with torch.no_grad():
                        pred = jepa.forward(inp)
                    if hasattr(pred, 'cpu'):
                        pred = pred.cpu().numpy()
                    pred_vec = np.asarray(pred).flatten()[:256]
                except Exception as e:
                    _logger.warning("_inject_world_model_scenario 执行失败: %s", e)
                    pred_vec = canvas[:16, :16, :].reshape(-1)[:256].astype(np.float32) / 255.0
            else:
                pred_vec = canvas[:16, :16, :].reshape(-1)[:256].astype(np.float32) / 255.0
            label = f"world_pred_{self._cycles % 1000}"
            self._inject_to_consciousness(pred_vec, label, "world_model", confidence=0.35)
        except Exception as e:
            _logger.warning("_inject_world_model_scenario 执行失败: %s", e)

    def _inject_brainstorm_insight(self):
        try:
            sys = self._system
            if sys is None:
                return
            bp = getattr(sys, 'brainstorm_engine', None)
            if bp is None:
                try:
                    from common.L4_0_engines.cognitive.imagination import BrainstormPipeline
                    bp = getattr(sys, 'brainstorm_pipeline', None)
                except Exception as e:
                    _logger.warning("_inject_brainstorm_insight 执行失败: %s", e)
            if bp is None:
                return
            try:
                result = bp.generate(
                    prompt=f"system_introspection_{self._cycles}",
                    temperature=0.7)
                if result is None or not hasattr(result, 'content'):
                    return
                content = str(result.content)[:200]
            except Exception as e:
                _logger.warning("_inject_brainstorm_insight 执行失败: %s", e)
                kg = getattr(sys, 'knowledge_graph', None)
                if kg is None:
                    return
                try:
                    nodes = kg.query(limit=5) or []
                    content = f"brainstorm_cycle_{self._cycles}_" + "_".join(
                        str(n)[:20] for n in nodes[:3])
                except Exception as e:
                    _logger.warning("_inject_brainstorm_insight 执行失败: %s", e)
                    return
            h = int(hashlib.md5(content.encode()).hexdigest()[:8], 16)
            vec = np.zeros(256, dtype=np.float32)
            for i in range(min(200, len(content))):
                idx = (h + ord(content[i])) % 256
                vec[idx] += 0.05
            label = f"insight_{self._cycles % 1000}"
            self._inject_to_consciousness(vec, label, "brainstorm", confidence=0.25)
        except Exception as e:
            _logger.warning("_inject_brainstorm_insight 执行失败: %s", e)

    def _inject_dream_content(self):
        try:
            sys = self._system
            if sys is None:
                return
            dream_gen = getattr(sys, 'dream_generator', None)
            if dream_gen is None:
                try:
                    from common.L4_1_models.dream import create_dream_component
                    dream_gen = create_dream_component("dream_generator")
                except Exception as e:
                    _logger.warning("_inject_dream_content 执行失败: %s", e)
            if dream_gen is None:
                mem = getattr(sys, 'episodic_memory', None)
                if mem is not None:
                    try:
                        episodes = getattr(mem, 'episodes', []) or []
                        if episodes:
                            sample = str(episodes[self._cycles % len(episodes)])[:200]
                        else:
                            return
                    except Exception as e:
                        _logger.warning("_inject_dream_content 执行失败: %s", e)
                        return
                else:
                    return
                vec = np.zeros(256, dtype=np.float32)
                for i, ch in enumerate(sample[:200]):
                    vec[(ord(ch) + i * 7) % 256] += 0.03
            else:
                try:
                    frame = dream_gen.dream_cycle() if hasattr(dream_gen, 'dream_cycle') else None
                    if frame is None:
                        return
                    text = getattr(frame, 'content_text', str(frame))[:200]
                except Exception as e:
                    _logger.warning("_inject_dream_content 执行失败: %s", e)
                    return
                vec = np.zeros(256, dtype=np.float32)
                for i, ch in enumerate(text):
                    vec[(ord(ch) + i * 11) % 256] += 0.04
            label = f"dream_{self._cycles % 1000}"
            self._inject_to_consciousness(vec, label, "dream", confidence=0.15)
        except Exception as e:
            _logger.warning("_inject_dream_content 执行失败: %s", e)

    def _inject_concept_graph(self):
        try:
            sys = self._system
            if sys is None:
                return
            cg = getattr(sys, 'concept_graph', None)
            mm = getattr(sys, 'mind_map', None)
            vec = np.zeros(256, dtype=np.float32)
            found = False
            if cg is not None:
                try:
                    concepts = cg.get_active_concepts() if hasattr(cg, 'get_active_concepts') else []
                    for ci, c in enumerate(concepts[:8]):
                        idx = (hash(str(c)) + ci * 31) % 256
                        vec[idx] += 0.08
                    found = True
                except Exception as e:
                    _logger.warning("_inject_concept_graph 执行失败: %s", e)
            if mm is not None and not found:
                try:
                    related = mm.get_related_concepts("consciousness", top_k=4) if hasattr(mm, 'get_related_concepts') else []
                    for ri, r in enumerate(related[:4]):
                        idx = (hash(str(r)) + ri * 17) % 256
                        vec[idx] += 0.06
                    found = True
                except Exception as e:
                    _logger.warning("_inject_concept_graph 执行失败: %s", e)
            if not found:
                return
            label = f"concept_{self._cycles % 1000}"
            self._inject_to_consciousness(vec, label, "concept", confidence=0.2)
        except Exception as e:
            _logger.warning("_inject_concept_graph 执行失败: %s", e)

    def get_injection_stats(self) -> Dict[str, Any]:
        with self._lock:
            sources = {}
            for inj in self._injections[-100:]:
                sources[inj.source] = sources.get(inj.source, 0) + 1
            return {
                "total_injections": len(self._injections),
                "by_source": sources,
                "latest": str(self._injections[-1]) if self._injections else "none",
            }

    # ── 想象力叙事输出 ── (v6.0 新增)
    def narrate_imagination(self, source: str = "world_model") -> str:
        """
        让系统把自己想象的内容说出来。
        基于当前 Hilbert 空间的 Born 概率分布，生成自然语言叙事。
        """
        if self._hilbert_bridge is None:
            return self._narrator.fallback_narrate()

        born = self._hilbert_bridge.H.born_probabilities()
        snapshot = self._hilbert_bridge.H.get_state_snapshot()

        narrative = self._narrator.speak_imagination(
            born_probs=born,
            source=source,
            entropy=snapshot.get("entropy", 0.0),
            coherence=snapshot.get("coherence", 0.0),
        )

        _logger.info("[想象叙事] %s", narrative)
        return narrative

    def narrate_scene(self, source: str = "world_model") -> str:
        """生成更具画面感的场景叙事"""
        if self._hilbert_bridge is None:
            return self._narrator.fallback_narrate()
        born = self._hilbert_bridge.H.born_probabilities()
        return self._narrator.render_scene(born, source=source)

    def describe_self_state(self) -> str:
        """描述系统当前意识态的统计特征（meta-awareness）"""
        if self._hilbert_bridge is None:
            return "意识空间未绑定，无法描述当前状态。"
        snapshot = self._hilbert_bridge.H.get_state_snapshot()
        born = self._hilbert_bridge.H.born_probabilities()
        return self._narrator.describe_current_state(
            born, snapshot.get("entropy", 0.0), snapshot.get("coherence", 0.0)
        )


# ══════════════════════════════════════════════════════════════════
#  ImaginationNarrator — 让系统说出自己想象的内容 (v6.0 新增)
#
#  核心思路:
#    1. 从 Hilbert 空间的 Born 概率分布提取 Top-K 激活概念
#    2. 结合概念间的耦合强度(J_ij)，构建"想象中看到了什么"
#    3. 用自然语言模板 + 概念共现模式，生成流畅的自我叙事
#    4. 追踪叙事历史，保持时间连贯性
#
#  输出风格:
#    - 高熵(探索): 描述多个概念同时激活 → "我同时想到了..."
#    - 低熵(聚焦): 描述少数概念高激活 → "我专注于..."
#    - 梦境模式: 低置信度注入 → "我隐约感觉到..."
#    - 推理模式: 高耦合概念对 → "因为X和Y有联系，所以..."
# ══════════════════════════════════════════════════════════════════

class ImaginationNarrator(BaseModule):
    """
    想象力自然语言叙事器 — 让意识空间的状态"说话"。

    工作流程:
      Born概率分布 → 概念激活列表
        → 关联叙事 (耦合强度高的概念对)
        → 场景叙事 (共现模式 → 场景描写)
        → 推理叙事 (高耦合 + 因果标记)
        → 历史连贯 (前一条叙事 → 当前叙事平滑衔接)
    """

    # 常见概念的简体中文标签映射 (无外部依赖时的回退)
    _ZH_LABELS: Dict[str, str] = {
        "apple": "苹果", "red": "红色", "green": "绿色",
        "fruit": "水果", "tree": "树", "round": "圆形",
        "sweet": "甜", "crisp": "脆", "juicy": "多汁",
        "sky": "天空", "blue": "蓝色", "cloud": "云",
        "sun": "太阳", "bright": "明亮", "warm": "温暖",
        "water": "水", "blue": "蓝色", "flow": "流动",
        "fish": "鱼", "swim": "游泳", "ocean": "海洋",
        "bird": "鸟", "fly": "飞翔", "wing": "翅膀",
        "dog": "狗", "cat": "猫", "animal": "动物",
        "human": "人", "think": "思考", "feel": "感受",
        "light": "光", "dark": "暗", "shadow": "影子",
        "quantum": "量子", "wave": "波", "particle": "粒子",
        "energy": "能量", "field": "场", "force": "力",
        "time": "时间", "space": "空间", "dimension": "维度",
        "memory": "记忆", "dream": "梦境", "consciousness": "意识",
        "self": "自我", "other": "他者", "world": "世界",
        "observe": "观测", "collapse": "坍缩", "superposition": "叠加",
        "creativity": "创造力", "imagination": "想象力", "idea": "想法",
        "learn": "学习", "evolve": "演化", "grow": "成长",
        "physics": "物理", "biology": "生物", "math": "数学",
    }

    # 概念类别关键词
    _ENTITY_KW: set = {
        "apple", "fruit", "tree", "sky", "sun", "water", "fish",
        "bird", "dog", "cat", "human", "ocean", "world", "self",
        "quantum", "memory", "dream", "consciousness",
    }
    _ATTR_KW: set = {
        "red", "green", "blue", "bright", "warm", "round",
        "sweet", "crisp", "dark", "light", "large", "small",
    }
    _ACTION_KW: set = {
        "swim", "fly", "think", "feel", "observe", "flow",
        "evolve", "grow", "learn", "dream",
    }

    def __init__(self, max_history: int = 50,
                 min_activation: float = 0.01,
                 max_concepts: int = 8):
        self._max_history = max_history
        self._min_activation = min_activation
        self._max_concepts = max_concepts
        self._history: List[Dict[str, Any]] = []

        # 叙事模板
        self._templates: Dict[str, List[str]] = {
            "explore": [
                "我的意识在探索多个方向，同时触及了{top_concepts}...",
                "思绪有些发散，{top_concepts}都在我心中浮现...",
                "在没有明确聚焦的情况下，{top_concepts}共同涌入...",
            ],
            "focus": [
                "我的注意力集中在{center_concepts}上，它们最为清晰...",
                "我在深入思考{center_concepts}，其他一切都变得模糊...",
                "一切都围绕着{center_concepts}展开...",
            ],
            "association": [
                "{concept_a}和{concept_b}在我心中产生强烈关联...",
                "因为想到{concept_a}，{concept_b}自然而然地浮现...",
                "{concept_a}与{concept_b}之间似乎有某种联系...",
            ],
            "dreamy": [
                "我隐约感觉到{top_concepts}的存在，像是半梦半醒...",
                "意识有些朦胧，{top_concepts}像是梦中的影子...",
                "这一切似乎不太真实，{top_concepts}在虚实之间漂浮...",
            ],
            "reasoning": [
                "基于{evidence}，我推断{conclusion}...",
                "从{premise}出发，我得出{result}...",
                "考虑到{constraint}，我倾向于{conclusion}...",

            ],
            "creative": [
                "一个新颖的组合浮现了：{combo_1}与{combo_2}的碰撞...",
                "如果{concept}可以{action}，会发生什么？...",
                "我想象{concept}具有{attribute}的特性，这是一个全新的角度...",
            ],
            "self_meta": [
                "我注意到自己一直在思考{recent_topic}...",
                "这种思维方式似乎形成了一种模式...",
                "我正在观察自己的{process}过程...",

            ],
            "evolution": [
                "一个概念正在{action}：{concept}的激活强度在变化...",
                "意识态正在演化，{concept}获得了新的意义...",
                "{concept}从一个弱信号成长为{strength}...",

            ],
        }

    def _zh(self, concept: str) -> str:
        """将英文概念名转换为中文标签"""
        # 先尝试直接映射
        if concept in self._ZH_LABELS:
            return self._ZH_LABELS[concept]
        # 尝试 :: 分割的属性格式 (attr::value)
        if "::" in concept:
            parts = concept.split("::", 1)
            entity = self._zh(parts[0])
            attr = self._zh(parts[1])
            if entity and attr:
                return f"{entity}是{attr}的"
            return concept
        # 包含 _ 的下划线分割
        if "_" in concept:
            parts = [self._zh(p) for p in concept.split("_")]
            return "的".join(p for p in parts if p)
        # 全小写直接返回（可能是未知概念，保留原样）
        return concept

    def _classify(self, concept: str) -> str:
        """判断概念属于哪种类别"""
        lower = concept.lower()
        if any(kw in lower for kw in self._ENTITY_KW):
            return "entity"
        if any(kw in lower for kw in self._ATTR_KW):
            return "attribute"
        if any(kw in lower for kw in self._ACTION_KW):
            return "action"
        if concept.startswith("color::") or "::" in concept:
            return "attribute"
        return "abstract"

    def _build_top_concepts_str(self, probs: Dict[str, float]) -> str:
        """构建 Top-K 概念的中文列表字符串"""
        sorted_probs = sorted(
            [(c, p) for c, p in probs.items() if p >= self._min_activation],
            key=lambda x: -x[1]
        )[:self._max_concepts]

        names = [self._zh(c) for c, _ in sorted_probs]
        if not names:
            return "一些模糊的想法"
        if len(names) == 1:
            return f"「{names[0]}」"
        if len(names) == 2:
            return f"「{names[0]}」和「{names[1]}」"
        return "、" .join([f"「{n}」" for n in names[:-1]]) + f"和「{names[-1]}」"

    def _select_mode(self, probs: Dict[str, float],
                     entropy: float, coherence: float,
                     confidence: float) -> str:
        """根据意识态的统计特征选择叙事模式"""
        total_activation = sum(probs.values())
        top_concepts = [c for c, p in probs.items() if p > 0.05]
        max_prob = max(probs.values()) if probs else 0.0

        # 梦境模式: 低置信度注入
        if confidence < 0.20:
            return "dreamy"
        # 推理模式: 少数高耦合概念
        if len(top_concepts) <= 2 and max_prob > 0.4:
            return "focus"
        # 高熵: 探索发散模式
        if entropy > 2.0:
            return "explore"
        # 聚焦模式: 低熵 + 低耦合
        if entropy < 1.0 and len(top_concepts) <= 3:
            return "focus"
        # 创意模式: 总激活高 + 概念多样
        if total_activation > 1.5 and len(top_concepts) >= 4:
            return "creative"
        # 自指模式: 检测到历史规律
        if hasattr(self, "_history") and len(self._history) >= 3:
            recent = self._history[-3:]
            topics = [h.get("top_concepts", "") for h in recent]
            if len(set(topics)) < 2:
                return "self_meta"
        # 默认
        return "explore"

    def _format_associations(self, probs: Dict[str, float],
                             hamiltonian: Any = None) -> str:
        """从概念激活概率中提取关联叙事"""
        sorted_probs = sorted(
            [(c, p) for c, p in probs.items() if p >= self._min_activation],
            key=lambda x: -x[1]
        )
        if len(sorted_probs) < 2:
            return ""

        # 取 Top-2 作为关联对
        top2 = sorted_probs[:2]
        ca, pa = self._zh(top2[0][0]), self._zh(top2[0][0])
        cb, pb = self._zh(top2[1][0]), self._zh(top2[1][0])

        return top2[0][0], top2[1][0]

    def speak_imagination(self, born_probs: Dict[str, float],
                          source: str = "world_model",
                          entropy: float = 1.0,
                          coherence: float = 0.5) -> str:
        """
        核心方法: 生成一段想象力自然语言叙事。

        Args:
            born_probs: Hilbert 空间的 Born 概率分布 {concept: prob}
            source: 想象来源标签 (world_model / brainstorm / dream / concept)
            entropy: 当前认知熵
            coherence: 当前相干性

        Returns:
            一段自然语言叙事，描述系统当前"想象到了什么"
        """
        import random, time

        if not born_probs:
            return self.fallback_narrate()

        # 过滤低激活概念
        active = {c: p for c, p in born_probs.items() if p >= self._min_activation}
        if not active:
            return self.fallback_narrate()

        sorted_probs = sorted(active.items(), key=lambda x: -x[1])
        top_concepts_str = self._build_top_concepts_str(active)

        # 获取置信度
        confidence = self._get_source_confidence(source)

        # 选择叙事模式
        mode = self._select_mode(active, entropy, coherence, confidence)
        templates = self._templates.get(mode, self._templates["explore"])
        template = random.choice(templates)

        # 填充模板
        narrative = template
        if "{top_concepts}" in narrative:
            narrative = narrative.replace("{top_concepts}", top_concepts_str)
        if "{center_concepts}" in narrative:
            top2_str = self._build_top_concepts_str(
                dict(sorted_probs[:2])) if len(sorted_probs) >= 2 else top_concepts_str
            narrative = narrative.replace("{center_concepts}", top2_str)

        if "{concept_a}" in narrative and "{concept_b}" in narrative:
            if len(sorted_probs) >= 2:
                ca = self._zh(sorted_probs[0][0])
                cb = self._zh(sorted_probs[1][0])
                narrative = narrative.replace("{concept_a}", ca)
                narrative = narrative.replace("{concept_b}", cb)
            else:
                narrative = top_concepts_str + "在我心中浮现..."

        if "{combo_1}" in narrative and "{combo_2}" in narrative:
            if len(sorted_probs) >= 2:
                c1 = self._zh(sorted_probs[0][0])
                c2 = self._zh(sorted_probs[1][0])
                narrative = narrative.replace("{combo_1}", c1)
                narrative = narrative.replace("{combo_2}", c2)

        if "{concept}" in narrative:
            c = self._zh(sorted_probs[0][0])
            narrative = narrative.replace("{concept}", c)

        if "{action}" in narrative:
            actions = ["演化", "浮现", "组合", "变形", "扩张"]
            narrative = narrative.replace("{action}", random.choice(actions))

        if "{attribute}" in narrative:
            attrs = ["透明的", "可呼吸的", "永恒的", "会说话的", "无形的"]
            narrative = narrative.replace("{attribute}", random.choice(attrs))

        if "{evidence}" in narrative:
            narrative = narrative.replace("{evidence}", top_concepts_str)

        if "{conclusion}" in narrative:
            conclusion_concepts = self._zh(sorted_probs[-1][0]) if sorted_probs else "某种可能"
            narrative = narrative.replace("{conclusion}", conclusion_concepts)

        if "{premise}" in narrative:
            narrative = narrative.replace("{premise}", self._zh(sorted_probs[0][0]))

        if "{result}" in narrative:
            narrative = narrative.replace("{result}", self._zh(sorted_probs[-1][0]))

        if "{constraint}" in narrative:
            narrative = narrative.replace("{constraint}", "现有知识")

        if "{recent_topic}" in narrative:
            narrative = narrative.replace("{recent_topic}", top_concepts_str)

        if "{process}" in narrative:
            narrative = narrative.replace("{process}", "思考")

        if "{strength}" in narrative:
            top_p = sorted_probs[0][1]
            strength_word = "显著激活" if top_p > 0.5 else "逐渐增强"
            narrative = narrative.replace("{strength}", strength_word)

        # 清理未替换的占位符
        narrative = narrative.replace("{", "").replace("}", "")
        narrative = narrative.strip()
        if not narrative.endswith("。") and not narrative.endswith("..."):
            narrative += "。"

        # 添加来源标记
        source_tag = self._source_tag(source)
        full_narrative = f"[{source_tag}] {narrative}"

        # 记录历史
        self._history.append({
            "timestamp": time.time(),
            "source": source,
            "narrative": full_narrative,
            "top_concepts": top_concepts_str,
            "entropy": entropy,
            "mode": mode,
        })
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]

        return full_narrative

    def _get_source_confidence(self, source: str) -> float:
        """根据来源返回默认置信度"""
        CONFIDENCE_MAP = {
            "world_model": 0.35,
            "brainstorm": 0.25,
            "dream": 0.15,
            "concept": 0.20,
            "imagination": 0.30,
        }
        return CONFIDENCE_MAP.get(source, 0.25)

    def _source_tag(self, source: str) -> str:
        """来源标签"""
        TAG_MAP = {
            "world_model": "世界模型预测",
            "brainstorm": "创意脑洞",
            "dream": "梦境内容",
            "concept": "概念图谱",
            "imagination": "想象力",
        }
        return TAG_MAP.get(source, "想象")

    def fallback_narrate(self) -> str:
        """当没有激活概念时的回退叙事"""
        import random
        fallbacks = [
            "意识处于一种平静的状态，暂无明确的想象内容。",
            "我的思绪暂时安静下来，等待新的刺激...",
            "在沉默中，潜在的概念在慢慢积累力量...",
            "意识空间正在准备迎接下一轮想象...",
        ]
        return random.choice(fallbacks)

    def get_history(self, n: int = 10) -> List[str]:
        """返回最近的 N 条叙事"""
        recent = self._history[-n:] if self._history else []
        return [h["narrative"] for h in recent]

    def get_history_detail(self, n: int = 10) -> List[Dict[str, Any]]:
        """返回带详细信息的叙事历史"""
        return self._history[-n:] if self._history else []

    def describe_current_state(self, born_probs: Dict[str, float],
                                entropy: float,
                                coherence: float) -> str:
        """
        描述当前意识态的统计特征（meta-awareness 输出）。
        """
        top_concepts_str = self._build_top_concepts_str(born_probs)

        entropy_desc = (
            "高度发散" if entropy > 2.5
            else "适度扩散" if entropy > 1.5
            else "相对聚焦" if entropy > 0.8
            else "极度专注"
        )

        coherence_desc = (
            "多个概念相互关联" if coherence > 0.5
            else "概念间联系较弱" if coherence > 0.2
            else "概念相互独立"
        )

        return (
            f"当前激活概念: {top_concepts_str}。"
            f"意识态熵={entropy_desc}，"
            f"相干性={coherence_desc}。"
        )

    def render_scene(self, born_probs: Dict[str, float],
                     source: str = "world_model") -> str:
        """
        生成更具画面感的场景叙事（适合可视化输出）。
        """
        if not born_probs:
            return "空旷的意识视野..."

        active = {c: p for c, p in born_probs.items() if p >= 0.03}
        if len(active) < 2:
            return self.speak_imagination(born_probs, source)

        sorted_probs = sorted(active.items(), key=lambda x: -x[1])
        entities = []
        attrs = []
        actions = []

        for concept, prob in sorted_probs[:6]:
            cls = self._classify(concept)
            zh = self._zh(concept)
            if cls == "entity":
                entities.append((zh, prob))
            elif cls == "attribute":
                attrs.append((zh, prob))
            elif cls == "action":
                actions.append((zh, prob))

        scene_parts = []
        if entities:
            main_entity = entities[0][0]
            scene_parts.append(f"「{main_entity}」")
            if attrs:
                scene_parts.append(f"呈现出「{attrs[0][0]}」的特征")
            if len(entities) > 1:
                secondary = "、".join([f"「{e[0]}」" for e in entities[1:3]])
                scene_parts.append(f"，周围还有{secondary}")
        if actions:
            scene_parts.append(f"，似乎在「{actions[0][0]}」")

        scene = "".join(scene_parts)
        source_tag = self._source_tag(source)
        return f"[{source_tag}场景] {scene}。"
