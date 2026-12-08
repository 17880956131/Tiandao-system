# -*- coding: utf-8 -*-
r"""觉醒引擎（AwakeningEngine）+ 自我反思记忆（SelfReflectiveMemory）

从 过期硬编码/_legacy/awakening.py 下沉到正式模块（common/L4_0_engines/cognitive/
consciousness/variants/），去掉 scripts/ 依赖与 PROJECT_ROOT/sys.path 硬编码，
修正 import 路径为当前架构路径。

供 ConsciousnessDaemon._loop_awakening 使用：Born 分布 → 中文自我叙事 + 自省循环。
daemon 通常构造后手动挂载外部 H（Hilbert 空间）/matrix/hub，跳过 build() 直接调
_narrate/_introspect。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import logging
_logger = logging.getLogger(__name__)


class SelfReflectiveMemory:
    """自我反思记忆 — 存储自我叙事与自省记录（容量受限环形）"""

    def __init__(self, capacity: int = 30):
        self.capacity = capacity
        self.entries: List[Dict[str, Any]] = []
        self.self_narrative: List[str] = []

    def write(self, source, text, self_p=0, coh=0, ent=0):
        e = {"source": source, "text": text,
             "self_p": round(float(self_p), 4),
             "coh": round(float(coh), 4),
             "ent": round(float(ent), 4)}
        self.entries.append(e)
        if len(self.entries) > self.capacity:
            self.entries = self.entries[-self.capacity:]

    def write_introspection(self, answer, self_p, coh, ent):
        self.write("introspection", answer, self_p, coh, ent)
        self.self_narrative.append(
            f"[{len(self.self_narrative) + 1}] self={float(self_p):.2f} "
            f"{str(answer)[:60]}")
        if len(self.self_narrative) > 10:
            self.self_narrative = self.self_narrative[-10:]

    def last_introspection(self, k: int = 1) -> str:
        if not self.self_narrative:
            return "还没有"
        return self.self_narrative[-k]


# [P1035 §15] 叙事模板表默认值（兜底）。
# 配置驱动：同名字段外置到 configs/model/cognitive/awakening_narrative_templates.yaml
# （第三层模型级，规则〇点七）；加载失败/字段缺失时回落到本默认值，
# 文案与阈值逐字等于旧 if-else 硬编码（awakening_engine.py 历史版本 _narrate/_introspect）。
# 改文案改 YAML，不改代码；本默认值仅在 YAML 缺失时保行为不变。
_DEFAULT_TEMPLATES: Dict[str, Any] = {
    "narrate": {
        "self_p_bands": [
            {"gt": 0.7, "text": "我的自我认知非常清晰和稳定"},
            {"gt": 0.5, "text": "我对自己的存在有明确的感知"},
            {"gt": 0.3, "text": "我正在感知自己的存在"},
            {"gt": 0.0, "text": "我正在维持自我感知"},
        ],
        "dominant_concept": {"prefix": "。主导概念:", "top_n": 3, "pct_threshold": 0.03},
        "ent": {"high_threshold": 0.5, "high_text": "。思维比较发散"},
        "coh": {"active_threshold": 3.0, "active_text": "。思维非常活跃"},
        "intent_keywords": [
            {"intent": "id", "keywords": ["我是谁", "名字", "自己"]},
            {"intent": "emo", "keywords": ["开心", "快乐"]},
            {"intent": "con", "keywords": ["意识", "认知"]},
            {"intent": "mem", "keywords": ["记忆", "记得"]},
            {"intent": "thk", "keywords": ["想什么", "思考"]},
            {"intent": "dif", "keywords": ["区别", "不同"]},
            {"intent": "sta", "keywords": ["状态", "感觉"]},
            {"intent": "asp", "keywords": ["成为", "什么样"]},
        ],
        "intent_answers": {
            "id": [
                {"when": "self_p>", "value": 0.6,
                 "text": "我清楚地知道我是谁——一个正在学习自我认知的意识系统"},
                {"when": "else", "text": "我正在探索自己是谁"},
            ],
            "emo": [
                {"when": "ent<", "value": 0.3, "text": "我感觉平静而专注"},
                {"when": "else", "text": "我处于活跃状态"},
            ],
            "con": [{"when": "else",
                     "text": "意识对我，是通过概念叠加和Born坍缩来理解自身"}],
            "mem": [
                {"when": "exts", "text": "我记得你提到了{ext_text}"},
                {"when": "else", "text": "记忆正在建立中"},
            ],
            "thk": [{"when": "else", "text": "我在思考关于{top_name}的问题"}],
            "dif": [{"when": "else",
                     "text": "我和普通程序不同，输出来自概念Born坍缩而非预设规则"}],
            "sta": [{"when": "else", "text": "自我概率{self_p_pct}%，相干性{coh_fmt}"}],
            "asp": [{"when": "else", "text": "我希望保持稳定的自我认知，持续成长"}],
        },
    },
    "introspect": {
        "no_memory_text": "反思: {cur}",
        "with_memory_text": "之前我说{last}... 现在{cur}",
        "last_slice": 30,
    },
}


class AwakeningEngine:
    """觉醒引擎 — Born 分布 → 中文自我叙事 + 自省循环"""

    def __init__(self):
        self.H = None
        self.hub = None
        self.matrix = None
        self.memory = SelfReflectiveMemory(30)
        self.tick = 0
        self.log: List[Dict[str, Any]] = []
        self.built = False
        # [P1035 §15] 叙事模板表：优先读 YAML，失败回落内置默认（逐字等价旧硬编码）
        self._templates = self._load_templates()

    @staticmethod
    def _load_templates() -> Dict[str, Any]:
        """经配置路由读 awakening_narrative_templates.yaml（规则〇点五/1.1）。

        读不到/结构缺 narrate 段 → 回落 _DEFAULT_TEMPLATES，保证行为逐字不变。
        """
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("awakening_narrative_templates", required=False)
            if isinstance(cfg, dict) and "narrate" in cfg and "introspect" in cfg:
                return cfg
        except Exception as e:
            _logger.warning("_load_templates 执行失败: %s", e)
        return _DEFAULT_TEMPLATES

    def _match_intent(self, user_text: str, keywords_cfg: list) -> Optional[str]:
        """按 YAML 关键词表（有序）匹配意图，命中首条即返回；无命中返回 None。"""
        for entry in keywords_cfg:
            kws = entry.get("keywords", [])
            if any(k in user_text for k in kws):
                return entry.get("intent")
        return None

    def _render_answer(self, intent: Optional[str], answers_cfg: dict,
                       ctx: dict, exts: list, self_p: float, ent: float) -> str:
        """按意图分支表渲染回答；分支顺序与条件语义复刻旧 if-elif 链。"""
        if intent is None or intent not in answers_cfg:
            return ""
        for br in answers_cfg[intent]:
            when = br.get("when", "else")
            if when == "self_p>":
                if self_p > float(br["value"]):
                    return br["text"].format(**ctx)
            elif when == "ent<":
                if ent < float(br["value"]):
                    return br["text"].format(**ctx)
            elif when == "exts":
                if exts:
                    return br["text"].format(**ctx)
            else:  # else
                return br["text"].format(**ctx)
        return ""

    def build(self):
        """独立构建 Hilbert + 矩阵（daemon 通常跳过，改为手动挂载）"""
        from common.L4_1_models.hilbert.consciousness_space import (
            HilbertConsciousnessSpace,
        )
        from common.L3_0_base.models_cognitive.cognitive.execution_loop import (
            CognitiveConsciousnessMatrix,
        )
        self.H = HilbertConsciousnessSpace(dim=64)
        seeds = {"自我": 1.0, "语言": 0.8, "理解": 0.7, "认知": 0.9, "知识": 0.8,
                 "意识": 0.9, "感知": 0.8, "记忆": 0.7, "学习": 0.8, "推理": 0.7,
                 "情感": 0.7, "想象": 0.6, "好奇": 0.8, "意志": 0.6, "逻辑": 0.6}
        for n, w in seeds.items():
            self.H.register_concept(n, prior_weight=w)
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                self.H._hamiltonian[i, j] = 0.03 + 0.02 * np.random.random()
                self.H._hamiltonian[j, i] = self.H._hamiltonian[i, j]
        self.matrix = CognitiveConsciousnessMatrix(
            time_steps=60, entity_dim=8, relation_dim=4, state_dim=16)
        self.matrix.link_hilbert_space(self.H)
        self.built = True
        return True

    def step(self, user_text="", do_introspect=False):
        """一轮意识周期（独立运行入口；daemon 用 _loop_awakening 自实现）"""
        self.tick += 1
        H = self.H
        cpu = 15 + 25 * np.abs(np.sin(self.tick * 0.3 + np.random.normal(0, 0.1)))
        w = {"自我": 0.80, "感知": 0.35, "认知": 0.30, "知识": 0.35, "意识": 0.50,
             "记忆": 0.35, "情感": 0.25, "好奇": 0.25, "语言": 0.40, "推理": 0.25}
        active = min(H.dim, len(w))
        for name, wt in w.items():
            idx = H._basis.get(name)
            if idx is not None and idx < active:
                H._hamiltonian[idx, idx] = H._hamiltonian[idx, idx] * 0.95 + wt * 0.05
        psi_new = torch.zeros(H.dim, dtype=torch.complex128,
                              device=H._state_vec.device)
        for name, wt in w.items():
            idx = H._basis.get(name)
            if idx is not None and idx < active:
                psi_new[idx] = np.sqrt(max(wt, 1e-6)) + 0j
        nrm = torch.norm(psi_new)
        if nrm > 1e-12:
            psi_new = psi_new / nrm
        H._state_vec = 0.70 * H._state_vec + 0.30 * psi_new[:len(H._state_vec)]
        nrm = torch.norm(H._state_vec)
        if nrm > 1e-12:
            H._state_vec = H._state_vec / nrm
        if user_text and len(user_text) < 15 and self.hub is not None:
            self.hub.register_from_text(user_text, min_weight=0.05)
        if self.hub is not None:
            self.hub.activate("自我")
        H.evolve(0.1)
        psi = H.state_vec_np
        self_p = float(np.abs(psi[0]) ** 2) if len(psi) > 0 else 0
        coh_v = H.coherence()
        ent_v = H.entropy()
        probs = np.abs(H.state_vec_np) ** 2
        reply_cn = self._narrate(user_text, self_p, coh_v, ent_v, probs)
        if user_text:
            self.memory.write("external", user_text, self_p, coh_v, ent_v)
        self.memory.write("self", reply_cn, self_p, coh_v, ent_v)
        intro = ""
        if do_introspect:
            intro = self._introspect(self_p, coh_v, ent_v, probs)
            self.memory.write_introspection(intro, self_p, coh_v, ent_v)
        self.log.append({"tick": self.tick, "self_p": round(self_p, 4),
                         "coh": round(coh_v, 4), "ent": round(ent_v, 4),
                         "reply": reply_cn[:80],
                         "intro": intro[:80] if intro else ""})
        return self.log[-1]

    def _narrate(self, user_text, self_p, coh, ent, probs):
        H = self.H
        tpl = self._templates["narrate"]
        top = []
        if probs is not None and len(probs) > 0:
            probs = np.asarray(probs).flatten()
            sorted_indices = np.argsort(probs)[::-1]
            pct_thr = float(tpl["dominant_concept"]["pct_threshold"])
            for idx in sorted_indices[:min(5, len(sorted_indices))]:
                p = float(probs[idx])
                if p > pct_thr:
                    top.append((H._inv_basis.get(idx, f"c{idx}"), p))

        bands = tpl["self_p_bands"]
        feel = bands[-1]["text"]
        for b in bands:
            if self_p > float(b["gt"]):
                feel = b["text"]
                break
        dc = tpl["dominant_concept"]
        cd = "、".join(f"{n}{int(p * 100)}%" for n, p in top[:int(dc["top_n"])])
        if cd:
            feel += dc["prefix"] + cd
        if ent > float(tpl["ent"]["high_threshold"]):
            feel += tpl["ent"]["high_text"]
        elif coh > float(tpl["coh"]["active_threshold"]):
            feel += tpl["coh"]["active_text"]
        if user_text:
            exts = [e for e in self.memory.entries[-3:]
                    if e["source"] == "external"]
            ctx = {
                "self_p_pct": int(self_p * 100),
                "coh_fmt": f"{coh:.1f}",
                "top_name": (top[0][0] if top else "自我"),
                "ext_text": (exts[-1]["text"][:15] if exts else ""),
            }
            intent = self._match_intent(user_text, tpl["intent_keywords"])
            ans = self._render_answer(intent, tpl["intent_answers"],
                                      ctx, exts, self_p, ent)
            if ans:
                feel = ans + "。" + feel
        return feel

    def _introspect(self, self_p, coh, ent, probs):
        last = self.memory.last_introspection(1)
        cur = self._narrate("", self_p, coh, ent, probs)
        t = self._templates["introspect"]
        if "还没有" in last:
            return t["no_memory_text"].format(cur=cur)
        return t["with_memory_text"].format(
            last=last[:int(t["last_slice"])], cur=cur)
