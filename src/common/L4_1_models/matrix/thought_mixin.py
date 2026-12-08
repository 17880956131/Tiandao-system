# -*- coding: utf-8 -*-
"""
念头生成 Mixin（[P447] 2026-10-02）

功能：在自主空闲回路（P288 AutonomousLoopMixin）之上，为矩阵增加
"念头"生成能力——念头 = 触发信号（记忆/认知/规则）→ 思维计算
（加权 + 通路优先级）→ 最优先行为倾向（结构化信号，非文本）。

对齐 P447 设计要点：
- 念头只产出"行为倾向"结构化信号，不生成自然语言文本
  （认知≠语言边界：语言表达交给语言区/文本模型，矩阵只管决策倾向）。
- 触发源：memory（记忆回放，复用 P288 `_replay_memory`）、cognition
  （矩阵状态活性驱动的认知倾向）、rule（状态有序度/规则约束倾向）。
- 通路优先级：多触发源加权 + 情绪模糊系数（ambiguity）扰动 → top_k。
- L8：任何异常/缺状态 → 返回空指标（enabled=False），不 crash。
- 配置驱动：unified_training.yaml p447.thought_generation（默认关，
  零回归），由外部循环/上层显式调用 force=True 或 enabled=True 启用。
- 配置读取走 config_router（P327 合规），不硬编码路径。

接入：CognitiveMatrixCore 多继承（core.py）——遵循 P168 Mixin 模式，
独立功能域文件（≤500 行）。
"""
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger("CognitiveMatrixCore")


class ThoughtGenerationMixin:
    """念头生成（触发源枚举 + 通路优先级计算 → 行为倾向）"""

    _THOUGHT_DEFAULTS: Dict[str, Any] = {
        "enabled": False,      # 配置驱动，默认关（零回归）
        "ambiguity": 0.3,      # 情绪模糊系数（倾向随机扰动幅度 0~1）
        "top_k": 1,            # 返回念头数
        "memory_weight": 0.4,  # 记忆触发权重
        "cognition_weight": 0.3,  # 认知触发权重
        "rule_weight": 0.3,    # 规则触发权重
        "min_strength": 0.1,   # 念头成立的最低强度阈值
        # —— 语义凝练版（P447 升级）——
        "semantic_decode": False,      # 是否从矩阵波动解码语义概念（默认关，零回归）
        "semantic_max_len": 6,         # 语义概念最大 token 数（短概念标签，非长文本）
        "semantic_temperature": 0.8,   # 概念解码采样温度
        "semantic_top_k": 30,          # 概念解码 top-k
    }

    def _load_thought_config(self) -> Dict[str, Any]:
        """读取 p447 配置（P327 合规走 config_router；L8 缺失/异常→默认）"""
        cfg = dict(self._THOUGHT_DEFAULTS)
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            _c = load_yaml_config("unified_training") or {}
            _p447 = (_c.get("p447") or {}).get("thought_generation") or {}
            for k in cfg:
                if k in _p447:
                    cfg[k] = _p447[k]
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("p447 配置读取失败，用默认: %s", _e)
        return cfg

    # ---- 触发源 ----

    def _memory_trigger(self) -> Tuple[float, str, bool]:
        """记忆触发源：复用 P288 记忆回放。

        回放到记忆 → 返回强度 + 行为倾向标签。强度由回放内容活性归一化，
        体现"这段经历更想被想起"。未回放/异常 → (0.0, label, False)。
        """
        try:
            mem = self._replay_memory()
            if mem:
                e = 0.0
                for k in ("visual", "graph", "imagined"):
                    v = mem.get(k)
                    if v is not None:
                        e += float(np.abs(np.asarray(v)).sum())
                # 活性归一化到 0.5~1.0（有记忆内容即有一定强度）
                strength = float(np.clip(0.5 + e / (1.0 + e) * 0.5, 0.0, 1.0))
                return strength, "recall_trace", True
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_memory_trigger 执行失败: %s", e)
        return 0.0, "recall_trace", False

    def _cognition_trigger(self) -> Tuple[float, str]:
        """认知触发源：矩阵状态活性驱动的认知倾向。

        活性越高（非零占比大）→ 越倾向"探索/联结"；
        活性越低 → 越倾向"整合/静息"。缺状态/异常 → (0.0, 兜底标签)。
        """
        try:
            sp = getattr(self, "_state_param", None)
            if sp is None:
                return 0.0, "cognition_drive"
            nz = float((sp.detach() != 0).float().mean())
            strength = float(np.clip(nz, 0.0, 1.0))
            label = "explore_connect" if strength > 0.3 else "consolidate_rest"
            return strength, label
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_cognition_trigger 执行失败: %s", e)
            return 0.0, "cognition_drive"

    def _rule_trigger(self) -> Tuple[float, str]:
        """规则触发源：状态有序度/规则约束倾向。

        以状态能量的"结构集中度"近似规则约束强度——能量集中→有序（守序倾向），
        能量分散→无序（寻求结构倾向）。缺状态/异常 → (0.0, 兜底标签)。
        """
        try:
            sp = getattr(self, "_state_param", None)
            if sp is None:
                return 0.0, "rule_compliance"
            v = sp.detach().reshape(-1)
            if v.numel() == 0:
                return 0.0, "rule_compliance"
            k = max(1, min(8, v.numel() // 8))
            top = torch.topk(v.abs(), k).values.sum()
            conc = float((top / (v.abs().sum() + 1e-8)).item())
            strength = float(np.clip(conc, 0.0, 1.0))
            label = "maintain_order" if strength > 0.5 else "seek_structure"
            return strength, label
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_rule_trigger 执行失败: %s", e)
            return 0.0, "rule_compliance"

    # ---- 通路优先级 ----

    def _rank_thoughts(
            self, triggers: List[Dict[str, Any]],
            cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """加权 + 情绪模糊扰动 → 通路优先级排序 → top_k 念头。

        score = 触发源强度 × 对应权重 + 均匀扰动(±ambiguity/2)；
        低于 min_strength 的念头被过滤。L8：触发源为空 → 空列表。
        """
        weights = {
            "memory": float(cfg.get("memory_weight", 0.4)),
            "cognition": float(cfg.get("cognition_weight", 0.3)),
            "rule": float(cfg.get("rule_weight", 0.3)),
        }
        amb = float(cfg.get("ambiguity", 0.3)) / 2.0
        min_strength = float(cfg.get("min_strength", 0.1))
        scored: List[Dict[str, Any]] = []
        for t in triggers:
            w = weights.get(t.get("type"), 0.3)
            base = float(t.get("strength", 0.0)) * w
            perturb = float(np.random.uniform(-amb, amb))
            score = float(np.clip(base + perturb, 0.0, 1.0))
            t = dict(t)
            t["confidence"] = score
            if score >= min_strength:
                scored.append(t)
        scored.sort(key=lambda x: x["confidence"], reverse=True)
        return scored[: max(1, int(cfg.get("top_k", 1)))]

    # ---- 语义凝练（P447 升级：念头由矩阵波动解码出语义概念）----

    def _load_idx_to_char(self) -> Dict[int, str]:
        """概念 id → 字符映射（lazy 缓存一次；无知识底座/异常 → 空 dict）。"""
        if getattr(self, "_p447_idx_to_char_cache", None) is not None:
            return self._p447_idx_to_char_cache
        mapping: Dict[int, str] = {}
        try:
            import os
            _proj = os.path.abspath(os.path.join(
                os.path.dirname(__file__), '..', '..', '..', '..'))
            _kp = os.path.join(_proj, 'data', 'checkpoints',
                               'char_2048_knowledge.pt')
            if os.path.exists(_kp):
                _data = torch.load(_kp, map_location='cpu')
                _m = (_data.get('idx_to_char') or _data.get('idx_to_char_map')
                      or {})
                if isinstance(_m, dict):
                    for _k, _v in _m.items():
                        try:
                            mapping[int(_k)] = str(_v)
                        except Exception as e:  # noqa: BLE001 — L8
                            logger.warning("_load_idx_to_char 执行失败: %s", e)
                            continue
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_load_idx_to_char 执行失败: %s", e)
            mapping = {}
        self._p447_idx_to_char_cache = mapping
        return mapping

    def _semantic_tokens_to_text(self, toks: List[int]) -> str:
        """概念 id 序列 → 文本（知识底座 idx_to_char 存在则显字，否则 c<id> 占位）。"""
        _m = self._load_idx_to_char()
        if not _m:
            return "".join(f"c{t}" for t in toks)
        return "".join(_m.get(int(t), f"c{t}") for t in toks)

    def _decode_semantic_concept(
            self, cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """语义凝练核心：从矩阵波动解码出"念头所指"的语义概念。

        链路：矩阵状态(_get_compact_state) → concept_decoder.generate →
        概念 token 序列 → 文本。认知≠语言边界：只取短概念标签/短语，
        不越界产长文本（语言表达仍交语言区）。

        L8：矩阵无 concept_decoder / 解码异常 / 空序列 → None（念头回退
        纯行为倾向，零回归）。
        """
        dec = getattr(self, "concept_decoder", None)
        if dec is None or not hasattr(dec, "generate"):
            return None
        try:
            compact = self._get_compact_state().detach().unsqueeze(0)
            token_ids, _ = dec.generate(
                state_condition=compact,
                max_len=int(cfg.get("semantic_max_len", 6)),
                temperature=float(cfg.get("semantic_temperature", 0.8)),
                top_k=int(cfg.get("semantic_top_k", 30)),
            )
            toks = [int(t) for t in token_ids if int(t) not in (0, 5, 6)]
            if not toks:
                return None
            return {"token_ids": toks,
                    "text": self._semantic_tokens_to_text(toks)}
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("语义凝练解码失败(念头): %s", _e)
            return None

    # ---- 主入口 ----

    def generate_thought(self, force: bool = False) -> Dict[str, Any]:
        """生成当前"最优先行为倾向"（念头）——结构化信号，非文本。

        Args:
            force: True 时忽略 p447.enabled（供上层/外部循环显式启用）

        Returns:
            {"enabled", "thoughts": [{label,type,strength,confidence,source}],
             "energy", "reason"}；禁用/异常 → enabled=False（L8 降级）。
        """
        cfg = self._load_thought_config()
        if not force and not cfg.get("enabled", False):
            return {"enabled": False, "thoughts": [], "reason": "disabled"}
        try:
            triggers: List[Dict[str, Any]] = []

            # 1. 记忆触发（回放到记忆才参与）
            m_s, m_label, m_found = self._memory_trigger()
            if m_found:
                triggers.append({
                    "label": m_label, "type": "memory",
                    "strength": m_s, "source": "memory_replay",
                })

            # 2. 认知触发（活性基线，始终参与）
            c_s, c_label = self._cognition_trigger()
            triggers.append({
                "label": c_label, "type": "cognition",
                "strength": c_s, "source": "state_activity",
            })

            # 3. 规则触发（有序度基线，始终参与）
            r_s, r_label = self._rule_trigger()
            triggers.append({
                "label": r_label, "type": "rule",
                "strength": r_s, "source": "order_structure",
            })

            thoughts = self._rank_thoughts(triggers, cfg)

            # 语义凝练（P447 升级）：最高置信度念头附"由波动解码出的语义概念"
            semantic = None
            if cfg.get("semantic_decode", False):
                semantic = self._decode_semantic_concept(cfg)
            if semantic is not None and thoughts:
                _top = thoughts[0]
                _top["semantic"] = semantic
                _top["semantic_label"] = f"concept:{semantic.get('text', '')}"

            energy = 0.0
            sp = getattr(self, "_state_param", None)
            if sp is not None:
                try:
                    energy = float(sp.detach().abs().sum())
                except Exception as e:  # noqa: BLE001 — L8
                    logger.warning("generate_thought 执行失败: %s", e)
                    energy = 0.0
            return {
                "enabled": True,
                "thoughts": thoughts,
                "energy": energy,
                "reason": "ok",
            }
        except Exception as _e:  # noqa: BLE001 — L8
            logger.debug("念头生成失败（跳过）: %s", _e)
            return {"enabled": False, "thoughts": [], "reason": "exception"}
