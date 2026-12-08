# -*- coding: utf-8 -*-
"""
认知边界级联（Cognitive Boundary Cascade）— 跨设备算力池 V2 · L9 能力边界机制

用户关切（§3.10 设计，哲学中枢）："变化是认知的边界，认知是思维的边界，思维是
语言的边界。如果他的认知没有到的话，他的思维对这块的信息处理，也就说不出来。"

层级链（级联受限传递）：
  变化（外部世界）→ 认知边界（感知覆盖域）
  认知（覆盖域）  → 思维边界（可处理连接域）
  思维（处理域）  → 语言边界（可表达表述域）
  认知未及 → 思维不处理 → 语言表达不出（"说不出来"是级联结果，不是语言层缺陷）

模型内映射（复用 §3.9 认知指纹三通道 + 共享语义空间）：
  认知边界 = 概念覆盖域：用户交互/表述覆盖的概念集合 vs 全局概念空间
  思维边界 = connection_bias 只在覆盖域内有效
  语言边界 = linguistic_shift 只在可处理域内有效（边界外无映射 → 表达不出来）

级联行为契约（联动 P56 幻觉率——边界外不编造）：
  输入概念落在认知边界内 → 正常思维处理 + 正常语言表达
  输入概念落在认知边界外 → 级联受限：
    ① 诚实承认（"这块超出我的认知范围"）——不编造（联动 P56）
    ② 或借用群体基底（共享语义空间）间接理解——"接通整合"的价值所在

边界扩展路径（认知边界的可成长性）：
  群体基底接入 → 为未及概念提供间接锚点 → 认知边界渐进扩展
  主线训练/知识回流 → 新概念进入覆盖域 → 边界外推
  认知指纹三通道持续观测 → 边界随交互自适应

L8：任何异常 → 最保守行为（标记为边界内正常处理，不 crash）。
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("CognitiveBoundaryCascade")


class CognitiveBoundaryCascade:
    """认知边界级联：概念覆盖域检测 + 级联受限行为契约 + 边界扩展"""

    def __init__(self, global_concepts: Optional[List[str]] = None,
                 user_id: str = "default"):
        self.user_id = user_id
        # 全局概念空间（群体侧，主线共享语义空间提供；本地用注入/默认集合）
        self.global_concepts: Set[str] = set(str(c).strip() for c in (global_concepts or []))
        # 覆盖域：per-concept 状态（"known" 直接回流 / "anchored" 群体基底间接锚点）
        self._coverage: Dict[str, str] = {}
        self._activation = {"ok": True, "loaded": True,
                            "modules": {"coverage": "concept-set",
                                        "gate": "cascade-contract"},
                            "known": 0, "anchored": 0}

    # ── 概念归一 ──

    @staticmethod
    def _norm(concepts: Optional[List[str]]) -> List[str]:
        if not concepts:
            return []
        return [str(c).strip() for c in concepts if str(c).strip()]

    # ── 覆盖域管理 ──

    def register_knowledge(self, concepts: Optional[List[str]],
                           anchored: bool = False) -> int:
        """知识回流/群体基底接入：概念进入覆盖域。

        anchored=False → 直接已知（主线知识回流，边界外推）
        anchored=True  → 群体基底间接锚点（可理解但需经共享语义空间）
        """
        cs = self._norm(concepts)
        added = 0
        for c in cs:
            state = "anchored" if anchored else "known"
            if self._coverage.get(c) != state:
                self._coverage[c] = state
                added += 1
        self._activation["known"] = sum(1 for v in self._coverage.values() if v == "known")
        self._activation["anchored"] = sum(1 for v in self._coverage.values() if v == "anchored")
        return added

    def boundary_of(self, concepts: Optional[List[str]]) -> Tuple[List[str], List[str], List[str]]:
        """边界检测：概念 → (known, anchored, unknown)（已知/间接锚定/未及）。"""
        known, anchored, unknown = [], [], []
        for c in self._norm(concepts):
            st = self._coverage.get(c)
            if st == "known":
                known.append(c)
            elif st == "anchored":
                anchored.append(c)
            else:
                unknown.append(c)
        return known, anchored, unknown

    def coverage_ratio(self) -> float:
        """覆盖域占比（known+anchored vs 全局概念空间）。"""
        if not self.global_concepts:
            return 0.0
        hit = sum(1 for c in self.global_concepts if c in self._coverage)
        return hit / len(self.global_concepts)

    # ── 级联受限行为契约（联动 P56：边界外不编造） ──

    def gate(self, concepts: Optional[List[str]], via_group_baseline: bool = True) -> Dict[str, Any]:
        """级联受限：输入概念 → 行为策略。

        返回：
          {"limited": bool, "strategy": "normal"|"honest_ack"|"group_anchor",
           "known": [...], "anchored": [...], "unknown": [...],
           "cascade": "认知未及 → 思维不处理 → 语言表达不出"（limited 时）}
        """
        known, anchored, unknown = self.boundary_of(concepts)
        limited = bool(unknown)
        if not limited:
            strategy = "normal"
            message = None
        elif via_group_baseline:
            # ② 借用群体基底间接理解（共享语义空间提供锚点）
            strategy = "group_anchor"
            message = ("概念 {} 超出个体覆盖域，经群体基底间接理解（连接偏好未覆盖）"
                       .format("、".join(unknown[:5])))
        else:
            # ① 诚实承认——不编造（联动 P56 幻觉率：如实反映）
            strategy = "honest_ack"
            message = "这块超出我的认知范围" if self._cover_honest_text() else None
        return {
            "limited": limited,
            "strategy": strategy,
            "known": known,
            "anchored": anchored,
            "unknown": unknown,
            "message": message,
            "cascade": "认知未及 → 思维不处理 → 语言表达不出" if limited else "边界内 → 正常处理",
        }

    @staticmethod
    def _cover_honest_text() -> bool:
        return True

    # ── 边界扩展 ──

    def expand(self, concepts: Optional[List[str]], via_group: bool = True) -> Dict[str, Any]:
        """边界扩展：把未及概念纳入覆盖域。

        via_group=True  → 群体基底间接锚点（anchored，可经共享语义空间理解）
        via_group=False → 直接回流（known，主线知识回流/训练）
        """
        cs = self._norm(concepts)
        added = self.register_knowledge(cs, anchored=via_group)
        return {"added": added, "concepts": cs,
                "route": "group_anchor" if via_group else "knowledge_reflow"}

    def get_activation_report(self) -> Dict[str, Any]:
        return dict(self._activation)


__all__ = ["CognitiveBoundaryCascade"]
