# -*- coding: utf-8 -*-
"""
[P223] 阶段异构精度调度 Mixin — 对齐 DeepSeek V4.1-Flash Prefill/Decode 算力分配

设计依据（DeepSeek V4.1 信息瓶颈原理，见 P223 专项文档）：
  - Prefill 阶段（理解/建表征）：自然语言/代码/日志先验冗余极高（熵率约 1~2 bit/词），
    输入编码本质是把高维高冗余输入映射到紧凑表征，目标仅"保留充分统计量"
    → 激进量化（q4）+ 稀疏注意力（小计算足够提取特征、建立拓扑依赖）。
  - Decode 阶段（生成）：自回归生成是离散步进的马尔可夫决策过程，单步准确率关键，
    一步逻辑滑坡（写错符号/变量名）后续彻底偏离
    → 高精度（fp16）+ 全注意力（高容量激活压制幻觉）。

配置驱动：phase_cfg 由装配方传入（yaml/配置文件），缺省使用 DEFAULT_PHASE_POLICY。
挂载方式：MiniCPMPatternsEngine(PhaseAdaptiveMixin)（P168 Mixin 模式，主类仅加导入与继承，
不向主类文件堆积新方法；本 Mixin 全惰性初始化，向后兼容无参实例化）。
"""


from typing import Any, Dict, Optional

__all__ = ["PhaseAdaptiveMixin"]


class PhaseAdaptiveMixin:
    """阶段异构精度调度 — Prefill 低计算档 / Decode 高精度档"""

    # 默认阶段策略（缺省配置，体现 DeepSeek V4.1 非对称算力分配）
    DEFAULT_PHASE_POLICY: Dict[str, Dict[str, Any]] = {
        "prefill": {
            "quant_level": "q4",       # 激进量化：高冗余输入→紧凑表征
            "sparse": True,            # 稀疏注意力：小计算足够
            "hybrid_mode": "sparse",   # 混合注意力模式
            "reason": "信息瓶颈：输入高冗余，保留充分统计量即可",
        },
        "decode": {
            "quant_level": "fp16",     # 全精度：单步准确率关键
            "sparse": False,           # 全注意力：压制幻觉
            "hybrid_mode": "linear",   # 线性注意力档
            "reason": "马尔可夫决策：逻辑滑坡会彻底偏离，需高容量激活",
        },
    }

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # 惰性初始化：不依赖主类 __init__ 调用链
        super().__init__(*args, **kwargs)

    # ── 惰性初始化 ──────────────────────────────────────
    def _init_phase_adaptive(self, phase_cfg: Optional[Dict[str, Any]] = None) -> None:
        """由主类 __init__ 显式调用（P168 模式），注入配置并初始化状态。"""
        self._phase_cfg_override = phase_cfg
        self._current_phase = "prefill"
        self._phase_applied_at = 0
        self._phase_init_done = True

    def _ensure_phase_adaptive(self) -> None:
        """惰性兜底：即使主类未显式调用 _init_phase_adaptive 也可用。"""
        if not getattr(self, "_phase_init_done", False):
            self._init_phase_adaptive(getattr(self, "_phase_cfg_override", None))

    # ── 策略解析 ────────────────────────────────────────
    def resolve_phase_policy(self, phase: str = "prefill") -> Dict[str, Any]:
        """解析指定推理阶段的计算策略。

        优先使用装配方传入的 phase_cfg 覆盖项；未知阶段回退 decode 保守档
        （宁可多算，不可因低精度导致生成滑坡）。
        """
        self._ensure_phase_adaptive()
        cfg = self._phase_cfg_override or self.DEFAULT_PHASE_POLICY
        policy = cfg.get(phase)
        if policy is None:
            policy = cfg.get("decode") or self.DEFAULT_PHASE_POLICY["decode"]
            policy = dict(policy)
            policy["phase"] = phase
            policy["fallback"] = True
        else:
            policy = dict(policy)
            policy["phase"] = phase
            policy["fallback"] = False
        return policy

    def apply_phase_policy(self, phase: str = "prefill") -> Dict[str, Any]:
        """应用阶段策略：记录当前阶段并返回该阶段计算档位。

        供推理管线在 Prefill/Decode 切换点调用，实现
        "Prefill 走量化/稀疏低计算，Decode 走全精度"的异构调度。
        """
        self._ensure_phase_adaptive()
        policy = self.resolve_phase_policy(phase)
        self._current_phase = phase
        self._phase_applied_at += 1
        return policy

    @property
    def current_phase(self) -> str:
        self._ensure_phase_adaptive()
        return self._current_phase

    @property
    def phase_adaptive_stats(self) -> Dict[str, Any]:
        self._ensure_phase_adaptive()
        return {
            "current_phase": self._current_phase,
            "applied_count": self._phase_applied_at,
            "prefill": self.resolve_phase_policy("prefill"),
            "decode": self.resolve_phase_policy("decode"),
        }
