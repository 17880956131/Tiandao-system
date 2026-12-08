# -*- coding: utf-8 -*-
"""
InferenceKernelBackend — 推理算子后端抽象（基因式预留）
=========================================================

背景（P87x 对照 DeepInfer 2026-10-20 开源审计）：
  DeepInfer 的算子层（FlashMLA 注意力 / DeepGEMM 矩阵乘 / DeepEP 专家通信）
  针对 NVIDIA SM100 / 华为昇腾 950 专项优化。本项目当前硬件（笔记本 CPU/XPU）
  无法使用这些内核——但接口必须在：**基因可以不表达，但不代表基因没有**。
  未来硬件到位时，在注册表挂上对应实现即自动激活，无需重构推理引擎。

设计原则（规则 E 配置驱动 / 规则 Q 诚实——不写假算子）：
  1. 抽象接口：attention / gemm / expert_parallel 三个内核族
  2. 当前实现：std（标准 PyTorch 透传——诚实回退，不冒充专项加速）
  3. 探测逻辑：按硬件能力探测可用后端（SM100→flashmla、昇腾→deepgemm/deepep）
  4. 注册表：未来专项内核实现注册后，probe 命中硬件即自动选择（现在不注册=不表达）

创建时间：2026-10-22
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


# ── 内核族常量（基因式预留的"基因名"）──
KERNEL_FAMILY_ATTENTION = "attention"
KERNEL_FAMILY_GEMM = "gemm"
KERNEL_FAMILY_EXPERT_PARALLEL = "expert_parallel"

# 已知的专项后端（未来实现注册用——现在不注册=不表达，但名字和契约在）
KNOWN_BACKENDS = {
    "std": "标准 PyTorch（当前硬件回退）",
    "flashmla": "FlashMLA 注意力内核（NVIDIA SM100，DeepInfer 2025-02 开源）",
    "deepgemm": "DeepGEMM FP8 矩阵乘内核（DeepSeek-V3 训练/推理，2025-02 开源）",
    "deepep": "DeepEP 专家并行通信库（MoE all-to-all，2025-06 开源）",
}


@dataclass
class KernelBackendStatus:
    """当前算子后端状态（诊断用——/api/system/status 可暴露）。"""

    active: str = "std"
    available: Dict[str, bool] = field(default_factory=dict)
    hardware_hint: str = "cpu/xpu"
    note: str = "标准 PyTorch 算子（无专项内核——硬件未达 SM100/昇腾 950）"


class InferenceKernelBackend:
    """推理算子后端抽象（基因式预留）。

    用法：
      backend = InferenceKernelBackend(cfg)
      backend.probe()              # 探测硬件 → 选择可用后端（现在恒 std）
      fn = backend.dispatch("attention")   # 取内核调用点（现在=标准透传）
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        self.cfg = cfg or {}
        self.requested = str(self.cfg.get("kernel_backend", "auto"))  # auto/std/未来专项名
        self._registry: Dict[str, Dict[str, Callable]] = {}  # family -> {name: impl}
        self.status = KernelBackendStatus()
        self._probed = False

    # ── 注册表（未来专项内核挂载点——现在只有 std）──
    def register(self, family: str, name: str, impl: Callable) -> None:
        """注册一个内核实现（未来 FlashMLA/DeepGEMM/DeepEP 实现调用此方法挂载）。"""
        self._registry.setdefault(family, {})[name] = impl
        logger.info("[KBackend] 内核注册: family=%s name=%s（基因已挂载，未表达）", family, name)

    def _register_std(self) -> None:
        """注册标准透传实现（当前唯一表达——诚实回退）。"""
        self.register(KERNEL_FAMILY_ATTENTION, "std", self._std_attention)
        self.register(KERNEL_FAMILY_GEMM, "std", self._std_gemm)
        self.register(KERNEL_FAMILY_EXPERT_PARALLEL, "std", self._std_ep)

    # ── 标准实现（透传 PyTorch——不是假加速，是真实回退）──
    @staticmethod
    def _std_attention(query: Any, key: Any, value: Any, **kw: Any) -> Any:
        """标准注意力（模型自带实现优先；此透传供未来内核分发对照）。"""
        import torch.nn.functional as F
        return F.scaled_dot_product_attention(query, key, value, **kw)

    @staticmethod
    def _std_gemm(a: Any, b: Any, **kw: Any) -> Any:
        """标准矩阵乘（DeepGEMM 的未来替换点）。"""
        import torch
        return torch.matmul(a, b, **kw)

    @staticmethod
    def _std_ep(dispatch: Any, **kw: Any) -> Any:
        """专家并行通信（单机无 EP——透传原调度；DeepEP 的未来替换点）。"""
        return dispatch

    # ── 硬件探测（基因表达的条件判断）──
    def probe(self) -> KernelBackendStatus:
        """探测硬件能力 → 选择激活后端。

        现在：本机无 SM100/昇腾 950 → 恒 std（诚实）。
        未来：检测到对应硬件 + 注册表已挂实现 → 自动切换（表达）。
        """
        if self._probed:
            return self.status
        self._register_std()
        avail = {}
        try:
            import torch
            if torch.cuda.is_available():
                cap = torch.cuda.get_device_capability(0)
                avail["flashmla"] = cap[0] >= 9  # SM90+/SM100 才有 FlashMLA 契约（实现未挂载）
                avail["deepgemm"] = cap[0] >= 9
                self.status.hardware_hint = "cuda sm_%d%d" % cap
            else:
                avail["flashmla"] = False
                avail["deepgemm"] = False
        except Exception as e:  # noqa: BLE001
            logger.warning("[KBackend] 硬件探测降级: %s", e)
            avail = {"flashmla": False, "deepgemm": False}
        avail["deepep"] = False  # 单机无专家并行通信域
        self.status.available = avail

        # 激活选择：请求专项但不可用 → 诚实回退 std + 提示
        if self.requested != "auto" and self.requested != "std":
            if avail.get(self.requested, False):
                # 硬件到位 + 已注册（未来）→ 激活；现在即便硬件到位也无实现 → 回退
                if self._registry.get("attention", {}).get(self.requested) is not None:
                    self.status.active = self.requested
                    self.status.note = "专项内核已表达（%s）" % KNOWN_BACKENDS.get(self.requested, self.requested)
                else:
                    self.status.active = "std"
                    self.status.note = ("请求 %s 但实现未挂载（基因存在未表达）——回退标准算子"
                                        % self.requested)
            else:
                self.status.active = "std"
                self.status.note = "请求 %s 但硬件不可用——回退标准算子" % self.requested
        else:
            self.status.active = "std"
            self.status.note = "标准 PyTorch 算子（硬件未达 SM100/昇腾 950——专项内核基因已预留）"
        self._probed = True
        logger.info("[KBackend] 激活=%s 可用=%s", self.status.active, avail)
        return self.status

    # ── 分发（推理引擎调用点——现在恒 std，未来硬件激活自动切专项）──
    def dispatch(self, family: str) -> Callable:
        """取指定内核族的激活实现。"""
        if not self._probed:
            self.probe()
        fam = self._registry.get(family, {})
        impl = fam.get(self.status.active) or fam.get("std")
        if impl is None:
            raise KeyError("[KBackend] 内核族 %s 无可用实现（应注册 std）" % family)
        return impl

    def get_status(self) -> Dict[str, Any]:
        """状态（供巡检/status 接口）。"""
        if not self._probed:
            self.probe()
        return {
            "active": self.status.active,
            "available": self.status.available,
            "hardware_hint": self.status.hardware_hint,
            "note": self.status.note,
            "requested": self.requested,
        }


# ── 模块级单例（供推理引擎/调度器复用——与训练引擎单例同链）──
_KERNEL_BACKEND_SINGLETON: Optional[InferenceKernelBackend] = None


def get_kernel_backend(cfg: Optional[Dict[str, Any]] = None) -> InferenceKernelBackend:
    """获取推理算子后端单例（配置驱动——auto 探测/指定后端）。"""
    global _KERNEL_BACKEND_SINGLETON
    if _KERNEL_BACKEND_SINGLETON is None:
        _KERNEL_BACKEND_SINGLETON = InferenceKernelBackend(cfg)
        _KERNEL_BACKEND_SINGLETON.probe()
    return _KERNEL_BACKEND_SINGLETON
