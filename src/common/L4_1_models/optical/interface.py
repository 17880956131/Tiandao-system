# -*- coding: utf-8 -*-
"""
光学计算加速器抽象基类 — 光-电混合计算插件接口
===============================================

为 Tiandao 系统提供光学计算插件化接入能力。
任何光学加速器（D2NN、光子计算、光互连）实现此接口即可接入系统。

设计原则:
  - 插件化: 光芯可热插拔，不耦合电子模块
  - 统一接口: forward/backward 与 PyTorch nn.Module 风格一致
  - 硬件抽象: 仿真模式 vs 真实光芯模式透明切换
  - 天盾集成: 光学指纹验证(物理不可克隆)

角色对应:
  IOpticalAccelerator → 天网感知前端 / 世界模型加速器 / 天兵边缘推理
  optical_fingerprint  → 天矛/天盾硬件认证
"""

from __future__ import annotations
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.optical.mode_types import OpticalMode

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import logging
_logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError as e:
    _logger.debug("interface 执行失败: %s", e)
    _HAS_TORCH = False


if _HAS_TORCH:
    class _OpticalPhaseBase(nn.Module, BaseModule):
        """torch 可用时的组合基类（nn.Module 提供参数注册/优化器收集能力）"""
else:
    class _OpticalPhaseBase(BaseModule):
        """torch 不可用时退化为纯 BaseModule（行为与改造前一致）"""


class OpticalPhase(_OpticalPhaseBase):
    """[P444-torch化 2026-10-01] _phase 已注册 nn.Parameter（可微相位，
    phase_tensor 提供 autograd 路径）；update 仍为手动梯度步（模拟反传）；
    phase/discrete_phase/complex_transmittance 保持 numpy 兼容 d2nn 仿真；
    未接入 unified_training

    光学相位 — 封装 D2NN 的可学习相位参数（[P444] 原 numpy 模拟原型）

    对标 torch.nn.Parameter，但支持:
      - 2π 周期约束（物理相位天然周期）
      - 离散相位等级（2^n 级量化，对应光刻精度）
      - 制造误差建模（物理不可克隆性的来源，始终为 numpy，不 torch 化）

    torch 可用时:
      - ``_phase`` 为 ``nn.Parameter``，被 ``parameters()/named_parameters()`` 收集
      - ``phase_tensor`` 属性返回可微张量，供 torch 光路 forward 消费获得 autograd
      - ``phase/discrete_phase/complex_transmittance`` 仍返回 numpy ndarray/复数，
        保证 d2nn_simulator 等 numpy 光路消费方零改动
    torch 不可用时:
      - 整体退化为纯 numpy 实现，行为与改造前完全一致
    """

    def __init__(self, shape: Tuple[int, ...], phase_levels: int = 256,
                 init_scale: float = 1.0):
        if _HAS_TORCH:
            # nn.Module 初始化必须在任何 nn.Parameter 赋值之前完成
            nn.Module.__init__(self)

        self._shape = shape
        self._phase_levels = phase_levels

        # 制造误差 (物理不可克隆性的来源) — 始终为 numpy，不 torch 化
        self._fabrication_error = np.random.normal(0, 0.02, shape).astype(np.float32)

        # 模拟光学反传的梯度缓冲（numpy，物理伴随后向建模）
        self._grad = np.zeros(shape, dtype=np.float32)

        if _HAS_TORCH:
            # 可训练相位参数：被 nn.Module.parameters() 自动收集
            self._phase = nn.Parameter(
                torch.tensor(
                    np.random.uniform(0, 2 * np.pi, shape),
                    dtype=torch.float32,
                )
            )
        else:
            # 随机初始化相位 [0, 2π)（无 torch 降级路径，与改造前一致）
            self._phase = np.random.uniform(0, 2 * np.pi, shape).astype(np.float32)

    @property
    def phase(self) -> np.ndarray:
        """获取当前相位（含制造误差）— 返回 numpy ndarray，兼容 d2nn 光路仿真

        torch 可用时从 nn.Parameter detach 出 numpy；不可用时返回原 numpy。
        """
        if _HAS_TORCH:
            return self._phase.detach().cpu().numpy() + self._fabrication_error
        return self._phase + self._fabrication_error

    @phase.setter
    def phase(self, value: np.ndarray):
        v = np.asarray(value) % (2 * np.pi)
        if _HAS_TORCH:
            # 不替换 Parameter 对象，原地写回 data，保持注册关系
            with torch.no_grad():
                self._phase.data.copy_(
                    torch.as_tensor(v, dtype=self._phase.dtype,
                                    device=self._phase.device)
                )
        else:
            self._phase = v

    @property
    def phase_tensor(self):
        """可微相位张量 — 供 torch 光路 forward 消费以获得 autograd。

        - torch 可用: 返回 ``self._phase``（nn.Parameter，可 backward）
        - torch 不可用: 返回 None（调用方自行降级）
        """
        if not _HAS_TORCH:
            return None
        return self._phase

    @property
    def discrete_phase(self) -> np.ndarray:
        """离散化相位 — 对应光刻精度（始终 numpy）"""
        levels = self._phase_levels
        epsilon = 2 * np.pi / levels
        raw = self.phase % (2 * np.pi)
        quantized = np.round(raw / epsilon) * epsilon
        return quantized % (2 * np.pi)

    @property
    def complex_transmittance(self) -> np.ndarray:
        """复透射率 t = exp(j*φ) — 光的完整传播描述（始终 numpy 复数）"""
        phi = self.discrete_phase
        return np.exp(1j * phi)

    @property
    def grad(self) -> np.ndarray:
        return self._grad

    def set_grad(self, grad: np.ndarray):
        self._grad = grad

    def update(self, lr: float):
        """梯度下降更新（模拟光学反向传播）— 手动梯度步，非 autograd

        torch 可用时在 no_grad 下原地更新 nn.Parameter 并取模 2π；
        autograd 可微能力由 phase_tensor 被光路 forward 消费时提供。
        """
        if _HAS_TORCH:
            with torch.no_grad():
                g = torch.as_tensor(
                    self._grad, dtype=self._phase.dtype,
                    device=self._phase.device,
                )
                # torch % 与 numpy % 同语义：结果符号跟随除数(2π>0)，落在 [0,2π)
                self._phase.copy_((self._phase - lr * g) % (2 * np.pi))
        else:
            self._phase -= lr * self._grad
            self._phase = self._phase % (2 * np.pi)

    @property
    def fabrication_error(self) -> np.ndarray:
        return self._fabrication_error

    @property
    def optical_fingerprint(self) -> str:
        """光学指纹 — 基于制造误差的硬件唯一ID

        用于天矛/天盾: 验证系统是否运行在授权硬件上。
        即使是同一设计的两个光芯，制造误差不同 → 指纹不同。
        """
        import hashlib
        data = (self._fabrication_error * 1000).astype(np.int16).tobytes()
        return hashlib.sha256(data).hexdigest()[:16]


class IOpticalAccelerator(ABC, BaseModule):
    """光学计算加速器抽象基类

    任何光学加速器实现此接口即可接入 Tiandao 系统:
      forward(x)   → 光路前向传播
      backward(grad_output) → 光学梯度反向传播
      verify_hardware() → 天盾硬件指纹验证
      reset()       → 重置光学状态

    用法:
      class MyD2NN(IOpticalAccelerator):
          def forward(self, x):
              # 通过角谱传播模拟光路
              ...
    """

    def __init__(self, name: str = "optical_accelerator",
                 mode: OpticalMode = OpticalMode.SIMULATION,
                 wavelength_nm: float = 532.0,  # 绿光 532nm
                 pixel_size_um: float = 8.0,     # 8μm 像素
                 num_layers: int = 5):
        self.name = name
        self.mode = mode
        self.wavelength_nm = wavelength_nm
        self.pixel_size_um = pixel_size_um
        self.num_layers = num_layers

        # 制造误差图谱（光学加密的基础）
        self._error_map: Optional[np.ndarray] = None
        self._generate_error_map()

        # 统计
        self._forward_count = 0
        self._total_flops_equivalent: float = 0.0

    def _generate_error_map(self):
        """生成制造误差图谱 (物理不可克隆)"""
        self._error_map = np.random.normal(0, 0.01, (128, 128)).astype(np.float32)

    @abstractmethod
    def forward(self, input_field: np.ndarray) -> np.ndarray:
        """光学前向传播

        Args:
            input_field: 输入光场 (H, W) 或 (C, H, W)，复振幅或实振幅

        Returns:
            output_field: 输出光场，经多层衍射后的结果
        """
        pass

    @abstractmethod
    def backward(self, grad_output: np.ndarray) -> Dict[str, np.ndarray]:
        """光学梯度反向传播

        通过伴随方法计算各层相位的梯度。
        在仿真模式下等价于自动微分，在硬件模式下通过波前传感器测量。

        Returns:
            gradients: {"layer_0": grad, "layer_1": grad, ...}
        """
        pass

    @abstractmethod
    def compute_optical_forward(self, input_field: np.ndarray,
                                 num_layers: Optional[int] = None) -> List[np.ndarray]:
        """逐层计算光场传播（用于可视化 + 诊断）

        Returns:
            field_at_each_layer: [input, after_layer_0, after_layer_1, ..., output]
        """
        pass

    def verify_hardware(self) -> Tuple[bool, str]:
        """天盾硬件指纹验证

        基于制造误差的光学指纹，验证当前光芯是否与授权设备匹配。

        Returns:
            (verified, fingerprint)
        """
        if self.mode != OpticalMode.HARDWARE:
            return True, "simulation_mode"

        fingerprint = self.hardware_fingerprint
        stored = self._stored_fingerprint()

        if stored and fingerprint != stored:
            return False, f"指纹不匹配: {fingerprint[:8]}!={stored[:8]}"
        if stored is None:
            # 首次验证，存储指纹
            self._set_stored_fingerprint(fingerprint)
        return True, fingerprint

    @property
    def hardware_fingerprint(self) -> str:
        """硬件指纹 — 基于制造误差的光学签名"""
        if self._error_map is not None:
            import hashlib
            data = (self._error_map * 10000).astype(np.int16).tobytes()
            return hashlib.sha256(data).hexdigest()[:16]
        return "unknown"

    def reset(self):
        """重置光学状态"""
        self._forward_count = 0
        self._total_flops_equivalent = 0.0

    def estimate_energy_saving(self,
                                electronic_flops: float) -> Dict[str, float]:
        """估算光学加速相对于电子计算节省的能耗

        D2NN 的理论能耗: 仅激光光源 + 被动衍射 (无电子乘加)
        电子计算能耗: ~10 pJ/MAC (7nm) ~ 100 pJ/MAC (28nm)

        Returns:
            {energy_ratio, co2_saved_per_hour, ...}
        """
        optical_energy_per_op = 0.01  # pJ (仅激光功耗 / 并行操作数)
        electronic_energy_per_op = 10.0  # pJ

        optical_total = optical_energy_per_op * electronic_flops
        electronic_total = electronic_energy_per_op * electronic_flops
        ratio = electronic_total / max(optical_total, 1e-12)

        return {
            "energy_ratio": min(ratio, 1000.0),
            "optical_total_pJ": optical_total,
            "electronic_total_pJ": electronic_total,
            "flops_equivalent": electronic_flops,
            "wavelength_nm": self.wavelength_nm,
        }

    def _stored_fingerprint(self) -> Optional[str]:
        """获取已存储的硬件指纹"""
        return None  # 子类可覆盖

    def _set_stored_fingerprint(self, fp: str):
        """存储硬件指纹"""
        pass  # 子类可覆盖

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode.value,
            "wavelength_nm": self.wavelength_nm,
            "pixel_size_um": self.pixel_size_um,
            "num_layers": self.num_layers,
            "forward_count": self._forward_count,
            "flops_equivalent": round(self._total_flops_equivalent, 2),
            "fingerprint": self.hardware_fingerprint[:8],
        }


__all__ = [
    "IOpticalAccelerator", "OpticalPhase", "OpticalMode",
]
