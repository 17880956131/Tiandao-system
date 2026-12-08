# -*- coding: utf-8 -*-
r"""
[P213] 硬件抽象层 — 设备适配器

设计原则 (用户要求):
  - 顶层机制是统一的、一体的, 不关心硬件
  - 硬件差异由底层抽象层处理
  - 笔记本和服务器同一套机制, 自适应硬件

架构:
  顶层 (机制层)                    底层 (硬件层)
  ┌──────────────────────┐         ┌──────────────────────┐
  │ XPUBFloat16Manager   │ ──→    │ DeviceAdapter         │
  │ - 只说"启用混合精度"  │         │ - 检测 XPU/CUDA/CPU   │
  │ - 不关心具体硬件      │ ←──    │ - 返回正确的 autocast │
  │ - 统一接口            │         │ - 返回正确的 device   │
  └──────────────────────┘         └──────────────────────┘

用法:
  adapter = DeviceAdapter()
  adapter.detect()  # 自动检测硬件

  # 顶层机制不关心硬件, 只调用统一接口
  with adapter.autocast():  # 自动选择 XPU/CUDA/CPU 的 autocast
      output = model(input)

  tensor = adapter.to_device(tensor)  # 自动选择设备
"""
from __future__ import annotations

import logging
import contextlib
from typing import Any, Optional, Callable

logger = logging.getLogger(__name__)


class DeviceAdapter:
    """[P213] 硬件抽象层 — 隔离硬件差异

    顶层机制 (XPUBFloat16Manager / ContextLifecycleManager / 等) 不关心硬件,
    只调用本类的统一接口。硬件差异 (XPU/CUDA/CPU) 被隔离在本类内部。

    自适应:
      - 有 Intel Arc GPU → XPU + bfloat16
      - 有 NVIDIA GPU → CUDA + bfloat16
      - 只有 CPU → CPU + fp32 (无混合精度)
      - 服务器 (多 GPU) → 同一套接口, 底层自动扩展
    """

    _instance: Optional["DeviceAdapter"] = None

    @classmethod
    def get_instance(cls) -> "DeviceAdapter":
        """单例模式 — 全局唯一设备适配器"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._device_type: str = "cpu"      # cpu / xpu / cuda
        self._device_name: str = "cpu"      # cpu / xpu:0 / cuda:0
        self._autocast_fn: Optional[Callable] = None
        self._dtype: Any = None             # torch.bfloat16 / torch.float16 / None
        self._detected: bool = False
        self._torch_module = None
        # [P404] 全局设备强制开关 — 从配置读，其他7个硬件检测入口不许自己检测！
        self._force_device: str = "auto"    # auto / cpu / xpu / cuda

    def detect(self) -> bool:
        """[P213] 自动检测可用硬件 (一次性)

        顶层机制只需调用此方法, 不关心检测了什么硬件

        [P404] 先从配置读设备选择！如果配置文件里有设备选择，就用配置里的！
        如果配置文件里没有，再自己检测硬件（兜底）！

        Returns:
            bool: True 如果有可用 GPU (XPU 或 CUDA)
        """
        if self._detected:
            return self._device_type != "cpu"

        try:
            import torch
            self._torch_module = torch

            # [P404] 第一步：从配置读全局设备强制开关！
            # 这是唯一的设备决策入口！其他7个硬件检测入口不许自己检测！
            try:
                from common.L3_0_base.config.config_router import load_yaml_config
                cfg = load_yaml_config("device_manager")
                self._force_device = cfg.get("force_device", "auto")
                logger.info("[P404] DeviceAdapter: 全局设备强制开关 = %s", self._force_device)
            except Exception as e:
                logger.debug("[P404] 读 device_manager 配置失败，用默认值 auto: %s", e)

            # [P404] 如果 force_device 被设置了，就直接用它，不再自己检测！
            if self._force_device == "cpu":
                self._device_type = "cpu"
                self._device_name = "cpu"
                self._autocast_fn = None
                self._dtype = None
                self._detected = True
                logger.info("[P404] DeviceAdapter: 强制使用 CPU（配置指定）")
                return False

            if self._force_device == "xpu":
                if hasattr(torch, "xpu") and torch.xpu.is_available():
                    self._device_type = "xpu"
                    self._device_name = "xpu:0"
                    self._autocast_fn = torch.xpu.amp.autocast
                    self._dtype = torch.bfloat16
                    self._detected = True
                    logger.info("[P404] DeviceAdapter: 强制使用 XPU（配置指定）")
                    return True
                else:
                    logger.warning("[P404] 配置要求 XPU 但不可用，回退到 CPU")
                    self._device_type = "cpu"
                    self._device_name = "cpu"
                    self._detected = True
                    return False

            if self._force_device == "cuda":
                if torch.cuda.is_available():
                    self._device_type = "cuda"
                    self._device_name = "cuda:0"
                    self._autocast_fn = torch.cuda.amp.autocast
                    self._dtype = torch.bfloat16
                    self._detected = True
                    logger.info("[P404] DeviceAdapter: 强制使用 CUDA（配置指定）")
                    return True
                else:
                    logger.warning("[P404] 配置要求 CUDA 但不可用，回退到 CPU")
                    self._device_type = "cpu"
                    self._device_name = "cpu"
                    self._detected = True
                    return False

            # [P404] force_device=auto 时，才自己检测（兜底）
            # 笔记本 (Arc 130T) → XPU
            # 服务器 (NVIDIA) → CUDA
            # 无 GPU → CPU
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                self._device_type = "xpu"
                self._device_name = "xpu:0"
                # [P404] 如果 torch.xpu.amp 不存在，就不设 autocast_fn
                if hasattr(torch.xpu, "amp"):
                    self._autocast_fn = torch.xpu.amp.autocast
                    self._dtype = torch.bfloat16
                else:
                    self._autocast_fn = None
                    self._dtype = None
                    logger.info("[P404] torch.xpu.amp 不存在，XPU 用 fp32 模式")
                self._dtype = torch.bfloat16
                logger.info("[P213] DeviceAdapter: XPU 检测到 (Intel Arc)")
            elif torch.cuda.is_available():
                self._device_type = "cuda"
                self._device_name = "cuda:0"
                self._autocast_fn = torch.cuda.amp.autocast
                self._dtype = torch.bfloat16
                logger.info("[P213] DeviceAdapter: CUDA 检测到 (NVIDIA)")
            else:
                self._device_type = "cpu"
                self._device_name = "cpu"
                self._autocast_fn = None  # CPU 无 autocast
                self._dtype = None
                logger.info("[P213] DeviceAdapter: CPU 模式 (无 GPU)")

            self._detected = True
            return self._device_type != "cpu"

        except Exception as e:
            logger.warning("[P213] DeviceAdapter 检测失败: %s", e)
            self._device_type = "cpu"
            self._device_name = "cpu"
            self._detected = True
            return False

    @contextlib.contextmanager
    def autocast(self, dtype: Any = None):
        """[P213] 统一混合精度上下文 — 顶层机制不关心硬件

        顶层只需:
            with adapter.autocast():
                output = model(input)

        底层自动:
            - XPU → torch.xpu.amp.autocast(dtype=bfloat16)
            - CUDA → torch.cuda.amp.autocast(dtype=bfloat16)
            - CPU → 空上下文 (无混合精度)
        """
        if not self._detected:
            self.detect()

        if self._autocast_fn is not None:
            use_dtype = dtype or self._dtype
            with self._autocast_fn(dtype=use_dtype):
                yield
        else:
            # CPU 模式: 无 autocast, 空上下文
            yield

    def to_device(self, tensor_or_module: Any, name: Optional[str] = None) -> Any:
        """[P213] 统一设备移动 — 顶层不关心具体设备

        底层自动:
            - XPU → tensor.to("xpu")
            - CUDA → tensor.to("cuda")
            - CPU → 不移动

        [P502] GPU 组件门控：当参数是模块（含 parameters）且目标是 GPU 时，
        搬显存前经 GpuCohortScheduler 排队（acquire_and_wait 阻塞等配额，
        超限排队、超时降级 CPU），防止组件一次性全搬 GPU 致 OOM。
        - name 缺省时按模块类自动命名（id 后缀保证唯一）。
        - 纯 tensor / 未启用调度器 / CPU 设备 → 直接搬（不门控）。
        """
        if not self._detected:
            self.detect()

        if self._device_type == "cpu":
            return tensor_or_module  # CPU 不移动

        device_str = self._device_type  # "xpu" 或 "cuda"
        # [P502] 模块（含 parameters）才门控；tensor/标量 直接搬
        if not hasattr(tensor_or_module, "parameters"):
            try:
                return tensor_or_module.to(device_str)
            except Exception as e:
                logger.warning("[P213] 设备移动失败: %s", e)
                return tensor_or_module
        # 模块搬移经调度器排队门控
        return self._move_gated(tensor_or_module, name, device_str)

    def _move_gated(self, module: Any, name: Optional[str], device_str: str,
                    timeout: float = 300.0) -> Any:
        """经调度器排队拿配额后搬 GPU；超时/无调度器 → 降级或直接搬。"""
        gate_name = name or self._auto_gpu_name(module)
        try:
            from common.L4_0_engines.hardware.gpu_component_gate import (
                move_module_to_gpu as _gate,
            )
            return _gate(module, gate_name, device_str, timeout=timeout)
        except Exception as e:  # noqa: BLE001 — 门控异常不阻塞搬移
            logger.warning("[P502] GPU门控搬移异常(%s)，直接搬: %s", gate_name, e)
            try:
                return module.to(device_str)
            except Exception as e2:
                logger.warning("[P213] 设备移动失败: %s", e2)
                return module

    def _auto_gpu_name(self, module: Any) -> str:
        """模块自动命名（id 后缀保证调度器内唯一）。"""
        return f"{module.__class__.__name__}@{id(module) % 10 ** 6}"

    def move_module(self, module: Any, name: Optional[str] = None,
                    device: Optional[str] = None) -> Any:
        """显式算力组件门控（P502 泛化）：传自定义唯一 name + 目标设备池 gpu/cpu/npu。

        - device 未指定：用当前设备类型；CPU 模式透传（不强制排队，保护现有运行）。
        - device 显式指定（如 'cpu'/'npu'）：经对应设备池 acquire_and_wait 排队。
        """
        if not self._detected:
            self.detect()
        target = device or (self._device_type if self._device_type != "cpu" else None)
        if target is None:
            return module  # CPU 且未显式指定设备 → 透传
        from common.L4_0_engines.hardware.gpu_component_gate import move_compute
        return move_compute(module, name, target)

    def move_out(self, name: str) -> None:
        """释放 GPU 配额回馈池（P502）。"""
        try:
            from common.L4_0_engines.hardware.gpu_component_gate import release_gpu
            release_gpu(name)
        except Exception as e:
            logger.debug("move_out 操作失败: %s", e)

    def get_device_name(self) -> str:
        """获取设备名称 (cpu / xpu:0 / cuda:0)"""
        if not self._detected:
            self.detect()
        return self._device_name

    def get_device_type(self) -> str:
        """获取设备类型 (cpu / xpu / cuda)"""
        if not self._detected:
            self.detect()
        return self._device_type

    def is_gpu_available(self) -> bool:
        """是否有 GPU (XPU 或 CUDA)"""
        if not self._detected:
            self.detect()
        return self._device_type != "cpu"

    def get_dtype(self) -> Any:
        """获取当前精度类型 (torch.bfloat16 / None)"""
        if not self._detected:
            self.detect()
        return self._dtype

    def get_generator(self, seed: int = 42):
        """[P404] 统一创建 generator

        所有的地方都从这里读 generator！不要每个地方都自己创建！

        Args:
            seed: 随机种子

        Returns:
            torch.Generator: 在正确设备上创建的 generator
        """
        if not self._detected:
            self.detect()

        import torch
        if self._device_type == "xpu":
            gen = torch.Generator("xpu")
            gen.manual_seed(seed)
            logger.debug("[P404] 创建 XPU generator")
            return gen
        elif self._device_type == "cuda":
            gen = torch.Generator("cuda")
            gen.manual_seed(seed)
            logger.debug("[P404] 创建 CUDA generator")
            return gen
        else:
            gen = torch.Generator("cpu")
            gen.manual_seed(seed)
            logger.debug("[P404] 创建 CPU generator")
            return gen

    def get_stats(self) -> dict:
        """获取统计"""
        if not self._detected:
            self.detect()
        return {
            "device_type": self._device_type,
            "device_name": self._device_name,
            "dtype": str(self._dtype) if self._dtype else "fp32",
            "autocast_available": self._autocast_fn is not None,
            "gpu_available": self.is_gpu_available(),
        }
