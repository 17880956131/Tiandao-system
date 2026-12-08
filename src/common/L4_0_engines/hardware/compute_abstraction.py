# -*- coding: utf-8 -*-
"""ComputeAbstractionLayer (CAL) — 算力抽象层（P120 阶段三）

统一设备接口：compute.place(tensor, requirement)
后端适配：XPU / CUDA / CPU / NPU
能力匹配：显存/FP16/算子支持/PCIe带宽
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

# P327：路径集中在 config_router.py 路由表，此处仅作路由不可用时的降级值
_DEFAULT_CONFIG_PATH = (
    Path(__file__).parent.parent.parent.parent.parent
    / "configs" / "common" / "hardware" / "compute_capability_registry.yaml"
)


class ComputeAbstractionLayer:
    """算力抽象层（P120）"""

    def __init__(self, config_path: Optional[str] = None):
        self._config = self._load_config(config_path)
        self._devices: Dict[str, Dict[str, Any]] = self._config.get("devices", {})
        self._scheduling = self._config.get("scheduling", {})
        self._active_devices: Dict[str, torch.device] = {}
        self._init_active_devices()

    def _load_config(self, config_path: Optional[str] = None) -> Dict[str, Any]:
        try:
            import yaml
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("[P120] 加载设备能力注册表失败: %s", e)
            return {}

        # 显式传入的路径优先级最高
        if config_path is not None and Path(str(config_path)).exists():
            try:
                with open(str(config_path), "r", encoding="utf-8") as f:
                    return yaml.safe_load(f) or {}
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("[P120] 加载设备能力注册表失败: %s", e)
                return {}

        # P327：优先走配置路由表；路由不可用则回退到 _DEFAULT_CONFIG_PATH
        config_path = str(_DEFAULT_CONFIG_PATH)  # 默认用原来的路径
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path("compute_capability_registry", required=False)
            if routed:
                config_path = routed  # 路由成功就用路由的
        except Exception as e:  # noqa: BLE001 — L8：路由失败就用原来的路径（向后兼容）
            logger.debug("_load_config 执行失败: %s", e)

        try:
            if Path(str(config_path)).exists():
                with open(str(config_path), "r", encoding="utf-8") as f:
                    return yaml.safe_load(f) or {}
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("[P120] 加载设备能力注册表失败: %s", e)
        return {}

    def _init_active_devices(self):
        for name, cfg in self._devices.items():
            if cfg.get("status") != "active":
                continue
            backend = cfg.get("backend", "cpu")
            device_id = cfg.get("device_id", 0)
            try:
                if backend == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
                    self._active_devices[name] = torch.device(f"xpu:{device_id}")
                    logger.info("[P120] 设备 %s 就绪: xpu:%d", name, device_id)
                elif backend == "cuda" and torch.cuda.is_available():
                    self._active_devices[name] = torch.device(f"cuda:{device_id}")
                    logger.info("[P120] 设备 %s 就绪: cuda:%d", name, device_id)
                elif backend == "cpu":
                    self._active_devices[name] = torch.device("cpu")
                    logger.info("[P120] 设备 %s 就绪: cpu", name)
            except Exception as e:
                logger.warning("[P120] 设备 %s 初始化失败: %s", name, e)

    def place(self, tensor: torch.Tensor, requirement: str = "default") -> torch.device:
        default_device_name = self._scheduling.get("default_device", "intel_arc_130t")
        default_device = self._active_devices.get(default_device_name, torch.device("cpu"))

        preprocess_cfg = self._scheduling.get("preprocess_offload", {})
        if preprocess_cfg.get("enabled", False):
            offload_tasks = preprocess_cfg.get("offload_tasks", [])
            if requirement in offload_tasks:
                target_name = preprocess_cfg.get("target_device", "cpu_primary")
                target_device = self._active_devices.get(target_name)
                if target_device is not None:
                    return target_device

        best_device = default_device
        best_priority = 999
        for name, device in self._active_devices.items():
            cfg = self._devices.get(name, {})
            best_for = cfg.get("best_for", [])
            not_for = cfg.get("not_for", [])
            priority = cfg.get("priority", 99)
            if requirement in not_for:
                continue
            if requirement in best_for and priority < best_priority:
                best_device = device
                best_priority = priority

        return best_device

    def move_to(self, tensor: torch.Tensor, requirement: str = "default") -> torch.Tensor:
        target_device = self.place(tensor, requirement)
        if tensor.device != target_device:
            return tensor.to(target_device)
        return tensor

    def get_active_devices(self) -> Dict[str, torch.device]:
        return dict(self._active_devices)


_cal_instance: Optional[ComputeAbstractionLayer] = None


def get_cal() -> ComputeAbstractionLayer:
    global _cal_instance
    if _cal_instance is None:
        _cal_instance = ComputeAbstractionLayer()
    return _cal_instance


# ═══════════════════════════════════════════════════════════════════
# 硬件后端驱动 API 抽象（P502-v8：引擎侧硬件算子/驱动依赖通用化）
# ───────────────────────────────────────────────────────────────────
# 目标：引擎代码不再直调 torch.xpu.* / torch.cuda.* / openvino 等驱动
#    API——全部收敛到 BackendAdapter 体系，统一走 get_backend_api()。
#   - 驱动依赖（hasattr/is_available/device_count/get_device_properties/
#     empty_cache/synchronize/memory）只存在于各后端适配器内部；
#   - 引擎侧调用 is_available()/empty_cache()/get_properties() 等统一接口；
#   - L8 自护：任何驱动异常 → 适配器返回保守值，绝不抛。
# ═══════════════════════════════════════════════════════════════════

class BackendAdapter:
    """单后端驱动 API 适配器基类——统一接口，驱动细节由子类实现。

    引擎侧统一通过 get_backend_api(name) 获取实例，禁止直调驱动。
    """

    name = "cpu"

    def is_available(self) -> bool:
        return True

    def device(self, idx: int = 0) -> Optional[torch.device]:
        return torch.device("cpu")

    def device_count(self) -> int:
        return 1

    def get_properties(self, idx: int = 0) -> Dict[str, Any]:
        return {"name": "CPU", "total_memory": 0, "index": idx}

    def empty_cache(self) -> None:
        """释放驱动侧缓存（CPU 无操作）"""

    def synchronize(self) -> None:
        """驱动侧同步（CPU 无操作）"""

    def memory_usage(self) -> Dict[str, Any]:
        return {"device": self.name, "allocated_gb": 0.0, "reserved_gb": 0.0}

    def to(self, tensor: torch.Tensor, idx: int = 0) -> torch.Tensor:
        if tensor.device != torch.device("cpu"):
            return tensor.to("cpu")
        return tensor

    def summary(self) -> Dict[str, Any]:
        props = self.get_properties()
        return {
            "backend": self.name,
            "available": self.is_available(),
            "device": str(self.device()) if self.is_available() else None,
            "count": self.device_count() if self.is_available() else 0,
            "name": props.get("name"),
            "memory_gb": round(
                (props.get("total_memory") or 0) / 1024 ** 3, 1),
        }


class XPUBackendAdapter(BackendAdapter):
    """Intel Arc / 核显（PyTorch XPU 后端，Level Zero 驱动）"""

    name = "xpu"

    def is_available(self) -> bool:
        try:
            return bool(getattr(torch, "xpu", None) and torch.xpu.is_available())
        except Exception as e:
            logger.debug("is_available 执行失败: %s", e)
            return False

    def device(self, idx: int = 0) -> Optional[torch.device]:
        if not self.is_available():
            return None
        return torch.device(f"xpu:{idx}")

    def device_count(self) -> int:
        if not self.is_available():
            return 0
        try:
            return int(torch.xpu.device_count())
        except Exception as e:
            logger.warning("device_count 执行失败: %s", e)
            return 0

    def get_properties(self, idx: int = 0) -> Dict[str, Any]:
        if not self.is_available():
            return {"name": "xpu-unavailable", "total_memory": 0, "index": idx}
        try:
            p = torch.xpu.get_device_properties(idx)
            return {
                "name": getattr(p, "name", f"Intel XPU {idx}"),
                "total_memory": int(getattr(p, "total_memory", 0)),
                "index": idx,
            }
        except Exception as e:
            logger.debug("get_properties 执行失败: %s", e)
            return {"name": "xpu-unavailable", "total_memory": 0, "index": idx}

    def empty_cache(self) -> None:
        try:
            if self.is_available():
                torch.xpu.empty_cache()
        except Exception as e:
            logger.debug("empty_cache 执行失败: %s", e)

    def synchronize(self) -> None:
        try:
            if self.is_available():
                torch.xpu.synchronize()
        except Exception as e:
            logger.warning("synchronize 执行失败: %s", e)

    def memory_usage(self) -> Dict[str, Any]:
        try:
            if self.is_available():
                return {
                    "device": self.name,
                    "allocated_gb": round(torch.xpu.memory_allocated() / 1024 ** 3, 3),
                    "reserved_gb": round(torch.xpu.memory_reserved() / 1024 ** 3, 3),
                }
        except Exception as e:
            logger.warning("memory_usage 执行失败: %s", e)
        return {"device": self.name, "allocated_gb": 0.0, "reserved_gb": 0.0}

    def to(self, tensor: torch.Tensor, idx: int = 0) -> torch.Tensor:
        if not self.is_available():
            return tensor
        target = torch.device(f"xpu:{idx}")
        if tensor.device != target:
            return tensor.to(target)
        return tensor


class CUDABackendAdapter(BackendAdapter):
    """NVIDIA GPU（PyTorch CUDA 后端，驱动 API 统一封装）"""

    name = "cuda"

    def is_available(self) -> bool:
        try:
            return bool(torch.cuda.is_available())
        except Exception as e:
            logger.debug("is_available 执行失败: %s", e)
            return False

    def device(self, idx: int = 0) -> Optional[torch.device]:
        if not self.is_available():
            return None
        return torch.device(f"cuda:{idx}")

    def device_count(self) -> int:
        if not self.is_available():
            return 0
        try:
            return int(torch.cuda.device_count())
        except Exception as e:
            logger.warning("device_count 执行失败: %s", e)
            return 0

    def get_properties(self, idx: int = 0) -> Dict[str, Any]:
        if not self.is_available():
            return {"name": "cuda-unavailable", "total_memory": 0, "index": idx}
        try:
            p = torch.cuda.get_device_properties(idx)
            return {
                "name": getattr(p, "name", f"CUDA {idx}"),
                "total_memory": int(getattr(p, "total_memory", 0)),
                "index": idx,
            }
        except Exception as e:
            logger.debug("get_properties 执行失败: %s", e)
            return {"name": "cuda-unavailable", "total_memory": 0, "index": idx}

    def empty_cache(self) -> None:
        try:
            if self.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            logger.debug("empty_cache 执行失败: %s", e)

    def synchronize(self) -> None:
        try:
            if self.is_available():
                torch.cuda.synchronize()
        except Exception as e:
            logger.warning("synchronize 执行失败: %s", e)

    def memory_usage(self) -> Dict[str, Any]:
        try:
            if self.is_available():
                return {
                    "device": self.name,
                    "allocated_gb": round(torch.cuda.memory_allocated() / 1024 ** 3, 3),
                    "reserved_gb": round(torch.cuda.memory_reserved() / 1024 ** 3, 3),
                }
        except Exception as e:
            logger.warning("memory_usage 执行失败: %s", e)
        return {"device": self.name, "allocated_gb": 0.0, "reserved_gb": 0.0}

    def to(self, tensor: torch.Tensor, idx: int = 0) -> torch.Tensor:
        if not self.is_available():
            return tensor
        target = torch.device(f"cuda:{idx}")
        if tensor.device != target:
            return tensor.to(target)
        return tensor


class MPSBackendAdapter(BackendAdapter):
    """Apple Metal（torch MPS 后端）"""

    name = "mps"

    def is_available(self) -> bool:
        try:
            return bool(getattr(torch.backends, "mps", None)
                        and torch.backends.mps.is_available())
        except Exception as e:
            logger.debug("is_available 执行失败: %s", e)
            return False

    def device(self, idx: int = 0) -> Optional[torch.device]:
        if not self.is_available():
            return None
        return torch.device("mps")

    def device_count(self) -> int:
        return 1 if self.is_available() else 0

    def get_properties(self, idx: int = 0) -> Dict[str, Any]:
        if not self.is_available():
            return {"name": "mps-unavailable", "total_memory": 0, "index": idx}
        return {"name": "Apple MPS", "total_memory": 0, "index": idx}

    def to(self, tensor: torch.Tensor, idx: int = 0) -> torch.Tensor:
        if not self.is_available():
            return tensor
        target = torch.device("mps")
        if tensor.device != target:
            return tensor.to(target)
        return tensor


class CPUBackendAdapter(BackendAdapter):
    """CPU（torch 原生，永可用的兜底后端）"""

    name = "cpu"

    def is_available(self) -> bool:
        return True

    def device(self, idx: int = 0) -> Optional[torch.device]:
        return torch.device("cpu")

    def device_count(self) -> int:
        return 1

    def get_properties(self, idx: int = 0) -> Dict[str, Any]:
        try:
            import platform
            return {"name": platform.processor() or "CPU",
                    "total_memory": 0, "index": idx}
        except Exception as e:
            logger.warning("get_properties 执行失败: %s", e)
            return {"name": "CPU", "total_memory": 0, "index": idx}

    def to(self, tensor: torch.Tensor, idx: int = 0) -> torch.Tensor:
        if tensor.device != torch.device("cpu"):
            return tensor.to("cpu")
        return tensor


# 后端注册表（驱动依赖收敛点：新增硬件后端只需在此注册适配器）
_BACKEND_REGISTRY: Dict[str, Any] = {
    "xpu": XPUBackendAdapter,
    "cuda": CUDABackendAdapter,
    "mps": MPSBackendAdapter,
    "cpu": CPUBackendAdapter,
}

# 探测顺序（GPU 优先；可被配置覆盖——与 unified_accel fallback_chain 对齐）
_DEFAULT_BACKEND_ORDER = ("xpu", "cuda", "mps", "cpu")

_adapters: Dict[str, BackendAdapter] = {}


def get_backend_api(name: str) -> BackendAdapter:
    """获取后端驱动 API 适配器（引擎侧唯一入口，禁止直调驱动）。

    未知后端/驱动异常 → 降级 cpu 适配器（L8 自护，不抛）。
    """
    global _adapters
    key = str(name).lower().strip()
    if key in _adapters:
        return _adapters[key]
    cls = _BACKEND_REGISTRY.get(key, CPUBackendAdapter)
    adapter = cls()
    _adapters[key] = adapter
    return adapter


def available_backends() -> Dict[str, bool]:
    """列出全部已注册后端的可用性（引擎侧探测统一入口）。"""
    return {name: get_backend_api(name).is_available()
            for name in _BACKEND_REGISTRY}


def best_backend(prefer_gpu: bool = True) -> str:
    """按探测顺序返回最优可用后端名（cpu 兜底）。"""
    order = _DEFAULT_BACKEND_ORDER if prefer_gpu else ("cpu",)
    for name in order:
        if get_backend_api(name).is_available():
            return name
    return "cpu"


def reset_backend_apis() -> None:
    """清空适配器缓存（测试隔离用）"""
    global _adapters
    _adapters = {}


__all__ = [
    "ComputeAbstractionLayer",
    "get_cal",
    "BackendAdapter",
    "get_backend_api",
    "available_backends",
    "best_backend",
    "reset_backend_apis",
]
