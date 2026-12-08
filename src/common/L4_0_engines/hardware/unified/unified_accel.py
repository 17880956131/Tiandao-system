# -*- coding: utf-8 -*-
"""统一加速协调层（UnifiedAccelCoordinator）— 三方案合并自动协调后端

背景（用户"三个方案结合在一起，根据系统模型使用情况还有自动协调组织来使用"）：
  此前存在多个散落的加速组件（OpenVINO 推理后端 / NpuAccel 感知 offload /
  DeviceRoleResolver 设备角色 / ComputeBackend 计算后端），各自为政。
  本层把 **三个 NPU/加速接入方案** 合并为一个统一入口，并按三个维度自动协调：

  1. 系统模型使用情况（task_type）：training / inference_decode / inference /
     perception_encode / light_ops → 不同任务走不同后端与设备
  2. 硬件可用性（availability）：NPU / XPU-GPU / CUDA / CPU 实际探测后再选，
     未装/不可用的后端自动跳过（L8 零回归）
  3. 实载运行负载（telemetry）：滑动窗口记录延迟/吞吐，超过降级阈值时
     动态建议重路由（重负载后端 → 更空闲设备）

三方案后端（可用性探测后取最优，未装跳过）：
  - openvino    : OpenVINO Runtime（NPU/GPU/CPU 编译推理，推荐，本机已装）
  - onnxruntime : ONNX Runtime（DirectML EP 走 NPU/GPU；无 DirectML 则 CPU）
  - intel_npu   : Intel NPU Acceleration Library（PyTorch 侧 NPU 模块，未装则跳过）
  - torch       : PyTorch 原生路径（xpu/cuda/mps/cpu，训练主力兜底）

设计原则：
  - 配置驱动：configs/common/hardware/unified_accel.yaml 定义后端/路由/降级/遥测阈值（换机器只改 yaml）
  - 复用不重造：设备探测复用 compute_probe.detect_compute；环境开关用 brand.get_env_var
  - 优雅降级：preferred 有序链取第一个可用，全不可用 → fallback（恒 cpu，L8）
  - 实时自适应：遥测滑动窗口超阈值 → recommend() 建议切后端/设备（不硬切换）
  - 单例：threading.Lock 保护 get_instance()

用法：
    from common.L4_0_engines.hardware.unified import UnifiedAccelCoordinator
    uc = UnifiedAccelCoordinator.get_instance()
    r = uc.resolve("perception_encode")         # → 路由决策（backend/device/降级）
    out = uc.execute("perception_encode", model, input)   # 统一执行（含降级）
    rep = uc.get_activation_report()            # L13 激活报告
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
_logger = logging.getLogger(__name__)

_LOGGER = logging.getLogger("UnifiedAccelCoordinator")

_DEFAULT_CONFIG_PATH = "configs/common/hardware/unified_accel.yaml"

# P327: 优先走配置路由（配置文件已迁移到 configs/hardware/）；
# 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("unified_accel", required=False)
    if _routed:
        _DEFAULT_CONFIG_PATH = _routed
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    _logger.debug("unified_accel 执行失败: %s", e)

# 任务类型白名单（避免配置注入任意字符串触发意外路径）
_TASK_TYPES = ("training", "inference_decode", "inference", "perception_encode",
               "light_ops", "vector_search", "frame_encode", "lif_step")
# 后端白名单（路由决策合法性校验，防配置污染）
# native = C/C++ DLL 加速后端（向量检索/帧队列/SNN，非 torch 模型推理）
_BACKENDS = ("openvino", "onnxruntime", "intel_npu", "torch", "native", "auto")
# 已知设备（route 决策返回值校验用）
_KNOWN_DEVICES = ("npu", "xpu", "cuda", "mps", "cpu", "NPU", "GPU", "CPU",
                  "cpu_fallback", "native_cpu", "native_cuda")


def _load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """加载统一加速配置。L8：失败 → 空配置（协调层保守回退 cpu）。"""
    path = config_path or _DEFAULT_CONFIG_PATH
    try:
        from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
        full = PROJECT_ROOT / path
        if not full.exists():
            full = PROJECT_ROOT / _DEFAULT_CONFIG_PATH
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("_load_config 执行失败: %s", e)
        full = os.path.join(os.path.abspath(os.path.dirname(__file__)), *([".."] * 4), "configs",
                            "unified_accel.yaml")
    try:
        import yaml
        if not os.path.exists(full):
            return {}
        with open(full, "r", encoding="utf-8") as f:
            return (yaml.safe_load(f) or {})
    except Exception as e:  # noqa: BLE001 — L8
        _LOGGER.warning("统一加速配置加载失败(%s)，回退保守 cpu", e)
        return {}


def _env_flag(name: str) -> bool:
    """读取品牌前缀的布尔开关（TIANDAO_NO_NPU / TIANDAO_CPU_ONLY 等）。

    返回 True 表示"开启/禁用"。空/未设置 → False（默认不禁用）。
    """
    try:
        from common.L1_0_definitions.brand import get_env_var
        val = get_env_var(name)
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("_env_flag 执行失败: %s", e)
        val = os.environ.get(f"TIANDAO_{name}")
    if not val:
        return False
    return str(val).strip() in ("1", "true", "True", "yes")


class _BackendProbe:
    """单后端可用性探测（归一化输出）。

    每个后端返回 {"available": bool, "device": Optional[str], "devices": [...],
    "error": Optional[str]}；L8：任何异常 → 不可用，绝不抛。
    """

    def __init__(self, cfg: Dict[str, Any]):
        self._cfg = cfg

    def probe(self, name: str) -> Dict[str, Any]:
        fn = getattr(self, f"_probe_{name}", None)
        if fn is None:
            return {"available": False, "device": None, "devices": [],
                    "error": f"未知后端 {name}"}
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — L8
            return {"available": False, "device": None, "devices": [],
                    "error": f"{type(e).__name__}: {e}"}

    # ── openvino ─────────────────────────────────────────────
    def _probe_openvino(self) -> Dict[str, Any]:
        if _env_flag("NO_OPENVINO"):
            return {"available": False, "device": None, "devices": [],
                    "error": "TIANDAO_NO_OPENVINO=1 已禁用 OpenVINO"}
        try:
            from openvino import Core as _Core
        except ImportError as e:
            _logger.debug("_probe_openvino 执行失败: %s", e)
            try:
                from openvino.runtime import Core as _Core
            except Exception as e:  # noqa: BLE001
                return {"available": False, "device": None, "devices": [],
                        "error": f"openvino import: {e}"}
        try:
            core = _Core()
            if _env_flag("CPU_ONLY"):
                devs = ["CPU"]
            else:
                devs = list(core.available_devices)
                if _env_flag("NO_NPU"):
                    devs = [d for d in devs if "NPU" not in d.upper()]
                if _env_flag("NO_GPU"):
                    devs = [d for d in devs if "GPU" not in d.upper()]
            if not devs:
                return {"available": False, "device": None, "devices": devs,
                        "error": "OpenVINO 无可用设备（被环境开关过滤或为空）"}
            # 与 config 的 fallback_chain 保持一致的设备序：NPU > GPU > CPU
            truth = ["NPU", "GPU", "CPU"]
            chosen = next((d for d in truth if d in [x.upper() for x in devs]
                           and (d not in devs or d in devs)), None)
            # 核心逻辑：按 preference 在 devs 中选第一个可用
            chosen = None
            for want in truth:
                for d in devs:
                    if d.upper() == want:
                        chosen = d
                        break
                if chosen:
                    break
            if not chosen:
                chosen = devs[0]
            return {"available": True, "device": chosen, "devices": devs, "error": None}
        except Exception as e:  # noqa: BLE001 — L8
            return {"available": False, "device": None, "devices": [],
                    "error": f"npu 探测异常: {e}"}

    # ── onnxruntime ──────────────────────────────────────────
    def _probe_onnxruntime(self) -> Dict[str, Any]:
        if _env_flag("NO_ONNXRUNTIME"):
            return {"available": False, "device": None, "devices": [],
                    "error": "TIANDAO_NO_ONNXRUNTIME=1 已禁用 ONNX Runtime"}
        try:
            import onnxruntime as ort
        except Exception as e:  # noqa: BLE001
            return {"available": False, "device": None, "devices": [],
                    "error": f"onnxruntime import: {e}"}
        try:
            providers = ort.get_available_providers()
            want = ["DmlExecutionProvider", "CUDAExecutionProvider",
                    "CPUExecutionProvider"]
            available = [p for p in want if p in providers]
            if not available:
                available = list(providers)
            chosen = available[0] if available else None
            return {"available": bool(chosen), "device": chosen, "devices": available,
                    "error": None if chosen else "onnxruntime 无可用 provider"}
        except Exception as e:  # noqa: BLE001 — L8
            return {"available": False, "device": None, "devices": [],
                    "error": f"onnxruntime probe: {e}"}

    # ── intel_npu ────────────────────────────────────────────
    def _probe_intel_npu(self) -> Dict[str, Any]:
        if _env_flag("NO_INTEL_NPU"):
            return {"available": False, "device": None, "devices": [],
                    "error": "TIANDAO_NO_INTEL_NPU=1 已禁用 Intel NPU 加速库"}
        try:
            import intel_npu_acceleration_library  # noqa: F401
        except Exception as e:  # noqa: BLE001
            return {"available": False, "device": None, "devices": [],
                    "error": f"intel_npu_acceleration_library import: {e}"}
        # 库未暴露统一 probe API，以 import 成功 + 未全局禁用视为可用（保守）
        return {"available": True, "device": "npu", "devices": ["npu"], "error": None}

    # ── native (C/C++ DLL 加速) ──────────────────────────────
    def _probe_native(self) -> Dict[str, Any]:
        """探测 C/C++ native 加速后端（frame_encoder.dll / vector_search.dll / lif_neuron.dll）。

        复用 HardwareCapability 的统一探测结果，不重复扫描。
        L8：任何异常 → 不可用，绝不抛。
        """
        if _env_flag("NO_NATIVE"):
            return {"available": False, "device": None, "devices": [],
                    "error": "TIANDAO_NO_NATIVE=1 已禁用 native 加速"}
        try:
            from common.L3_0_base.hardware.capabilities import scan_hardware
            cap = scan_hardware()
            dlls = []
            if cap.native_vision_dll_available:
                dlls.append("frame_encoder")
            if cap.native_memory_dll_available:
                dlls.append("vector_search")
            if cap.native_snn_dll_available:
                dlls.append("lif_neuron")
            if not dlls:
                return {"available": False, "device": None, "devices": [],
                        "error": "无可用 native DLL（vision/memory/snn 均未编译或不可用）"}
            # 设备标识：有 CUDA 编译器则 native_cuda，否则 native_cpu
            device = "native_cuda" if cap.native_cuda_compiler_available else "native_cpu"
            return {"available": True, "device": device, "devices": dlls, "error": None}
        except Exception as e:  # noqa: BLE001 — L8
            return {"available": False, "device": None, "devices": [],
                    "error": f"native probe: {e}"}

    # ── torch ────────────────────────────────────────────────
    def _probe_torch(self) -> Dict[str, Any]:
        try:
            from common.L2_0_tools.hardware.compute_probe import detect_compute
            info = detect_compute("auto")
        except Exception as e:  # noqa: BLE001 — L8
            return {"available": False, "device": None, "devices": [],
                    "error": f"torch probe: {e}"}
        chosen = info.get("chosen", "cpu")
        devices = list(info.get("devices", {}).keys())
        return {"available": True, "device": chosen, "devices": devices,
                "error": None}


class _TorchEngine:
    """torch 原生执行器：模型迁移到目标设备 → forward。

    xpu/cuda/mps/cpu 均走 PyTorch；用于 training / inference / light_ops。
    L8：目标设备不可用/forward 异常 → 降级，绝不抛。
    """

    def __init__(self):
        self._stats = {"runs": 0, "total_ms": 0.0}

    def run(self, model: Any, input_data: Any, device: str = "cpu") -> Tuple[Any, str, float]:
        import torch
        target = torch.device("cpu") if device in ("cpu", "cpu_fallback") else torch.device(device)
        t0 = time.perf_counter()
        data = input_data
        try:
            if hasattr(model, "to"):
                try:
                    model = model.to(target)
                except Exception as e:  # noqa: BLE001 — 设备迁移失败仍尝试推理（保持原设备）
                    _logger.warning("run 执行失败: %s", e)
                    target = torch.device("cpu")
            # 输入数据与模型保持同设备，避免 xpu/gpu 训练被降级回 cpu
            if hasattr(data, "to"):
                try:
                    data = data.to(target)
                except Exception as e:  # noqa: BLE001 — 保持原设备
                    _logger.warning("run 执行失败: %s", e)
            if hasattr(model, "eval"):
                model.eval()
            with torch.no_grad():
                out = model(data)
        except Exception as e:  # noqa: BLE001 — L8 降级 cpu
            _LOGGER.debug("torch %s 推理降级 cpu: %s", device, e)
            try:
                with torch.no_grad():
                    out = model(input_data)
                device = "cpu"
            except Exception as e2:  # noqa: BLE001
                _LOGGER.warning("torch 推理最终失败: %s", e2)
                return None, "cpu", 0.0
        elapsed = (time.perf_counter() - t0) * 1000.0
        self._stats["runs"] += 1
        self._stats["total_ms"] += elapsed
        return out, device, elapsed


class _OpenVINOEngine:
    """OpenVINO 执行器：torch 模型 → ONNX → 编译到 NPU/GPU/CPU → infer。

    复用 inference.backend 的导出/编译思路（dynamo=False 兼容 LSTM/多输入）。
    L8：编译失败逐级回退 NPU→GPU→CPU，全失败 → 调 torch engine 兜底。
    """

    def __init__(self):
        self._stats = {"runs": 0, "total_ms": 0.0, "compiles": 0}
        self._compiled: Dict[str, Any] = {}
        self._core: Any = None

    def _get_core(self) -> Any:
        if self._core is None:
            try:
                from openvino import Core as _Core
            except ImportError as e:
                _logger.debug("_get_core 执行失败: %s", e)
                from openvino.runtime import Core as _Core
            self._core = _Core()
        return self._core

    def run(self, model: Any, input_data: Any, device: str,
            input_shape: Optional[Tuple] = None, torch_engine: Optional[_TorchEngine] = None,
            opset_version: int = 18) -> Tuple[Any, str, float]:
        import torch
        import numpy as np
        if hasattr(model, "eval"):
            model.eval()
        key = f"{id(model)}:{device}"
        infer = self._compiled.get(key)
        try:
            if infer is None:
                shape = tuple(input_shape) if input_shape else self._infer_shape(model, input_data)
                infer = self._compile(model, shape, device, opset_version)
                self._compiled[key] = infer
                self._stats["compiles"] += 1
            arr = input_data.detach().cpu().numpy() if hasattr(input_data, "detach") else np.asarray(input_data)
            arr = arr.astype(np.float32)
            t0 = time.perf_counter()
            result = infer([arr])
            elapsed = (time.perf_counter() - t0) * 1000.0
            out = next(iter(result.values()))
            self._stats["runs"] += 1
            self._stats["total_ms"] += elapsed
            return np.asarray(out), device, elapsed
        except Exception as e:  # noqa: BLE001 — L8 降级
            _LOGGER.debug("openvino %s 推理失败，回退 torch: %s", device, e)
            if torch_engine is not None:
                return torch_engine.run(model, input_data, "cpu")
            raise

    def _compile(self, model: Any, shape: Tuple, device: str, opset_version: int):
        import torch
        import io
        model.eval()
        dummy = torch.randn(*shape)
        buf = io.BytesIO()
        torch.onnx.export(
            model, dummy, buf, export_params=True, opset_version=opset_version,
            input_names=["input"], output_names=["output"], dynamo=False)
        buf.seek(0)
        core = self._get_core()
        ov_model = core.read_model(buf)
        # 编译级回退：请求设备失败 → 顺延 GPU/CPU
        for dev in self._device_chain(device):
            try:
                return core.compile_model(ov_model, dev)
            except Exception as e:  # noqa: BLE001
                _LOGGER.debug("openvino 编译到 %s 失败: %s", dev, str(e)[:120])
        raise RuntimeError("OpenVINO 所有设备编译失败")

    @staticmethod
    def _infer_shape(model: Any, input_data: Any) -> Tuple:
        import torch
        if hasattr(input_data, "shape"):
            s = tuple(input_data.shape)
        else:
            s = (1, *input_data.shape[1:]) if hasattr(input_data, "ndim") else (1,)
        return s if s and s[0] else (1, *s[1:]) if s else (1,)

    @staticmethod
    def _device_chain(device: str) -> List[str]:
        truth = ["NPU", "GPU", "CPU"]
        if device and device.upper() in ("NPU", "GPU", "CPU"):
            start = device.upper()
        else:
            start = "CPU"
        return [start] + [d for d in truth if d != start]


class _OnnxRuntimeEngine:
    """ONNX Runtime 执行器：torch 模型 → ONNX → session(providers) → infer。

    DirectML/CUDA EP 优先；无加速 EP 则 CPU。L8：异常 → 回退 torch。
    """

    def __init__(self):
        self._stats = {"runs": 0, "total_ms": 0.0}
        self._sessions: Dict[str, Any] = {}
        self._providers: List[str] = []

    def run(self, model: Any, input_data: Any, device: Optional[str] = None,
            input_shape: Optional[Tuple] = None, torch_engine: Optional[_TorchEngine] = None,
            opset_version: int = 14) -> Tuple[Any, str, float]:
        import torch
        import numpy as np
        import onnxruntime as ort
        if not self._providers:
            avail = ort.get_available_providers()
            for want in ("DmlExecutionProvider", "CUDAExecutionProvider",
                         "CPUExecutionProvider"):
                if want in avail:
                    self._providers.append(want)
            self._providers = self._providers[:1] if self._providers else ["CPUExecutionProvider"]
        key = str(id(model))
        session = self._sessions.get(key)
        try:
            if session is None:
                shape = tuple(input_shape) if input_shape else self._infer_shape(model, input_data)
                onnx_bytes = self._export(model, shape, opset_version)
                session = ort.InferenceSession(onnx_bytes, providers=self._providers)
                self._sessions[key] = session
            arr = input_data.detach().cpu().numpy() if hasattr(input_data, "detach") else np.asarray(input_data)
            arr = arr.astype(np.float32)
            name = session.get_inputs()[0].name
            t0 = time.perf_counter()
            outs = session.run(None, {name: arr})
            elapsed = (time.perf_counter() - t0) * 1000.0
            self._stats["runs"] += 1
            self._stats["total_ms"] += elapsed
            return np.asarray(outs[0]), self._providers[0], elapsed
        except Exception as e:  # noqa: BLE001 — L8 降级
            _LOGGER.debug("onnxruntime 推理失败，回退 torch: %s", e)
            if torch_engine is not None:
                return torch_engine.run(model, input_data, "cpu")
            raise

    @staticmethod
    def _export(model: Any, shape: Tuple, opset_version: int) -> bytes:
        import torch
        import io
        model.eval()
        dummy = torch.randn(*shape)
        buf = io.BytesIO()
        torch.onnx.export(model, dummy, buf, export_params=True,
                          opset_version=opset_version,
                          input_names=["input"], output_names=["output"], dynamo=False)
        return buf.getvalue()

    @staticmethod
    def _infer_shape(model: Any, input_data: Any) -> Tuple:
        if hasattr(input_data, "shape"):
            s = tuple(input_data.shape)
        else:
            s = (1,)
        return s or (1,)


class UnifiedAccelCoordinator:
    """统一加速协调层（单例）：三方案合并 + 任务类型/可用性/负载自动路由。

    对外统一入口：
      - resolve(task_type)        → 路由决策（backend/device/降级原因）
      - execute(task_type, model, input, device=None) → 统一执行（含优雅降级）
      - recommend(task_type)      → 实载负载触发的动态重路由建议
      - probe()                   → 三后端可用性探测
      - get_activation_report()   → L13 激活报告
    """

    _instance: Optional["UnifiedAccelCoordinator"] = None
    _lock = threading.Lock()

    def __init__(self, config_path: Optional[str] = None):
        cfg = _load_config(config_path)
        self._cfg: Dict[str, Any] = cfg
        self._enabled: bool = bool(cfg.get("enabled", True))
        self._telemetry_enabled: bool = bool(cfg.get("telemetry", True))
        self._meta: Dict[str, Any] = dict(cfg.get("meta", {}) or {})
        self._backends_cfg: Dict[str, Any] = dict(cfg.get("backends", {}) or {})
        self._routing: Dict[str, Any] = dict(cfg.get("routing", {}) or {})
        self._tele_cfg: Dict[str, Any] = dict(cfg.get("telemetry_config", {}) or {})

        self._probe = _BackendProbe(self._backends_cfg)
        self._availability: Dict[str, Dict[str, Any]] = {}
        self._torch = _TorchEngine()
        self._ov = _OpenVINOEngine()
        self._ort = _OnnxRuntimeEngine()

        # 遥测滑动窗口：backend:device → deque[(ts, latency_ms, throughput)]
        self._telemetry: Dict[str, Any] = {}
        self._tele_lock = threading.Lock()
        self._window = int(self._tele_cfg.get("window", 32) or 32)
        self._degraded_latency_ms = float(self._tele_cfg.get("degraded_latency_ms", 80.0) or 80.0)
        self._degraded_throughput = float(self._tele_cfg.get("degraded_throughput", 200.0) or 200.0)

        self._probe_all()

    # ── 单例 ─────────────────────────────────────────────────
    @classmethod
    def get_instance(cls, config_path: Optional[str] = None) -> "UnifiedAccelCoordinator":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(config_path=config_path)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        with cls._lock:
            cls._instance = None

    # ── 探测 ─────────────────────────────────────────────────
    def probe(self) -> Dict[str, Dict[str, Any]]:
        return {k: dict(v) for k, v in self._availability.items()}

    def _probe_all(self) -> None:
        self._availability = {}
        for name in ("openvino", "onnxruntime", "intel_npu", "torch", "native"):
            bcfg = self._backends_cfg.get(name, {})
            if bcfg.get("enabled", True) is False:
                self._availability[name] = {"available": False, "device": None,
                                            "devices": [], "error": "config disabled"}
                continue
            self._availability[name] = self._probe.probe(name)
        for name, info in self._availability.items():
            _LOGGER.info("统一加速后端 %s: available=%s device=%s error=%s",
                         name, info.get("available"), info.get("device"), info.get("error"))

    def re_probe(self) -> Dict[str, Dict[str, Any]]:
        """运行时重探测（硬件热插拔/沙箱开关变化后调用）。"""
        with self._lock:
            self._probe_all()
        return self.probe()

    # ── 路由 ─────────────────────────────────────────────────
    def resolve(self, task_type: str) -> Dict[str, Any]:
        """按任务类型解析最优后端+设备（preferred 链降级）。

        返回 {"backend", "device", "degraded", "reason", "requested"}。
        恒返回合法值：backend 属 _BACKENDS，device 属 _KNOWN_DEVICES，L8 兜底 cpu。
        """
        task_type = task_type if task_type in _TASK_TYPES else "inference"
        rule = self._routing.get(task_type, {}) or {}
        pref = rule.get("preferred", [])
        fallback = rule.get("fallback", "cpu")
        backend = rule.get("backend", "auto")

        if isinstance(pref, str):
            pref = [pref]

        # 1) 配置声明的 backend 可用性把关
        if backend in _BACKENDS and backend != "auto":
            binfo = self._availability.get(backend, {})
            if not binfo.get("available"):
                # 指定后端不可用 → 走 auto，找任意可用
                backend = "auto"

        # 2) 选 device（按 preferred 链探测）
        chosen_dev, reason = self._pick_device(pref)
        if chosen_dev is not None:
            # 选用后端：优先配置 backend；auto 时选承载该设备的可用后端
            chosen_backend = self._pick_backend_for_device(backend, chosen_dev)
            _LOGGER.debug("路由[%s] → backend=%s device=%s", task_type,
                          chosen_backend, chosen_dev)
            return self._make_decision(task_type, chosen_backend, chosen_dev,
                                       False, None, pref)
        # 3) 全不可用 → fallback（默认 cpu）
        fb = fallback if fallback in _KNOWN_DEVICES else "cpu"
        return self._make_decision(task_type, backend if backend in _BACKENDS else "auto",
                                   fb, True, reason or f"preferred {pref} 均不可用", pref)

    def _pick_device(self, pref: List[str]) -> Tuple[Optional[str], Optional[str]]:
        """按 preferred 有序链选第一个可用设备（复用 compute_probe/后端探测）。"""
        if not pref:
            return None, "无 preferred 设备声明"
        dev_info = self._availability
        for dev in pref:
            if dev in ("cpu", "CPU"):
                return "cpu", None
            if dev in ("NPU", "GPU", "CPU"):
                # 参考 openvino 后端探测结果是否命中
                ov = dev_info.get("openvino", {})
                if dev == "CPU":
                    return "CPU", None
                if ov.get("available") and any(d.upper() == dev for d in ov.get("devices", [])):
                    return dev, None
                continue
            if dev in ("npu", "xpu", "cuda", "mps"):
                try:
                    from common.L2_0_tools.hardware.compute_probe import detect_compute
                    info = detect_compute(dev)
                    if info.get("chosen") == dev and info.get("devices", {}).get(dev, {}).get("available"):
                        return dev, None
                except Exception as e:  # noqa: BLE001 — L8
                    _logger.warning("_pick_device 执行失败: %s", e)
                    continue
            if dev in ("native_cpu", "native_cuda"):
                # native 后端：检查 HardwareCapability 探测到的 DLL 可用性
                native_info = dev_info.get("native", {})
                if native_info.get("available"):
                    actual_dev = native_info.get("device", "native_cpu")
                    # 请求 native_cuda 但实际只有 native_cpu（无 nvcc）→ 跳过，继续降级链
                    if dev == "native_cuda" and actual_dev != "native_cuda":
                        continue
                    return dev, None
                continue
        return None, f"preferred {pref} 均不可用"

    def _pick_backend_for_device(self, backend: str, device: str) -> str:
        """给定设备选承载后端：配置 backend 可用则用之；auto 时按设备匹配。"""
        avail = self._availability
        if backend in _BACKENDS and backend != "auto" and avail.get(backend, {}).get("available"):
            return backend
        # auto / 指定后端不可用：按设备找可用后端
        if device in ("native_cpu", "native_cuda"):
            if avail.get("native", {}).get("available"):
                return "native"
            return "torch"
        if device in ("NPU", "GPU"):
            if avail.get("openvino", {}).get("available"):
                return "openvino"
            if avail.get("onnxruntime", {}).get("available"):
                return "onnxruntime"
            if device == "NPU" and avail.get("intel_npu", {}).get("available"):
                return "intel_npu"
            return "torch"
        if device == "cpu":
            if avail.get("torch", {}).get("available"):
                return "torch"
            return "openvino" if avail.get("openvino", {}).get("available") else "torch"
        # xpu/cuda/mps
        return "torch"

    def _make_decision(self, task_type: str, backend: str, device: str,
                       degraded: bool, reason: Optional[str],
                       pref: List[str]) -> Dict[str, Any]:
        return {
            "task_type": task_type,
            "backend": backend if backend in _BACKENDS else "torch",
            "device": device if device in _KNOWN_DEVICES else "cpu",
            "degraded": degraded,
            "reason": reason,
            "requested": list(pref),
            "available": {k: bool(v.get("available")) for k, v in self._availability.items()},
        }

    def _run_perception_encode(self, model: Any, input_data: Any) -> Tuple[Any, str, float, str]:
        """感知编码：复用系统 NpuAccel（NPU 编译缓存 + 特征编码，不占 GPU 训练算力）。

        NpuAccel 启用且 NPU 可用 → offload 编码返回特征（(B,8,8,8)）；
        NpuAccel 未启用/不可用 → 返回 (None, cpu, 0.0, torch)，调用方回退（L8 零回归）。
        L8：任何异常 → 返回 None，绝不抛。
        """
        try:
            import numpy as np
            from common.L4_0_engines.cognitive.npu_accel import NpuAccel
            npu = NpuAccel.get_instance()
            if npu.enabled and npu.available():
                t0 = time.perf_counter()
                nf = npu.npu_encode(input_data)
                latency = (time.perf_counter() - t0) * 1000.0
                if nf is not None:
                    return np.asarray(nf), deprefix(npu.device), latency, "openvino"
                return None, "cpu", 0.0, "torch"
            return None, "cpu", 0.0, "torch"
        except Exception as e:  # noqa: BLE001 — L8 零回归
            _LOGGER.debug("感知编码 NpuAccel 委托失败，回退调用方: %s", e)
            return None, "cpu", 0.0, "torch"

    # ── 统一执行 ────────────────────────────────────────────
    def execute(self, task_type: str, model: Any, input_data: Any,
                device: Optional[str] = None, input_shape: Optional[Tuple] = None,
                opset_version: int = 18) -> Dict[str, Any]:
        """统一执行：按路由选后端，失败沿后端链优雅降级，恒返回合法结果。

        Returns:
            {"output", "backend", "device", "degraded", "latency_ms",
             "error": Optional[str]}
            output 可能为 None（彻底失败，L8 不抛）。
        """
        decision = self.resolve(task_type)
        backend = decision["backend"]
        dev = device or decision["device"]
        degraded = decision["degraded"]
        error: Optional[str] = None
        out: Any = None
        latency = 0.0
        actual_backend = backend

        try:
            if task_type == "perception_encode":
                out, dev, latency, actual_backend = self._run_perception_encode(model, input_data)
            elif backend == "openvino":
                out, dev, latency = self._ov.run(model, input_data, dev,
                                                 input_shape, self._torch, opset_version)
                actual_backend = "openvino"
            elif backend == "onnxruntime":
                out, dev, latency = self._ort.run(model, input_data, dev,
                                                  input_shape, self._torch, opset_version)
                actual_backend = "onnxruntime"
            elif backend == "intel_npu":
                # 库未统一封装，落回 torch（L8：保守用 torch 路径，不伪报）
                out, dev, latency = self._torch.run(model, input_data, "cpu")
                actual_backend = "torch"
            else:  # torch / auto 默认
                out, dev, latency = self._torch.run(model, input_data, dev)
                actual_backend = "torch"
        except Exception as e:  # noqa: BLE001 — L8 兜底
            degraded = True
            error = f"{type(e).__name__}: {e}"
            _LOGGER.warning("统一执行[%s] 失败(backend=%s): %s", task_type, backend, e)
            try:
                out, dev, latency = self._torch.run(model, input_data, "cpu")
                actual_backend = "torch"
            except Exception as e2:  # noqa: BLE001
                error = f"{error}; torch 兜底失败: {e2}"
                out, dev, latency = None, "cpu", 0.0

        if self._telemetry_enabled:
            self.record_inference(actual_backend, deprefix(dev), latency)
        return {
            "output": out,
            "backend": actual_backend,
            "device": dev,
            "degraded": degraded,
            "latency_ms": round(latency, 3),
            "error": error,
        }

    # ── 遥测 ────────────────────────────────────────────────
    def record_inference(self, backend: str, device: str,
                         latency_ms: float, throughput: Optional[float] = None) -> None:
        """记录一次推理遥测（滑动窗口）。仅内部分发 device，由 run 端记录。"""
        if not self._telemetry_enabled:
            return
        key = f"{backend}:{device}"
        with self._tele_lock:
            win = self._telemetry.setdefault(key, [])
            win.append((time.time(), latency_ms, throughput))
            if len(win) > self._window:
                del win[: len(win) - self._window]

    def recommend(self, task_type: str) -> Dict[str, Any]:
        """实载负载触发的动态重路由建议（不硬切换，仅建议）。

        统计滑动窗口内该任务的近期后端延迟均值：
          - 延迟超阈值 → 建议切回更冷设备/后端（降级）
          - 吞吐不足 → 建议换高吞吐后端
        窗口无数据 → 返回当前路由（无建议）。
        """
        decision = self.resolve(task_type)
        key = f"{decision['backend']}:{decision['device']}"
        with self._tele_lock:
            win = list(self._telemetry.get(key, []))
        if not win:
            return {**decision, "suggested": None, "reason": "无遥测样本，维持当前路由"}
        lat = sum(w[1] for w in win) / len(win)
        thr = [w[2] for w in win if w[2] is not None]
        avg_thr = sum(thr) / len(thr) if thr else None

        suggested = None
        why = "负载正常，维持当前路由"
        if lat > self._degraded_latency_ms:
            suggested = self._next_cooler(decision["backend"], decision["device"])
            why = (f"近期后端延迟均值 {lat:.1f}ms 超阈值 "
                   f"{self._degraded_latency_ms:.1f}ms，建议切 {suggested or '更空闲设备'}")
        elif avg_thr is not None and avg_thr < self._degraded_throughput:
            suggested = self._next_cooler(decision["backend"], decision["device"])
            why = (f"近期后端吞吐 {avg_thr:.1f} 低于阈值 "
                   f"{self._degraded_throughput:.1f}，建议切 {suggested or '更高吞吐后端'}")
        return {
            **decision,
            "avg_latency_ms": round(lat, 3),
            "avg_throughput": round(avg_thr, 3) if avg_thr is not None else None,
            "suggested": suggested,
            "reason": why,
            "samples": len(win),
        }

    def _next_cooler(self, backend: str, device: str) -> Optional[str]:
        """负载过载时建议的下一个更空闲设备/后端（NPU→GPU→CPU 基调）。"""
        truth = ["NPU", "CPU"]
        if device in ("NPU", "GPU", "xpu", "cuda"):
            return "CPU"
        if device in ("xpu", "cuda"):
            return "CPU"
        return None

    def backend(self, task_type: str) -> Dict[str, Any]:
        """便捷：返回该任务应使用的后端对象（供调用方自行 drving）。"""
        decision = self.resolve(task_type)
        return {"backend": decision["backend"], "device": decision["device"],
                "torch": self._torch, "openvino": self._ov,
                "onnxruntime": self._ort}

    def clear_model_cache(self, model: Any = None) -> None:
        """清除编译缓存（训练更新权重后调用，强制下次推理重新编译）。

        openvino/onnxruntime 均按模型对象缓存已编译产物；训练原位更新
        权重后 id 不变会导致缓存陈旧，故提供此方法显式失效。

        Args:
            model: 指定清除该模型的缓存；None 则清空全部（保守兜底）。
        """
        if model is None:
            self._ov._compiled.clear()
            self._ort._sessions.clear()
            return
        key_prefix = f"{id(model)}:"
        self._ov._compiled = {k: v for k, v in self._ov._compiled.items()
                              if not k.startswith(key_prefix)}
        self._ort._sessions.pop(id(model), None)

    # ── L13 激活报告 ─────────────────────────────────────────
    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "UnifiedAccelCoordinator",
            "enabled": self._enabled,
            "telemetry": self._telemetry_enabled,
            "meta": dict(self._meta),
            "backends": {k: dict(v) for k, v in self._availability.items()},
            "routing": dict(self._routing),
            "telemetry_config": dict(self._tele_cfg),
            "telemetry_enabled": self._telemetry_enabled,
            "telemetry_window": self._window,
            "degraded_latency_ms": self._degraded_latency_ms,
            "degraded_throughput": self._degraded_throughput,
            "routes": {
                t: self.resolve(t) for t in _TASK_TYPES
            },
        }


def deprefix(device: str) -> str:
    """设备字符串归一化（去掉 unify 前缀/小写化，供遥测 key 稳定）。"""
    if not device:
        return "cpu"
    return str(device).lower()


__all__ = ["UnifiedAccelCoordinator"]
