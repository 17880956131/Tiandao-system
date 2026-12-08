from __future__ import annotations
import os
import multiprocessing
import platform
import logging
from common.L1_0_definitions.brand import get_logger
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

_logger = get_logger("hardware_capabilities")

_HARDWARE_INITIALIZED = False
_CAPABILITY_SNAPSHOT: Optional["HardwareCapability"] = None


@dataclass
class HardwareCapability:
    cpu: Dict[str, Any] = field(default_factory=dict)
    ram_gb: float = 0.0
    ram_available_gb: float = 0.0
    disk_free_gb: float = 0.0
    disk_total_gb: float = 0.0

    pytorch_version: Optional[str] = None
    pytorch_device: str = "cpu"
    cuda_available: bool = False
    cuda_device_count: int = 0
    cuda_device_names: List[str] = field(default_factory=list)

    openvino_available: bool = False
    openvino_devices: List[str] = field(default_factory=list)
    npu_available: bool = False

    # [2026-10-02] Native 加速层能力探测 — 统一检测编译器与已编译共享库，
    # 供 L4_1_models.native/* 各模块决定是否激活。无 CUDA/GPU 时 lif_neuron.cu
    # 等不可用，自动降级到 Python 实现，避免"有源码但跑不起来"的死代码。
    native_cpp_compiler_available: bool = False      # g++/clang++/cl 是否可用
    native_cpp_compiler_name: Optional[str] = None   # 编译器名称
    native_cuda_compiler_available: bool = False     # nvcc 是否可用
    native_vision_dll_available: bool = False        # frame_encoder.dll 是否已编译
    native_memory_dll_available: bool = False        # vector_search.dll 是否已编译
    native_snn_dll_available: bool = False           # lif_neuron.dll 是否已编译（需 nvcc）
    native_accel_overall: bool = False               # 任一 native 模块可用

    # [2026-08-18] Intel XPU（Arc 独显/核显，PyTorch XPU 后端）——与
    # compute_probe.detect_compute 的 xpu→cuda→mps→cpu 降级链保持同一设备视图，
    # 杜绝"core 走 scan_hardware(cpu) + 组件走 detect_compute(xpu)"的设备分裂。
    xpu_available: bool = False
    xpu_device_count: int = 0
    xpu_device_names: List[str] = field(default_factory=list)

    # [P603] Apple MPS（跨平台 GPU 通用化探测；非 Apple 平台恒 False）
    mps_available: bool = False

    camera_available: bool = False
    camera_resolution: str = ""

    selected_backend: str = "cpu"
    thread_limit: int = 4
    max_workers: int = 2

    checks: List[Dict[str, Any]] = field(default_factory=list)
    issues: List[Dict[str, str]] = field(default_factory=list)
    overall: str = "unknown"
    available: 'Any' = None
    details: 'Any' = None
    name: 'Any' = None

    # [P144] OSAL增强字段 — 操作系统抽象层的完整硬件信息和自适应配置
    osal_available: bool = False
    osal_platform: Optional[Dict[str, Any]] = None
    osal_hardware: Optional[Any] = None  # HardwareInfo对象
    osal_adaptive_config: Optional[Any] = None  # AdaptiveConfig对象
    osal_run_mode: str = "standard"
    osal_d_model: int = 128
    osal_num_layers: int = 1
    osal_num_heads: int = 4
    osal_primary_device: str = "cpu"
    osal_gpu_info: Optional[Dict[str, Any]] = None
    osal_sensor_info: Optional[Dict[str, Any]] = None
    osal_network_info: Optional[Dict[str, Any]] = None
    osal_power_info: Optional[Dict[str, Any]] = None

    # [P196] 移动端探测字段 — 电池/温度/IMU/GPS/光线/接近传感器
    mobile_available: bool = False          # 是否移动载体（有电池/移动传感器）
    mobile_battery_percent: float = -1.0    # 电池电量（-1=无电池）
    mobile_is_charging: bool = False
    mobile_temperature_c: float = 0.0       # 电池温度
    mobile_power_mode: str = "ac"           # ac / battery / low_power
    mobile_imu: Optional[Dict[str, Any]] = None      # 加速度计+陀螺仪
    mobile_gps: Optional[Dict[str, Any]] = None      # 位置
    mobile_light: Optional[Dict[str, Any]] = None    # 光线传感器
    mobile_proximity: Optional[Dict[str, Any]] = None  # 接近传感器
    mobile_touchscreen: bool = False
    mobile_sensors_detail: Optional[Dict[str, Any]] = None


def _probe_osal(cap: HardwareCapability):
    """[P144] 使用OS抽象层扫描硬件，补充增强信息"""
    try:
        from common.L3_0_base.os_abstraction import get_os_adapter
        osal = get_os_adapter()

        # 平台信息
        platform_info = osal.get_platform_info()
        cap.osal_platform = {
            "os_type": platform_info.os_type,
            "os_version": platform_info.os_version,
            "arch": platform_info.arch,
            "carrier_type": platform_info.carrier_type,
            "python_version": platform_info.python_version,
            "is_gui_available": platform_info.is_gui_available,
        }

        # 硬件扫描
        hw = osal.scan_hardware()
        cap.osal_hardware = hw

        # 自适应配置
        adaptive = osal.generate_adaptive_config(hw)
        cap.osal_adaptive_config = adaptive
        cap.osal_run_mode = adaptive.run_mode
        cap.osal_d_model = adaptive.d_model
        cap.osal_num_layers = adaptive.transformer_layers
        cap.osal_num_heads = adaptive.transformer_heads
        cap.osal_primary_device = adaptive.primary_device

        # GPU信息增强
        if hw.gpus:
            gpu = hw.gpus[0]
            cap.osal_gpu_info = {
                "name": gpu.name,
                "vendor": gpu.vendor,
                "memory_mb": gpu.memory_mb,
                "driver_version": gpu.driver_version,
                "is_available": gpu.is_available,
            }
            # 如果现有探测没找到GPU但OSAL找到了，补充信息
            if not cap.cuda_available and not cap.xpu_available and gpu.is_available:
                if gpu.vendor == "intel":
                    cap.xpu_available = True
                    cap.xpu_device_count = 1
                    cap.xpu_device_names = [gpu.name]
                elif gpu.vendor == "nvidia":
                    cap.cuda_available = True
                    cap.cuda_device_count = 1
                    cap.cuda_device_names = [gpu.name]

        # 传感器信息
        cap.osal_sensor_info = {
            "cameras": len(hw.sensors.cameras),
            "microphones": len(hw.sensors.microphones),
            "speakers": len(hw.sensors.speakers),
            "camera_list": hw.sensors.cameras,
            "touchscreen": hw.sensors.touchscreen,
            "accelerometer": hw.sensors.accelerometer,
            "gyroscope": hw.sensors.gyroscope,
            "gps": hw.sensors.gps,
        }
        if hw.sensors.cameras and not cap.camera_available:
            cap.camera_available = True

        # 网络信息
        cap.osal_network_info = {
            "is_connected": hw.network.is_connected,
            "connection_type": hw.network.connection_type,
            "ip_address": hw.network.ip_address,
        }

        # 电源信息
        cap.osal_power_info = {
            "has_battery": hw.power.has_battery,
            "battery_percent": hw.power.battery_percent,
            "is_charging": hw.power.is_charging,
            "power_mode": hw.power.power_mode,
        }

        cap.osal_available = True
        cap.checks.append({
            "name": "OSAL",
            "ok": True,
            "detail": f"OS抽象层: {platform_info.os_type}/{platform_info.carrier_type}, "
                      f"模式={adaptive.run_mode}, d_model={adaptive.d_model}, "
                      f"层数={adaptive.transformer_layers}, 设备={adaptive.primary_device}",
        })
        _logger.info("[P144] OSAL硬件扫描增强: mode=%s, d_model=%d, layers=%d, device=%s",
                     adaptive.run_mode, adaptive.d_model,
                     adaptive.transformer_layers, adaptive.primary_device)
    except Exception as e:
        cap.osal_available = False
        cap.checks.append({
            "name": "OSAL",
            "ok": False,
            "detail": f"OS抽象层不可用: {e}",
        })
        _logger.debug("[P144] OSAL硬件扫描失败(降级): %s", e)


def scan_hardware(force_rescan: bool = False) -> HardwareCapability:
    global _CAPABILITY_SNAPSHOT
    if _CAPABILITY_SNAPSHOT is not None and not force_rescan:
        return _CAPABILITY_SNAPSHOT

    cap = HardwareCapability()
    _probe_cpu(cap)
    _probe_memory(cap)
    _probe_disk(cap)
    _probe_pytorch(cap)
    _probe_native(cap)  # [2026-10-02] Native 加速层能力探测
    _probe_openvino(cap)
    _probe_camera(cap)
    _probe_osal(cap)  # [P144] OSAL增强扫描
    _probe_mobile(cap)  # [P196] 移动端增强扫描
    _select_backend(cap)
    _apply_thread_limits(cap)
    _compute_overall(cap)

    # [P144] 如果OSAL检测到更好的设备，优先使用
    if cap.osal_available and cap.osal_primary_device != "cpu":
        # [2026-10-27 P866] TIANDAO_NO_GPU=1 必须贯穿后端选择全链：_select_backend
        # 已过滤 xpu/cuda，此处 P144 OSAL 增强此前无条件覆盖回 xpu（绕过 NO_GPU），
        # 导致 0xc06d007f（模型搬 xpu → mkl_tbb_thread 序数解析失败，四轮实证）。
        if os.environ.get("TIANDAO_NO_GPU") == "1":
            _logger.info("[P144] 后端选择增强跳过: TIANDAO_NO_GPU=1 强制 CPU")
        elif cap.osal_primary_device == "gpu" and (cap.cuda_available or cap.xpu_available):
            # [P85x] OSAL 的 "gpu" 是语义值非 torch 合法 device——直接赋会导致
            # _apply_thread_limits 的 is_gpu_backend("gpu"!="xpu"/"cuda") 判 False
            # 走 CPU 线程逻辑、apply_to_torch 无法 .to("gpu")。归一为 torch 合法值。
            cap.selected_backend = "xpu" if cap.xpu_available else "cuda"
            _logger.info("[P144] 后端选择增强: 使用OSAL推荐的 %s 后端", cap.osal_primary_device)

    _CAPABILITY_SNAPSHOT = cap
    return cap


def _probe_cpu(cap: HardwareCapability):
    try:
        cap.cpu = {
            "arch": platform.machine(),
            "processor": platform.processor(),
            "system": platform.system(),
            "release": platform.release(),
            "python": platform.python_version(),
        }
        cap.cpu["logical_cores"] = os.cpu_count() or 1
        cap.cpu["physical_cores"] = multiprocessing.cpu_count()
        cap.checks.append({"name": "CPU", "ok": True, "detail": f"{cap.cpu['logical_cores']} logical cores"})
    except Exception as e:
        cap.checks.append({"name": "CPU", "ok": True, "detail": f"fallback: {e}"})
        cap.cpu = {"logical_cores": 1, "physical_cores": 1}


def _probe_memory(cap: HardwareCapability):
    try:
        if os.name == "nt":
            # [P515 修复] Windows ctypes 直读（psutil 在 Job Object 下可触发静默退出）
            from common.L3_0_base.os_abstraction import win32_ctypes as _w32
            _st = _w32.mem_status()
            if not _st:
                raise ImportError("ctypes 内存查询失败")
            mem = None
            cap.ram_gb = round(_st[0] / (1024 ** 3), 1)
            cap.ram_available_gb = round(_st[1] / (1024 ** 3), 1)
        else:
            import psutil
            mem = psutil.virtual_memory()
            cap.ram_gb = round(mem.total / (1024 ** 3), 1)
            cap.ram_available_gb = round(mem.available / (1024 ** 3), 1)
        cap.checks.append({"name": "RAM", "ok": cap.ram_gb > 0.5,
                           "detail": f"{cap.ram_gb:.1f}G total / {cap.ram_available_gb:.1f}G avail"})
        if cap.ram_available_gb < 1.0:
            cap.issues.append({"level": "WARNING", "message": f"低内存: {cap.ram_available_gb:.1f}G可用, 系统将以最小模式运行"})
    except ImportError:
        cap.ram_gb = 0.0
        cap.checks.append({"name": "RAM", "ok": False, "detail": "psutil未安装, 内存状态未知"})
    except Exception as e:
        cap.checks.append({"name": "RAM", "ok": True, "detail": f"探测异常: {e}"})


def _probe_disk(cap: HardwareCapability):
    try:
        import shutil
        disk = shutil.disk_usage(".")
        cap.disk_free_gb = round(disk.free / (1024 ** 3), 1)
        cap.disk_total_gb = round(disk.total / (1024 ** 3), 1)
        cap.checks.append({"name": "Disk", "ok": cap.disk_free_gb > 2.0,
                           "detail": f"{cap.disk_free_gb:.0f}G free / {cap.disk_total_gb:.0f}G total"})
        if cap.disk_free_gb < 2.0:
            cap.issues.append({"level": "CRITICAL", "message": f"磁盘空间不足: {cap.disk_free_gb:.1f}G"})
    except Exception as e:
        cap.checks.append({"name": "Disk", "ok": True, "detail": f"探测异常: {e}"})


def _probe_pytorch(cap: HardwareCapability):
    try:
        import torch
        cap.pytorch_version = torch.__version__
        is_cpu_only = "+cpu" in cap.pytorch_version or not hasattr(torch, 'cuda')
        cap.cuda_available = False if is_cpu_only else torch.cuda.is_available()

        # [2026-08-18] XPU 探测：与 compute_probe 同源，available 才置真。
        # 放在 CUDA 分支前独立处理——本机无 N 卡但 Arc XPU 可用。
        try:
            cap.xpu_available = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
        except Exception:  # noqa: BLE001 — L8
            cap.xpu_available = False
        if cap.xpu_available:
            cap.xpu_device_count = torch.xpu.device_count()
            cap.xpu_device_names = [
                str(getattr(torch.xpu.get_device_properties(i), "name", "xpu"))
                for i in range(cap.xpu_device_count)]

        # [P603] Apple MPS 探测（通用化：跨平台 GPU 口径统一）。
        # 仅 Apple Silicon 上为 True；Windows/Linux 上恒 False，不影响既有后端。
        try:
            cap.mps_available = bool(
                hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        except Exception:  # noqa: BLE001 — L8
            cap.mps_available = False

        if cap.cuda_available:
            cap.cuda_device_count = torch.cuda.device_count()
            cap.cuda_device_names = [torch.cuda.get_device_name(i) for i in range(cap.cuda_device_count)]
            cap.pytorch_device = "cuda"
            cap.checks.append({"name": "PyTorch+GPU", "ok": True,
                               "detail": f"{cap.pytorch_version}, {cap.cuda_device_count} CUDA devices"})
        else:
            cap.pytorch_device = "cpu"
            detail = f"{cap.pytorch_version}"
            if is_cpu_only:
                detail += " (CPU-only build)"
            detail += f", {cap.cpu.get('logical_cores', '?')} CPU threads"
            cap.checks.append({"name": "PyTorch", "ok": True, "detail": detail})

        cap.max_workers = min(cap.cpu.get("physical_cores", 4), 4)
        cap.thread_limit = cap.max_workers

    except ImportError:
        cap.pytorch_version = None
        cap.pytorch_device = "numpy"
        cap.checks.append({"name": "PyTorch", "ok": False, "detail": "未安装, 使用NumPy回退"})
        cap.issues.append({"level": "WARNING", "message": "PyTorch未安装, 使用NumPy纯CPU推理"})
    except Exception as e:
        cap.checks.append({"name": "PyTorch", "ok": True, "detail": f"探测异常: {e}"})


def _probe_native(cap: HardwareCapability):
    """探测 Native 加速层能力 — 编译器 + 已编译共享库

    设计原则：
    - 只做"是否存在"的事实探测，不做编译动作（编译由 build_native.ps1 负责）
    - 无 CUDA/GPU 时 native_snn_dll_available=False，lif_neuron.cu 不会被激活
    - 各 native 模块据此自动决定启用或降级到 Python 实现
    """
    import shutil
    from pathlib import Path

    # 1. C++ 编译器探测
    for compiler in ("g++", "clang++", "cl"):
        if shutil.which(compiler):
            cap.native_cpp_compiler_available = True
            cap.native_cpp_compiler_name = compiler
            break

    # 2. CUDA 编译器探测（nvcc 依赖 CUDA Toolkit + GPU 驱动）
    if shutil.which("nvcc"):
        cap.native_cuda_compiler_available = True

    # 3. 已编译共享库探测（DLL 路径与 L4_1_models/native 对齐）
    # native 目录：src/common/L4_1_models/native/
    native_dir = (
        Path(__file__).resolve().parent.parent.parent
        / "L4_1_models" / "native"
    )
    dll_ext = ".dll" if os.name == "nt" else ".so"

    cap.native_vision_dll_available = (native_dir / f"frame_encoder{dll_ext}").exists()
    cap.native_memory_dll_available = (native_dir / f"vector_search{dll_ext}").exists()
    cap.native_snn_dll_available = (native_dir / f"lif_neuron{dll_ext}").exists()

    # SNN DLL 必须同时有 nvcc 才算真正可用（源码是 .cu，无 nvcc 编译不出来）
    if cap.native_snn_dll_available and not cap.native_cuda_compiler_available:
        cap.native_snn_dll_available = False

    cap.native_accel_overall = any([
        cap.native_vision_dll_available,
        cap.native_memory_dll_available,
        cap.native_snn_dll_available,
    ])

    details = []
    details.append(f"C++编译器={'✅'+cap.native_cpp_compiler_name if cap.native_cpp_compiler_available else '❌'}")
    details.append(f"nvcc={'✅' if cap.native_cuda_compiler_available else '❌'}")
    details.append(f"vision_dll={'✅' if cap.native_vision_dll_available else '❌'}")
    details.append(f"memory_dll={'✅' if cap.native_memory_dll_available else '❌'}")
    details.append(f"snn_dll={'✅' if cap.native_snn_dll_available else '❌(需CUDA)'}")
    cap.checks.append({"name": "Native加速层", "ok": True, "detail": "; ".join(details)})

    if not cap.native_accel_overall:
        cap.issues.append({
            "level": "INFO",
            "message": "Native 加速层未激活（无编译好的 DLL），使用 Python 实现。运行 build_native.ps1 可编译。",
        })


def _probe_openvino(cap: HardwareCapability):
    # [2026-08-18] 尊重环境变量（对齐 _select_backend / inference.backend 语义）：
    #   TIANDAO_NO_OPENVINO=1 → 整体跳过 OpenVINO 探测（含 NPU 枚举）；
    #   TIANDAO_NO_NPU=1 → npu_available 强制 False。
    # 此前探测层无视 NO_NPU 把 npu_available=True 传给下游，下游据此初始化
    # OpenVINO NPU 插件 → NPU 驱动写 %LOCALAPPDATA%\Intel\NPU\cookie
    # → 被 TRAE 沙箱拦截（bootstrap 阶段进程终止）。从探测层源头阻断。
    if os.environ.get("TIANDAO_NO_OPENVINO") == "1":
        cap.openvino_available = False
        cap.openvino_devices = []
        cap.npu_available = False
        cap.checks.append({"name": "OpenVINO", "ok": True, "detail": "TIANDAO_NO_OPENVINO=1 已禁用（含 NPU 枚举）"})
        return
    try:
        import openvino as ov
        core = ov.Core()
        cap.openvino_devices = list(core.available_devices)
        cap.openvino_available = True
        cap.npu_available = "NPU" in cap.openvino_devices
        if os.environ.get("TIANDAO_NO_NPU") == "1":
            cap.npu_available = False

        details = []
        if cap.openvino_devices:
            details.append(f"devices={cap.openvino_devices}")
        details.append(f"NPU={'✅' if cap.npu_available else '❌'}")
        if os.environ.get("TIANDAO_NO_NPU") == "1":
            details.append("(TIANDAO_NO_NPU=1 已禁用)")

        cap.checks.append({"name": "OpenVINO", "ok": True, "detail": "; ".join(details)})
    except ImportError:
        cap.openvino_available = False
        cap.openvino_devices = []
        cap.npu_available = False
        cap.checks.append({"name": "OpenVINO", "ok": True, "detail": "未安装"})
    except Exception as e:
        cap.openvino_available = False
        cap.checks.append({"name": "OpenVINO", "ok": False, "detail": f"探测异常: {e}"})


def _probe_camera(cap: HardwareCapability):
    try:
        from common.L1_0_definitions.config.camera_config import open_camera_silently
        import time as _t
        for idx in range(3):
            cam = open_camera_silently(idx)
            if cam is None or not cam.isOpened():
                if cam is not None:
                    cam.release()
                    _t.sleep(0.05)
                continue
            import cv2
            w = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.camera_available = True
            cap.camera_resolution = f"{w}x{h}"
            cam.release()
            _t.sleep(0.05)
            cap.checks.append({"name": "Camera", "ok": True, "detail": f"index={idx}, {cap.camera_resolution}"})
            return
        cap.checks.append({"name": "Camera", "ok": True, "detail": "未检测到"})
    except ImportError:
        cap.checks.append({"name": "Camera", "ok": True, "detail": "cv2未安装"})
    except Exception as e:
        cap.checks.append({"name": "Camera", "ok": True, "detail": f"探测异常: {e}"})


def _select_backend(cap: HardwareCapability):
    backends: List[Tuple[str, int, str]] = []
    # [2026-08-18] 环境变量过滤（对齐 inference/backend.py 语义）：
    #   TIANDAO_NO_GPU=1 跳过 xpu/cuda（沙箱受限时强制 CPU 稳跑，避免 Intel 驱动
    #   遥测写盘触发沙箱拦截）；TIANDAO_NO_NPU=1 跳过 npu（NPU 编译失败已知）。
    # 探测信息保留（硬件检测 ≠ 可用性），仅影响后端选择。
    no_gpu = os.environ.get("TIANDAO_NO_GPU") == "1"
    no_npu = os.environ.get("TIANDAO_NO_NPU") == "1"

    if not no_gpu and cap.cuda_available and cap.cuda_device_count >= 1:
        backends.append(("cuda", 100, f"CUDA GPU ({cap.cuda_device_names[0] if cap.cuda_device_names else '?'})"))

    # [2026-08-18] XPU 分支（权重 95：低于 CUDA、高于 NPU/CPU）——
    # 与 compute_probe 降级链同序，保证 scan_hardware 与组件迁移选同一设备。
    if not no_gpu and cap.xpu_available and cap.xpu_device_count >= 1:
        backends.append(("xpu", 95, f"Intel XPU ({cap.xpu_device_names[0] if cap.xpu_device_names else 'Arc GPU'})"))

    if not no_npu and cap.npu_available and cap.ram_gb >= 4.0:
        backends.append(("npu", 80, "Intel NPU (via OpenVINO)"))

    if cap.ram_gb >= 8.0:
        backends.append(("cpu_torch", 50, f"PyTorch CPU ({cap.cpu.get('logical_cores', '?')} threads)"))
    else:
        backends.append(("cpu_torch", 30, "PyTorch CPU (limited memory)"))

    if cap.pytorch_version is None:
        backends.append(("cpu_numpy", 10, "NumPy pure CPU"))

    backends.sort(key=lambda x: -x[1])
    best = backends[0]

    cap.selected_backend = best[0]
    cap.checks.append({"name": "Backend", "ok": True,
                       "detail": f"{best[0]} ({best[2]}) | alternatives: {', '.join(b[0] for b in backends[1:4])}"})


def _apply_thread_limits(cap: HardwareCapability):
    physical = cap.cpu.get("physical_cores", 4)
    # GPU 场景下：CPU 线程用于数据搬运，不阻塞 GPU；CPU-only 场景下按原物理核限制
    # [2026-08-18] 含 xpu：XPU/Arc 同属 GPU 语义，CPU 线程减半做数据搬运
    is_gpu_backend = (cap.selected_backend == "cuda" and cap.cuda_available) or (
        cap.selected_backend == "xpu" and cap.xpu_available)
    if is_gpu_backend:
        # GPU 场景：放开 workers 上限（每卡并行 4-8 个 stream/组件级别并发）
        per_gpu_workers = 4
        n_gpu = cap.cuda_device_count or cap.xpu_device_count or 1
        cap.max_workers = min(16, max(4, n_gpu * per_gpu_workers))
        # CPU 做数据预处理：physical // 2，避免 CPU/GPU 抢总线
        cpu_threads = max(1, physical // 2) if physical > 1 else 1
        cap.thread_limit = cpu_threads
    else:
        # [P490] MKL/TBB 线程池卸载竞态崩溃（mkl_tbb_thread.3.dll_unloaded 0xc0000005）：
        # 强制单线程标志（start.py 设 TIANDAO_FORCE_SINGLE_THREAD=1）时 thread_limit=1，
        # 消除 MKL 线程池——无卸载竞态。训练主路径在 GPU，CPU 预处理略慢但稳定优先。
        if os.environ.get("TIANDAO_FORCE_SINGLE_THREAD") == "1":
            cap.max_workers = 1
            cap.thread_limit = 1
        else:
            cap.max_workers = max(1, min(physical, 6))
            cap.thread_limit = cap.max_workers

    os.environ.setdefault("OMP_NUM_THREADS", str(cap.thread_limit))
    os.environ.setdefault("MKL_NUM_THREADS", str(cap.thread_limit))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(cap.thread_limit))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(cap.thread_limit))

    try:
        import torch
        torch.set_num_threads(cap.thread_limit)
        if hasattr(torch, 'set_num_interop_threads'):
            torch.set_num_interop_threads(max(1, cap.thread_limit // 2))
        # GPU 场景：显式将默认 device 切到加速设备（cuda:0 / xpu:0）
        if is_gpu_backend:
            _gdev = "cuda" if cap.selected_backend == "cuda" else "xpu"
            if hasattr(torch, "set_default_device"):
                try:
                    torch.set_default_device(_gdev)
                except Exception:  # noqa: BLE001 — L8 老版本/后端不支持则忽略
                    if _gdev == "cuda" and hasattr(torch.cuda, "set_device"):
                        torch.cuda.set_device(0)
            elif _gdev == "cuda" and hasattr(torch.cuda, "set_device"):
                torch.cuda.set_device(0)
    except (ImportError, RuntimeError) as e:
        _logger.debug("_apply_thread_limits 操作失败: %s", e)

    detail = f"OMP/MKL/OPENBLAS={cap.thread_limit}, torch={cap.thread_limit}, workers={cap.max_workers}"
    if is_gpu_backend:
        detail += " (GPU mode: CPU threads halved for data loading)"
    cap.checks.append({"name": "Threads", "ok": True, "detail": detail})


def _compute_overall(cap: HardwareCapability):
    critical_issues = [i for i in cap.issues if i["level"] == "CRITICAL"]
    if critical_issues:
        cap.overall = "CRITICAL"
        return

    failed = [c for c in cap.checks if not c["ok"]]
    if failed:
        cap.overall = "DEGRADED"
        return

    warnings = [i for i in cap.issues if i["level"] == "WARNING"]
    if warnings:
        cap.overall = "OK_WARNINGS"
        return

    cap.overall = "HEALTHY"


def get_capability() -> Optional[HardwareCapability]:
    return _CAPABILITY_SNAPSHOT


# ============ [P603] 探测逻辑统一化：公共权威口径 ============
# 背景（P598 根因）：探测字符串语义不统一——OSAL 报告通用语义 "gpu"，
# torch 只认 "cuda"/"xpu" 字面值；且全仓 69 处散落 torch.cuda.is_available()，
# 各消费方口径不一（cuda-only 会把 Intel Arc 误判为无 GPU）。
# 本段提供两个公共 helper，作为全仓 GPU 探测/设备名归一化的唯一权威口径；
# 分配逻辑（DeviceRoleResolver/compute_probe 的 xpu→cuda→mps→cpu 降级链）已通用，
# 消费方只需接入本 helper，不再各自探测。


def is_gpu_available(cap: Optional[HardwareCapability] = None) -> bool:
    """任一 GPU 计算后端可用（通用口径：cuda / xpu / mps）。

    - 与后端厂商无关：NVIDIA CUDA、Intel Arc XPU、Apple MPS 一视同仁；
    - cap 缺省时读能力快照（未扫描则自动 scan_hardware()）；
    - 供 DeploymentTierSelector/LaptopOptimizer 等消费方替代自带 cuda-only 探测。
    """
    if cap is None:
        cap = get_capability()
        if cap is None:
            cap = scan_hardware()
    if cap is None:
        return False
    return bool(
        (cap.cuda_available and cap.cuda_device_count > 0)
        or cap.xpu_available
        or getattr(cap, "mps_available", False)
    )


def normalize_device(dev: Optional[str]) -> str:
    """把语义不一的设备名归一化为 torch 可识别字符串（"cuda"/"xpu"/"cpu"）。

    - "gpu" 是 OSAL/通用语义（不区分厂商）→ 按实际可用后端解析为 xpu/cuda；
    - "cuda"/"xpu"/"cpu" 原样返回；未知 → cpu（L8 兜底，不抛异常）。
    """
    if not dev:
        return "cpu"
    dev = str(dev).lower().strip().split(":")[0]
    if dev in ("cuda", "xpu", "cpu"):
        return dev
    if dev == "gpu":
        cap = get_capability()
        if cap is None:
            cap = scan_hardware()
        if cap is not None:
            if cap.xpu_available:
                return "xpu"
            if cap.cuda_available and cap.cuda_device_count > 0:
                return "cuda"
        return "cpu"
    return "cpu"


def apply_to_torch(model: Optional[Any] = None) -> Dict[str, Any]:
    """Phase A-3: 根据硬件能力快照将 torch 默认计算后端迁移到 GPU/NPU。

    - 如果已调用 scan_hardware() 且 selected_backend=cuda/xpu：将模型 .to(该设备)，
      并将 torch 默认 device 切到对应设备。
    - 如果没有 snapshot 或 selected_backend=cpu/numpy：什么都不做，返回信息。
    - 模型迁移失败时记录 warning 并回退到 CPU，不抛异常（优雅降级）。

    Returns:
        dict: {"applied": bool, "device": str, "model_moved": bool, "note": str}
    """
    cap = get_capability()
    result: Dict[str, Any] = {
        "applied": False, "device": "cpu", "model_moved": False,
        "note": "",
    }
    if cap is None:
        result["note"] = "未调用 scan_hardware()，跳过 apply_to_torch"
        return result

    device_str = cap.selected_backend
    # [P595] OSAL 层把 Arc 报告为通用语义 "gpu"（osal_primary_device），torch 只认
    # "xpu"/"cuda" 字面值——原逻辑导致 selected_backend="gpu" 判为非 GPU，跳过模型
    # 迁移，权重长期留 CPU（显存 0MB、GPU 利用率≈0）。归一化为具体后端：
    if device_str == "gpu":
        if cap.xpu_available and cap.xpu_device_count >= 1:
            device_str = "xpu"
        elif cap.cuda_available and cap.cuda_device_count >= 1:
            device_str = "cuda"
    result["device"] = device_str
    # [2026-08-18] 含 xpu：XPU/Arc 与 CUDA 同属 GPU 语义（避免 core 留 cpu + 组件迁 xpu 的设备分裂）
    is_gpu = (device_str == "cuda" and cap.cuda_available and cap.cuda_device_count >= 1) or (
        device_str == "xpu" and cap.xpu_available and cap.xpu_device_count >= 1)

    if not is_gpu:
        result["note"] = f"selected_backend={device_str}，非 GPU，跳过 torch device 迁移"
        return result

    # GPU 模式：真正切到 cuda/xpu
    try:
        import torch
        if hasattr(torch, "set_default_device"):
            try:
                torch.set_default_device(device_str)
                result["applied"] = True
            except Exception:
                # 老版本 torch 可能不支持 set_default_device
                if device_str == "cuda" and hasattr(torch.cuda, "set_device"):
                    torch.cuda.set_device(0)
                    result["applied"] = True
        elif device_str == "cuda" and hasattr(torch.cuda, "set_device"):
            torch.cuda.set_device(0)
            result["applied"] = True

        # 可选：迁移传入的模型
        if model is not None and hasattr(model, "to"):
            try:
                model.to(device_str)
                result["model_moved"] = True
            except Exception as e:
                _logger.warning(f"[硬件] 模型迁移到 {device_str} 失败（将保留在 CPU）：{e}")
                result["note"] = f"model.to({device_str}) failed: {e}"
    except ImportError:
        result["note"] = "PyTorch 未安装，跳过 apply_to_torch"
    except Exception as e:
        result["note"] = f"apply_to_torch 异常: {e}"

    if result["applied"]:
        result["note"] = (
            result["note"] or f"torch 默认 device 已切到 {device_str} (cards={cap.cuda_device_count or cap.xpu_device_count})"
        )
    return result


def print_report(cap: HardwareCapability):
    print("=" * 64)
    print("  天道系统 — 硬件自适应扫描报告")
    print("=" * 64)
    print(f"  总体状态: {cap.overall}")
    print()

    for check in cap.checks:
        icon = "✅" if check["ok"] else "⚠️"
        print(f"  {icon} {check['name']:16s}  {check['detail']}")

    if cap.issues:
        print()
        for iss in cap.issues:
            print(f"  [{iss['level']}] {iss['message']}")

    print()
    print(f"  后端选择: {cap.selected_backend}")
    print(f"  线程限制: {cap.thread_limit} (workers={cap.max_workers})")
    print(f"  CPU: {cap.cpu.get('logical_cores', '?')}核 | RAM: {cap.ram_gb:.1f}G total")
    print(f"  PyTorch: {cap.pytorch_version or 'N/A'} | CUDA: {cap.cuda_available}")
    print(f"  OpenVINO: {cap.openvino_available} | NPU: {cap.npu_available}")
    print("=" * 64)

def _probe_mobile(cap: HardwareCapability):
    """[P196] 移动端探测：电池/温度/IMU/GPS/光线/接近/触摸屏

    优先复用OSAL的PowerInfo/SensorData（机制同步），
    OSAL不可用时直接psutil/降级。
    """
    try:
        mobile = False
        # 电源：复用OSAL
        if cap.osal_power_info:
            pi = cap.osal_power_info
            if pi.get("has_battery"):
                mobile = True
                cap.mobile_battery_percent = pi.get("battery_percent", -1.0)
                cap.mobile_is_charging = bool(pi.get("is_charging", False))
                cap.mobile_power_mode = pi.get("power_mode", "ac")
            if pi.get("temperature_c"):
                cap.mobile_temperature_c = pi.get("temperature_c", 0.0)
        elif cap.osal_available:
            pass  # OSAL已扫描但无电池信息，非移动载体
        else:
            # OSAL不可用：电池兜底
            try:
                if os.name == "nt":
                    # [P515 修复] Windows ctypes 直读（去 psutil）
                    from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                    _b = _w32.battery_status()
                    if _b and _b[1] not in (0xFF, 128) and _b[2] != 255:
                        mobile = True
                        cap.mobile_battery_percent = round(float(_b[2]), 1)
                        cap.mobile_is_charging = bool(_b[0])
                        cap.mobile_power_mode = ("ac" if _b[0] else "battery")
                else:
                    import psutil
                    batt = psutil.sensors_battery()
                    if batt is not None:
                        mobile = True
                        cap.mobile_battery_percent = round(batt.percent, 1)
                        cap.mobile_is_charging = batt.power_plugged
                        cap.mobile_power_mode = ("ac" if batt.power_plugged
                                                 else "battery")
            except Exception as e:
                _logger.debug("_probe_mobile 操作失败: %s", e)
        # 传感器：复用OSAL的SensorData
        if cap.osal_sensor_info:
            cap.mobile_touchscreen = bool(
                cap.osal_sensor_info.get("touchscreen", False))
            cam_list = cap.osal_sensor_info.get("camera_list") or []
            if cam_list:
                mobile = True
        cap.mobile_sensors_detail = {
            "touchscreen": cap.mobile_touchscreen,
            "cameras": (cap.osal_sensor_info or {}).get("cameras", 0),
            "microphones": (cap.osal_sensor_info or {}).get("microphones", 0),
        }
        cap.mobile_available = mobile
        if mobile:
            _logger.info("[P196] 移动端探测: 电量=%.0f%% 模式=%s 温度=%.1fC",
                         cap.mobile_battery_percent,
                         cap.mobile_power_mode,
                         cap.mobile_temperature_c)
    except Exception as e:
        cap.checks.append({"name": "MOBILE", "ok": False,
                           "detail": "探测失败(降级): %s" % e})
        _logger.debug("[P196] 移动端探测失败(降级): %s", e)
