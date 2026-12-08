# -*- coding: utf-8 -*-
"""
跨平台硬件检测器 — Windows / Linux / macOS 全覆盖

检测策略（按优先级）:
  1. 系统原生工具 (WMI / lspci / system_profiler)  → 最准确
  2. Python 库 (torch / psutil / openvino)          → 补充验证
  3. 文件系统探测 (/proc, /sys, /dev)               → Linux 兜底

修复案例: 见 docs/archive/tasks_completed/CROSSPLATFORM_HW_DETECTION.md
"""
import json
import logging
import os
import platform
import subprocess
import sys
from typing import Dict, List, Optional

_logger = logging.getLogger("HWDetector")

_IS_WINDOWS = sys.platform == "win32"
_IS_LINUX = sys.platform.startswith("linux")
_IS_MACOS = sys.platform == "darwin"


# ═══════════════════════════════════════════════════════════════
#  通用工具
# ═══════════════════════════════════════════════════════════════

def _run_cmd(cmd: List[str], timeout: int = 10) -> str:
    """执行命令并返回 stdout，失败返回空字符串"""
    try:
        _cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # [P877] 弹窗治理：子进程不弹控制台窗
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                                creationflags=_cf)
        return result.stdout.strip() if result.returncode == 0 else ""
    except Exception:
        return ""


def _wmi_query(query: str, properties: List[str], timeout: int = 10) -> List[Dict]:
    """[P398] WMI 查询统一走 OSAL（跨平台，非 Windows 返回空列表）"""
    try:
        from common.L3_0_base.os_abstraction import get_os_adapter
        return get_os_adapter().run_wmi_query(query, properties, timeout)
    except Exception as e:
        _logger.debug("WMI 查询失败 %s: %s", query, e)
        return []


def _wmi_filter_query(query: str, filter_clause: str, properties: List[str], timeout: int = 10) -> List[Dict]:
    """[P398] 带 -Filter 的 WMI 查询统一走 OSAL"""
    try:
        from common.L3_0_base.os_abstraction import get_os_adapter
        return get_os_adapter().run_wmi_filter_query(query, filter_clause, properties, timeout)
    except Exception as e:
        _logger.debug("WMI 过滤查询失败 %s: %s", query, e)
        return []


def _parse_json_safe(text: str) -> Optional[object]:
    """安全解析 JSON"""
    if not text or not text.strip():
        return None
    try:
        data = json.loads(text)
        return data
    except json.JSONDecodeError:
        return None


# ═══════════════════════════════════════════════════════════════
#  GPU 检测
# ═══════════════════════════════════════════════════════════════

def detect_gpu() -> Dict:
    """检测 GPU 信息（跨平台）

    Returns:
        {
            "available": bool,
            "type": "nvidia" | "intel_arc" | "amd" | "apple_mps" | "none",
            "mem_mb": int,
            "devices": [{"name": str, "mem_mb": int, "type": str}],
            "torch_device": str  # "cuda" / "xpu" / "mps" / "cpu"
        }
    """
    if _IS_WINDOWS:
        return _detect_gpu_windows()
    elif _IS_LINUX:
        return _detect_gpu_linux()
    elif _IS_MACOS:
        return _detect_gpu_macos()
    else:
        return {"available": False, "type": "none", "mem_mb": 0, "devices": [], "torch_device": "cpu"}


def _detect_gpu_windows() -> Dict:
    """Windows: WMI Win32_VideoController（[P398] 走 OSAL）"""
    result = {"available": False, "type": "none", "mem_mb": 0, "devices": [], "torch_device": "cpu"}

    data = _wmi_query("Win32_VideoController", ["Name", "AdapterRAM", "Status"])
    if not data:
        return result
    if isinstance(data, dict):
        data = [data]

    for gpu in data:
        name = gpu.get("Name", "")
        mem_raw = gpu.get("AdapterRAM", 0) or 0
        mem_mb = int(mem_raw / 1048576) if mem_raw else 0
        status = gpu.get("Status", "")
        if status != "OK":
            continue

        gpu_type, torch_dev = _classify_gpu(name)
        if gpu_type != "unknown":
            result["available"] = True
            # 独显优先
            if gpu_type in ("nvidia", "intel_arc", "amd"):
                if result["type"] not in ("nvidia", "intel_arc", "amd") or result["mem_mb"] < mem_mb:
                    result["type"] = gpu_type
                    result["mem_mb"] = mem_mb
                    result["torch_device"] = torch_dev
            elif result["type"] == "none":
                result["type"] = gpu_type
                result["mem_mb"] = mem_mb
                result["torch_device"] = torch_dev

            result["devices"].append({"name": name, "mem_mb": mem_mb, "type": gpu_type})

    _logger.info(f"GPU(WMI): {result['type']} {result['mem_mb']}MB - {[d['name'] for d in result['devices']]}")
    return result


def _detect_gpu_linux() -> Dict:
    """Linux: lspci + /sys/class/drm"""
    result = {"available": False, "type": "none", "mem_mb": 0, "devices": [], "torch_device": "cpu"}

    # 方法1: lspci
    output = _run_cmd(["lspci", "-nn"])
    if output:
        for line in output.splitlines():
            if "VGA compatible controller" in line or "Display controller" in line or "3D controller" in line:
                gpu_type, torch_dev = _classify_gpu(line)
                if gpu_type != "unknown":
                    result["available"] = True
                    if result["type"] == "none" or gpu_type in ("nvidia", "intel_arc", "amd"):
                        result["type"] = gpu_type
                        result["torch_device"] = torch_dev
                    result["devices"].append({"name": line.strip(), "mem_mb": 0, "type": gpu_type})

    # 方法2: /sys/class/drm 获取显存（Intel Arc）
    if result["available"] and result["mem_mb"] == 0:
        for card in os.listdir("/sys/class/drm") if os.path.exists("/sys/class/drm") else []:
            if card.startswith("card") and not card.startswith("card-"):
                mem_path = f"/sys/class/drm/{card}/device/i915/gt/gt0/used"
                # Intel GPU 显存信息在 /sys/class/drm/card*/device/...
                vram_path = f"/sys/class/drm/{card}/device/resource"
                if os.path.exists(vram_path):
                    try:
                        with open(vram_path) as f:
                            # 粗略估算
                            pass
                    except Exception as e:
                        _logger.debug("_detect_gpu_linux 操作失败: %s", e)

    # 方法3: torch 补充
    if not result["available"]:
        try:
            import torch
            if torch.cuda.is_available():
                result["available"] = True
                result["type"] = "nvidia"
                result["torch_device"] = "cuda"
                result["mem_mb"] = torch.cuda.get_device_properties(0).total_memory // 1048576
                result["devices"] = [{"name": torch.cuda.get_device_name(0), "mem_mb": result["mem_mb"], "type": "nvidia"}]
            elif hasattr(torch, 'xpu') and torch.xpu.is_available():
                result["available"] = True
                result["type"] = "intel_arc"
                result["torch_device"] = "xpu"
                result["mem_mb"] = torch.xpu.get_device_properties(0).total_memory // 1048576
                result["devices"] = [{"name": torch.xpu.get_device_name(0), "mem_mb": result["mem_mb"], "type": "intel_arc"}]
        except Exception as e:
            _logger.debug("_detect_gpu_linux 操作失败: %s", e)

    _logger.info(f"GPU(lspci): {result['type']} {result['mem_mb']}MB")
    return result


def _detect_gpu_macos() -> Dict:
    """macOS: system_profiler SPDisplaysDataType"""
    result = {"available": False, "type": "none", "mem_mb": 0, "devices": [], "torch_device": "cpu"}

    output = _run_cmd(["system_profiler", "SPDisplaysDataType", "-json"])
    data = _parse_json_safe(output)
    if data and isinstance(data, dict):
        displays = data.get("SPDisplaysDataType", [])
        for gpu in displays:
            name = gpu.get("sppci_model", "")
            gpu_type, torch_dev = _classify_gpu(name)

            # Apple Silicon
            if "Apple" in name and ("M1" in name or "M2" in name or "M3" in name or "M4" in name):
                gpu_type = "apple_mps"
                torch_dev = "mps"
                # 统一内存，从 sysctl 获取
                mem_output = _run_cmd(["sysctl", "-n", "hw.memsize"])
                if mem_output:
                    result["mem_mb"] = int(mem_output) // 1048576 // 2  # 粗略分一半给 GPU
            elif gpu_type == "unknown":
                gpu_type, torch_dev = _classify_gpu(name)

            if gpu_type != "unknown":
                result["available"] = True
                if result["type"] == "none":
                    result["type"] = gpu_type
                    result["torch_device"] = torch_dev
                result["devices"].append({"name": name, "mem_mb": result["mem_mb"], "type": gpu_type})

    _logger.info(f"GPU(macOS): {result['type']} {result['mem_mb']}MB")
    return result


def _classify_gpu(name: str) -> tuple:
    """根据 GPU 名称分类"""
    name_upper = name.upper()
    if "NVIDIA" in name_upper or "GEFORCE" in name_upper or "RTX" in name_upper or "GTX" in name_upper:
        return "nvidia", "cuda"
    if "INTEL" in name_upper and ("ARC" in name_upper or "IRIS" in name_upper or "UHD" in name_upper):
        return "intel_arc", "xpu"
    if "AMD" in name_upper or "RADEON" in name_upper:
        return "amd", "rocm"
    if "APPLE" in name_upper and ("M1" in name_upper or "M2" in name_upper or "M3" in name_upper or "M4" in name_upper):
        return "apple_mps", "mps"
    if "INTEL" in name_upper:
        return "intel_integrated", "cpu"
    return "unknown", "cpu"


# ═══════════════════════════════════════════════════════════════
#  NPU 检测
# ═══════════════════════════════════════════════════════════════

def detect_npu() -> Dict:
    """检测 NPU / AI 加速器（跨平台）"""
    if _IS_WINDOWS:
        return _detect_npu_windows()
    elif _IS_LINUX:
        return _detect_npu_linux()
    else:
        return {"available": False, "devices": []}


def _detect_npu_windows() -> Dict:
    """Windows: WMI PNP 搜索（[P398] 走 OSAL，Python 侧正则过滤）"""
    result = {"available": False, "devices": []}
    # [P398] 原 powershell Where-Object 正则过滤改为 Python 侧过滤（功能等价）
    data = _wmi_query("Win32_PnPEntity", ["Name", "Status"])
    if not data:
        return result
    if isinstance(data, dict):
        data = [data]
    for item in data:
        name = item.get("Name") or ""
        status = item.get("Status") or ""
        if status == "OK" and ("AI" in name or "NPU" in name or "Neural" in name or "Boost" in name):
            result["available"] = True
            result["devices"].append(name)
    if result["available"]:
        _logger.info(f"NPU(WMI): {result['devices']}")
    return result


def _detect_npu_linux() -> Dict:
    """Linux: /sys/class/accel + lspci"""
    result = {"available": False, "devices": []}

    # 方法1: /sys/class/accel (Intel NPU 驱动)
    accel_path = "/sys/class/accel"
    if os.path.exists(accel_path):
        accel_devices = os.listdir(accel_path)
        if accel_devices:
            result["available"] = True
            result["devices"] = [f"accel/{d}" for d in accel_devices]

    # 方法2: lspci 搜索 AI/VPU/NPU
    if not result["available"]:
        output = _run_cmd(["lspci"])
        if output:
            for line in output.splitlines():
                if any(kw in line.upper() for kw in ["NPU", "NEURAL", "AI", "VPU", "GNA", "MOVIDIUS"]):
                    result["available"] = True
                    result["devices"].append(line.strip())

    if result["available"]:
        _logger.info(f"NPU(Linux): {result['devices']}")
    return result


# ═══════════════════════════════════════════════════════════════
#  CPU / RAM 检测
# ═══════════════════════════════════════════════════════════════

def detect_cpu() -> Dict:
    """检测 CPU 信息"""
    try:
        if _IS_WINDOWS:
            # [P515 修复] Windows 去 psutil：os.cpu_count + WMI Win32_Processor
            # （psutil 查询在 Job Object 环境下可触发静默退出，P490 实证）
            logical = os.cpu_count() or 1
            physical = logical
            try:
                data = _wmi_query("Win32_Processor", ["NumberOfCores",
                                                      "NumberOfLogicalProcessors"])
                if data:
                    row = data[0] if isinstance(data, list) else data
                    physical = int(row.get("NumberOfCores") or logical)
                    logical = int(row.get("NumberOfLogicalProcessors") or logical)
            except Exception as e:
                _logger.debug("detect_cpu 操作失败: %s", e)
            return {"cores_logical": logical, "cores_physical": physical,
                    "name": _get_cpu_name()}
        import psutil
        return {
            "cores_logical": psutil.cpu_count(logical=True) or 1,
            "cores_physical": psutil.cpu_count(logical=False) or 1,
            "name": _get_cpu_name(),
        }
    except Exception:
        return {"cores_logical": 1, "cores_physical": 1, "name": "unknown"}


def _get_cpu_name() -> str:
    if _IS_WINDOWS:
        # [P398] 走 OSAL：Win32_Processor 单行查询
        data = _wmi_query("Win32_Processor", ["Name"])
        if data:
            name = (data[0] if isinstance(data, list) else data).get("Name", "")
            if name:
                return name
        return platform.processor() or "unknown"
    elif _IS_LINUX:
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":")[1].strip()
        except Exception as e:
            _logger.debug("_get_cpu_name 操作失败: %s", e)
    elif _IS_MACOS:
        output = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if output:
            return output
    return platform.processor() or "unknown"


def detect_ram() -> Dict:
    """检测内存"""
    try:
        if _IS_WINDOWS:
            # [P515 修复] Windows 去 psutil：GlobalMemoryStatusEx 直调
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return {"total_mb": m.ullTotalPhys // 1048576,
                        "available_mb": m.ullAvailPhys // 1048576}
        import psutil
        mem = psutil.virtual_memory()
        return {"total_mb": mem.total // 1048576, "available_mb": mem.available // 1048576}
    except Exception:
        if _IS_LINUX:
            try:
                with open("/proc/meminfo") as f:
                    for line in f:
                        if line.startswith("MemTotal"):
                            return {"total_mb": int(line.split()[1]) // 1024, "available_mb": 0}
            except Exception as e:
                _logger.debug("detect_ram 操作失败: %s", e)
        return {"total_mb": 1024, "available_mb": 512}


# ═══════════════════════════════════════════════════════════════
#  摄像头 / 麦克风检测
# ═══════════════════════════════════════════════════════════════

def detect_camera() -> Dict:
    """检测摄像头（跨平台）"""
    result = {"available": False, "devices": []}

    if _IS_WINDOWS:
        # [P398] 走 OSAL：Win32_PnPEntity PNPClass='Image'
        data = _wmi_filter_query("Win32_PnPEntity", "PNPClass='Image'", ["Name", "Status"])
        if data:
            if isinstance(data, dict):
                data = [data]
            for item in data:
                if item.get("Status") == "OK":
                    result["available"] = True
                    result["devices"].append(item.get("Name") or "camera")

    elif _IS_LINUX:
        # /dev/video*
        if os.path.exists("/dev"):
            video_devs = [f for f in os.listdir("/dev") if f.startswith("video")]
            if video_devs:
                result["available"] = True
                result["devices"] = [f"/dev/{d}" for d in video_devs]

    elif _IS_MACOS:
        output = _run_cmd(["system_profiler", "SPCameraDataType", "-json"])
        data = _parse_json_safe(output)
        if data and isinstance(data, dict) and data.get("SPCameraDataType"):
            result["available"] = True
            result["devices"] = [c.get("_name", "camera") for c in data["SPCameraDataType"]]

    # 补充: cv2（[P490 加固] cv2.VideoCapture 打开失败时内部 obsensor/ffmpeg DLL
    # 加载可能触发进程级崩溃 0xc06d007f（Python try/except 无法捕获）→ 子进程试开隔离）
    if not result["available"]:
        try:
            import subprocess
            import sys
            probe = ("import cv2,sys;cap=cv2.VideoCapture(0);"
                     "sys.exit(0 if (cap is not None and cap.isOpened()) else 1)")
            r = subprocess.run([sys.executable, "-c", probe],
                               capture_output=True, timeout=15,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            result["available"] = (r.returncode == 0)
        except Exception as e:
            _logger.debug("detect_camera 操作失败: %s", e)

    return result


def detect_audio_input() -> Dict:
    """检测麦克风（跨平台）"""
    result = {"available": False, "devices": []}

    if _IS_WINDOWS:
        # [P398] 走 OSAL：Win32_SoundDevice
        data = _wmi_query("Win32_SoundDevice", ["Name", "Status"])
        if data:
            if isinstance(data, dict):
                data = [data]
            for dev in data:
                name = dev.get("Name") or ""
                status = dev.get("Status") or ""
                if status == "OK" and any(kw in name for kw in ["麦克", "MIC", "Input", "USB", "智音", "数字麦克风", "AUDIO"]):
                    result["available"] = True
                    result["devices"].append(name)

    elif _IS_LINUX:
        # arecord -l 列出录音设备
        output = _run_cmd(["arecord", "-l"])
        if output and "card" in output.lower():
            result["available"] = True
            result["devices"] = [line for line in output.splitlines() if "card" in line.lower()]

    elif _IS_MACOS:
        output = _run_cmd(["system_profiler", "SPAudioDataType", "-json"])
        data = _parse_json_safe(output)
        if data and isinstance(data, dict) and data.get("SPAudioDataType"):
            result["available"] = True
            result["devices"] = ["built-in microphone"]

    # 补充: sounddevice
    if not result["available"]:
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            if any(d['max_input_channels'] > 0 for d in devices):
                result["available"] = True
                result["devices"] = ["sounddevice input"]
        except Exception as e:
            _logger.debug("detect_audio_input 操作失败: %s", e)

    return result


# ═══════════════════════════════════════════════════════════════
#  PyTorch 设备选择
# ═══════════════════════════════════════════════════════════════

def get_torch_device(gpu_info: Optional[Dict] = None) -> str:
    """获取 PyTorch 最优设备字符串

    优先级: CUDA > XPU > MPS > CPU

    Returns:
        "cuda" / "xpu" / "mps" / "cpu"
    """
    if gpu_info is None:
        gpu_info = detect_gpu()

    try:
        import torch

        # 1. CUDA (NVIDIA)
        if torch.cuda.is_available():
            return "cuda"

        # 2. XPU (Intel Arc) — 需要 Intel Extension for PyTorch
        if hasattr(torch, 'xpu') and torch.xpu.is_available():
            return "xpu"

        # 3. MPS (Apple Silicon)
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"

    except ImportError as e:
        _logger.debug("get_torch_device 操作失败: %s", e)

    # 回退: 使用 GPU 检测结果推断
    if gpu_info.get("available"):
        return gpu_info.get("torch_device", "cpu")

    return "cpu"


def move_model_to_device(model, device: Optional[str] = None) -> str:
    """将模型移动到最优设备

    Args:
        model: PyTorch 模型
        device: 指定设备 (None=自动选择)

    Returns:
        实际使用的设备字符串
    """
    if device is None:
        device = get_torch_device()

    try:
        if device == "cuda":
            model.cuda()
        elif device == "xpu":
            model.xpu()
        elif device == "mps":
            model.to("mps")
        # CPU 无需移动
    except Exception as e:
        _logger.warning(f"移动模型到 {device} 失败，回退到 CPU: {e}")
        device = "cpu"

    return device


# ═══════════════════════════════════════════════════════════════
#  完整硬件档案
# ═══════════════════════════════════════════════════════════════

def get_full_hardware_profile() -> Dict:
    """获取完整硬件档案（跨平台）"""
    gpu = detect_gpu()
    cpu = detect_cpu()
    ram = detect_ram()

    return {
        "platform": sys.platform,
        "gpu": gpu,
        "npu": detect_npu(),
        "cpu": cpu,
        "ram": ram,
        "camera": detect_camera(),
        "audio_input": detect_audio_input(),
        "torch_device": get_torch_device(gpu),
    }


# ═══════════════════════════════════════════════════════════════
#  兼容旧接口 (wmi_detector)
# ═══════════════════════════════════════════════════════════════

# 保留旧函数名以兼容现有 import
def run_wmi_query(query: str, properties: List[str], timeout: int = 10) -> List[Dict]:
    """兼容旧接口 — 仅 Windows WMI（[P398] 走 OSAL）"""
    return _wmi_query(query, properties, timeout)


__all__ = [
    "detect_gpu",
    "detect_npu",
    "detect_cpu",
    "detect_ram",
    "detect_camera",
    "detect_audio_input",
    "get_torch_device",
    "move_model_to_device",
    "get_full_hardware_profile",
    # 兼容旧接口
    "run_wmi_query",
]