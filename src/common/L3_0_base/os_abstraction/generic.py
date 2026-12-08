# -*- coding: utf-8 -*-
"""
通用跨平台OS适配 — 覆盖Windows/Linux/macOS的通用功能

P143: 使用os/sys/platform/psutil等跨平台库实现通用接口，
平台特定功能用条件分支处理。不可用的功能返回None或空结果（L8降级）。
"""
from __future__ import annotations

import logging
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional

from .base import (
    OSAbstractionLayer, PlatformInfo, CpuInfo, GpuInfo, NpuInfo,
    MemoryInfo, StorageInfo, SensorData, NetworkInfo, PowerInfo,
    HardwareInfo, AdaptiveConfig,
)
from .process_query_mixin import ProcessQueryMixin
from .tts_mixin import TtsMixin
from . import win32_ctypes as _w32

_logger = logging.getLogger(__name__)


class GenericOSAdapter(TtsMixin, ProcessQueryMixin, OSAbstractionLayer):
    """通用跨平台OS适配器

    适用于Windows/Linux/macOS桌面和服务器。
    使用psutil获取系统信息，平台特定功能用条件分支。
    """

    def __init__(self):
        self._platform_info: Optional[PlatformInfo] = None
        self._hardware_cache: Optional[HardwareInfo] = None
        self._cache_time: float = 0.0

    # ── 平台信息 ──

    def get_platform_info(self) -> PlatformInfo:
        if self._platform_info is not None:
            return self._platform_info

        info = PlatformInfo()
        info.python_version = sys.version.split()[0]
        info.arch = platform.machine()

        # 操作系统类型
        system = platform.system().lower()
        if system == "windows":
            info.os_type = "windows"
            info.os_version = platform.version()
        elif system == "linux":
            info.os_type = "linux"
            info.os_version = platform.release()
            # 检测Android
            if os.path.exists("/system/build.prop") or "ANDROID_ROOT" in os.environ:
                info.os_type = "android"
        elif system == "darwin":
            info.os_type = "macos"
            info.os_version = platform.mac_ver()[0]
        else:
            info.os_type = "unknown"
            info.os_version = system

        # 载体类型检测
        info.carrier_type = self._detect_carrier(info)

        # GUI可用性
        info.is_gui_available = self._detect_gui(info)

        self._platform_info = info
        return info

    def _detect_carrier(self, info: PlatformInfo) -> str:
        """检测载体类型：laptop/desktop/server/mobile/embedded"""
        # Android → mobile
        if info.os_type == "android":
            return "mobile"

        # 嵌入式检测：资源受限或ARM无GUI
        if info.arch.startswith("arm") and not info.is_gui_available:
            return "embedded"

        # 服务器检测：无电池 + 无显示器 + 多CPU
        if sys.platform == "win32":
            # [P515 修复] Windows 去 psutil：win32_ctypes.GetSystemPowerStatus 直调
            _batt = _w32.battery_status()
            if _batt is not None:
                no_battery = (_batt[1] in (0xFF, 128) or _batt[2] == 255)
                if no_battery:
                    if (os.cpu_count() or 1) > 16 and not self._detect_gui(info):
                        return "server"
                    return "desktop"
                return "laptop"
            if os.name == "nt":
                return "laptop"  # 判定失败 → Windows 默认 laptop
        try:
            import psutil
            batt = psutil.sensors_battery()
            if batt is None:
                # 无电池，可能是desktop或server
                # 简单判断：核心数>16且无GUI → server
                if psutil.cpu_count(logical=True) > 16 and not self._detect_gui(info):
                    return "server"
                return "desktop"
            else:
                return "laptop"
        except ImportError:
            # 无psutil，用os.name判断
            if os.name == "nt":
                return "laptop"  # Windows默认laptop
            return "server"  # Linux默认server

    def _detect_gui(self, info: PlatformInfo) -> bool:
        """检测GUI是否可用"""
        if info.os_type == "windows":
            return True  # Windows默认有GUI
        if info.os_type == "macos":
            return True  # macOS默认有GUI
        if info.os_type == "linux":
            return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        return False

    # ── 硬件扫描 ──

    def scan_hardware(self) -> HardwareInfo:
        # 缓存5秒，避免频繁扫描
        if self._hardware_cache and (time.time() - self._cache_time) < 5:
            return self._hardware_cache

        hw = HardwareInfo()
        hw.scan_timestamp = time.time()

        # CPU
        hw.cpu = self._scan_cpu()

        # GPU
        hw.gpus = self._scan_gpus()

        # NPU
        hw.npu = self._scan_npu()

        # 内存
        hw.memory = self._scan_memory()

        # 存储
        hw.storage = self._scan_storage()

        # 传感器
        hw.sensors = self._scan_sensors()

        # 网络
        hw.network = self._scan_network()

        # 电源
        hw.power = self._scan_power()

        self._hardware_cache = hw
        self._cache_time = time.time()
        return hw

    def _scan_cpu(self) -> CpuInfo:
        cpu = CpuInfo()
        try:
            cpu.model = platform.processor() or platform.machine()
            cpu.cores = os.cpu_count() or 1
            cpu.threads = cpu.cores
            cpu.architecture = platform.machine()
        except Exception as e:
            _logger.debug("_scan_cpu 操作失败: %s", e)
        try:
            if sys.platform == "win32":
                # [P515 修复] Windows 去 psutil：win32_ctypes.cpu_times 两次采样
                # 差求使用率 + 注册表读频率。失败 → 降级 0（P143 L8）。
                _t = _w32.cpu_times()
                if _t:
                    prev = getattr(self, "_cpu_times_prev", None)
                    if prev:
                        di = _t[0] - prev[0]
                        dk = _t[1] - prev[1]
                        du = _t[2] - prev[2]
                        dt = (dk - di) + du
                        if dt > 0:
                            cpu.usage_percent = max(
                                0.0, min(100.0, 100.0 * (1.0 - di / dt)))
                    self._cpu_times_prev = _t
                try:
                    import winreg
                    k = winreg.OpenKey(
                        winreg.HKEY_LOCAL_MACHINE,
                        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
                    try:
                        val, _ = winreg.QueryValueEx(k, "~MHz")
                        cpu.frequency_mhz = float(val)
                    finally:
                        winreg.CloseKey(k)
                except Exception as e:
                    _logger.debug("_scan_cpu 操作失败: %s", e)
            else:
                import psutil
                cpu.usage_percent = psutil.cpu_percent(interval=0.1)
                freq = psutil.cpu_freq()
                if freq:
                    cpu.frequency_mhz = freq.current
        except ImportError as e:
            _logger.debug("_scan_cpu 操作失败: %s", e)
        return cpu

    def _scan_gpus(self) -> List[GpuInfo]:
        gpus = []
        # NVIDIA GPU
        try:
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)  # [P877] 弹窗治理
            )
            if result.returncode == 0:
                for i, line in enumerate(result.stdout.strip().split("\n")):
                    if line:
                        parts = line.split(",")
                        g = GpuInfo(
                            name=parts[0].strip(),
                            vendor="nvidia",
                            memory_mb=int(parts[1].strip()) if len(parts) > 1 else 0,
                            driver_version=parts[2].strip() if len(parts) > 2 else "",
                            device_index=i,
                            is_available=True,
                        )
                        gpus.append(g)
        except Exception as e:
            _logger.debug("_scan_gpus 操作失败: %s", e)

        # Intel GPU (Arc / 核显)
        try:
            import torch
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                for i in range(torch.xpu.device_count()):
                    props = torch.xpu.get_device_properties(i)
                    g = GpuInfo(
                        name=getattr(props, "name", f"Intel XPU {i}"),
                        vendor="intel",
                        memory_mb=int(getattr(props, "total_memory", 0) / (1024 * 1024)),
                        driver_version="",
                        device_index=i,
                        is_available=True,
                    )
                    gpus.append(g)
        except Exception as e:
            _logger.debug("_scan_gpus 操作失败: %s", e)

        # AMD GPU
        try:
            import torch
            if hasattr(torch, "hip") and torch.hip.is_available():
                for i in range(torch.hip.device_count()):
                    props = torch.hip.get_device_properties(i)
                    g = GpuInfo(
                        name=getattr(props, "name", f"AMD GPU {i}"),
                        vendor="amd",
                        memory_mb=int(getattr(props, "total_memory", 0) / (1024 * 1024)),
                        device_index=i,
                        is_available=True,
                    )
                    gpus.append(g)
        except Exception as e:
            _logger.debug("_scan_gpus 操作失败: %s", e)

        # [P1028] Intel Arc/核显兜底：主进程 torch.xpu 已被 P610 禁用（SYCL 不进主进程，
        # XPU 推理走 worker）→ 上面的 torch 分支永远 False → OSAL 把 31.4GB+Arc16GB 的
        # 机器判成 light（d_model=64/1层，训练退化成玩具模型）。
        # 用 WMI Win32_VideoController 补检测（排除向日葵/Oray 等虚拟显示驱动）。
        if not any(getattr(g, "vendor", "") == "intel" for g in gpus):
            try:
                import json as _json
                import re as _re
                import subprocess as _sp

                _ps = ("Get-CimInstance Win32_VideoController | "
                       "Select-Object Name,AdapterRAM | ConvertTo-Json -Compress")
                _r = _sp.run(["powershell", "-NoProfile", "-Command", _ps],
                             capture_output=True, text=True, timeout=10,
                             creationflags=getattr(_sp, "CREATE_NO_WINDOW", 0))
                if _r.returncode == 0 and (_r.stdout or "").strip():
                    _items = _json.loads(_r.stdout)
                    if isinstance(_items, dict):
                        _items = [_items]
                    _virtual_kw = ("virtual", "iddriver", "oray", "basic display",
                                   "remote", "mirror")
                    for _it in _items:
                        _name = str(_it.get("Name") or "")
                        _low = _name.lower()
                        if "intel" not in _low or any(k in _low for k in _virtual_kw):
                            continue
                        _ram = int(_it.get("AdapterRAM") or 0)
                        # AdapterRAM 是 uint32（>4GB 会被截断）；名称里的 "(16GB)" 才是真实显存
                        _m = _re.search(r"(\d+)\s*GB", _name, _re.IGNORECASE)
                        _mem_mb = (int(_m.group(1)) * 1024 if _m
                                   else (_ram // (1024 * 1024) if _ram > 0 else 4096))
                        gpus.append(GpuInfo(
                            name=_name, vendor="intel", memory_mb=_mem_mb,
                            driver_version="", device_index=len(gpus),
                            is_available=True,
                        ))
            except Exception as e:
                _logger.debug("_scan_gpus 操作失败: %s", e)

        return gpus

    def _scan_npu(self) -> Optional[NpuInfo]:
        # Intel NPU (OpenVINO)
        try:
            from openvino.runtime import Core
            core = Core()
            devices = core.available_devices
            for dev in devices:
                if "NPU" in dev.upper():
                    return NpuInfo(
                        name=f"Intel NPU ({dev})",
                        vendor="intel",
                        tops=0.0,  # OpenVINO不直接提供TOPS
                        driver_version="",
                        is_available=True,
                    )
        except Exception as e:
            _logger.debug("_scan_npu 操作失败: %s", e)
        return None

    def _scan_memory(self) -> MemoryInfo:
        mem = MemoryInfo()
        try:
            if sys.platform == "win32":
                # [P515 修复] Windows 去 psutil：win32_ctypes.GlobalMemoryStatusEx
                _st = _w32.mem_status()
                if _st:
                    mem.total_gb = round(_st[0] / (1024 ** 3), 1)
                    mem.available_gb = round(_st[1] / (1024 ** 3), 1)
                    mem.used_percent = float(_st[2])
                    mem.swap_total_gb = round(_st[3] / (1024 ** 3), 1)
                    mem.swap_used_gb = round((_st[3] - _st[4]) / (1024 ** 3), 1)
            else:
                import psutil
                vmem = psutil.virtual_memory()
                mem.total_gb = round(vmem.total / (1024 ** 3), 1)
                mem.available_gb = round(vmem.available / (1024 ** 3), 1)
                mem.used_percent = vmem.percent
                swap = psutil.swap_memory()
                mem.swap_total_gb = round(swap.total / (1024 ** 3), 1)
                mem.swap_used_gb = round(swap.used / (1024 ** 3), 1)
        except ImportError as e:
            _logger.debug("_scan_memory 操作失败: %s", e)
        return mem

    def _scan_storage(self) -> List[StorageInfo]:
        storages = []
        try:
            if sys.platform == "win32":
                # [P515 修复] Windows 去 psutil：WMI Win32_LogicalDisk
                # （DriveType=3 本地盘；psutil 磁盘枚举在 Job Object 下同理有触发隐患）
                rows = self.run_wmi_query(
                    "Win32_LogicalDisk",
                    ["DeviceID", "Size", "FreeSpace", "FileSystem", "DriveType"],
                    timeout=15.0)
                for row in rows:
                    try:
                        if int(row.get("DriveType") or 0) != 3:
                            continue
                        size = int(row.get("Size") or 0)
                        free = int(row.get("FreeSpace") or 0)
                        if size <= 0:
                            continue
                        s = StorageInfo(
                            path=str(row.get("DeviceID") or ""),
                            total_gb=round(size / (1024 ** 3), 1),
                            free_gb=round(free / (1024 ** 3), 1),
                            fs_type=str(row.get("FileSystem") or ""),
                        )
                        storages.append(s)
                    except (TypeError, ValueError):
                        continue
            else:
                import psutil
                for part in psutil.disk_partitions():
                    try:
                        usage = psutil.disk_usage(part.mountpoint)
                        s = StorageInfo(
                            path=part.mountpoint,
                            total_gb=round(usage.total / (1024 ** 3), 1),
                            free_gb=round(usage.free / (1024 ** 3), 1),
                            fs_type=part.fstype,
                        )
                        storages.append(s)
                    except Exception as e:
                        _logger.debug("_scan_storage 操作失败: %s", e)
        except ImportError as e:
            _logger.debug("_scan_storage 操作失败: %s", e)
        return storages

    def _scan_sensors(self) -> SensorData:
        sensors = SensorData()
        # 摄像头检测（[P490 加固] 原实现 cv2.VideoCapture(0-2) 循环枚举：
        # obsensor/ffmpeg DLL 加载失败会进程级崩溃 0xc06d007f——Python
        # try/except 无法捕获（实测 OSAL 扫描即服务端启动即退）。
        # Windows 改 PnP 设备预检，不触发 cv2 DLL 加载。）
        try:
            import sys
            if sys.platform == "win32":
                import subprocess
                _cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # [P877] 弹窗治理：powershell 探测不弹控制台窗
                r = subprocess.run(
                    ["powershell", "-NoProfile", "-Command",
                     "Get-PnpDevice -Class Camera -Status OK | Measure-Object | Select -Expand Count"],
                    capture_output=True, text=True, timeout=10, creationflags=_cf)
                n = int((r.stdout or "0").strip() or "0")
                for i in range(min(n, 3)):
                    sensors.cameras.append({"index": i, "available": True})
            else:
                import cv2
                for i in range(3):
                    cap = cv2.VideoCapture(i)
                    if cap.isOpened():
                        sensors.cameras.append({"index": i, "available": True})
                        cap.release()
        except Exception as e:
            _logger.debug("_scan_sensors 操作失败: %s", e)
        # 麦克风检测（简单检测）
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            for d in devices:
                if d.get("max_input_channels", 0) > 0:
                    sensors.microphones.append({"name": d["name"], "channels": d["max_input_channels"]})
                if d.get("max_output_channels", 0) > 0:
                    sensors.speakers.append({"name": d["name"], "channels": d["max_output_channels"]})
        except Exception as e:
            _logger.debug("_scan_sensors 操作失败: %s", e)
        return sensors

    def _scan_network(self) -> NetworkInfo:
        net = NetworkInfo()
        if os.name == "nt":
            # [P515 修复] Windows 去 psutil（Job Object 下可触发静默退出/崩溃）；
            # 网络非进程/内存类，保守探测连通性，不枚举网卡。
            try:
                import socket
                socket.create_connection(("223.5.5.5", 53), timeout=1).close()
                net.is_connected = True
                net.ip_address = socket.gethostbyname(socket.gethostname())
            except Exception:
                net.is_connected = False
            return net
        try:
            import psutil
            net.interfaces = []
            for name, addrs in psutil.net_if_addrs().items():
                for addr in addrs:
                    if addr.family.name == "AF_INET":
                        net.interfaces.append({"name": name, "ip": addr.address})
                        if not net.ip_address:
                            net.ip_address = addr.address
            net.is_connected = bool(net.interfaces)
            # 连接类型简单判断
            if any("wlan" in n["name"].lower() or "wi-fi" in n["name"].lower()
                   for n in net.interfaces):
                net.connection_type = "wifi"
            elif any("eth" in n["name"].lower() or "ethernet" in n["name"].lower()
                     for n in net.interfaces):
                net.connection_type = "ethernet"
        except Exception as e:
            _logger.debug("_scan_network 操作失败: %s", e)
        return net

    def _scan_power(self) -> PowerInfo:
        power = PowerInfo()
        if os.name == "nt":
            # [P515 修复] Windows ctypes 直读电池（去 psutil）
            try:
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _b = _w32.battery_status()
                if _b and _b[1] not in (0xFF, 128) and _b[2] != 255:
                    power.has_battery = True
                    power.battery_percent = float(_b[2])
                    power.power_mode = "ac" if _b[0] else "battery"
                    power.is_charging = bool(_b[0])
            except Exception as e:
                _logger.debug("_scan_power 操作失败: %s", e)
            return power
        try:
            import psutil
            batt = psutil.sensors_battery()
            if batt:
                power.has_battery = True
                power.battery_percent = batt.percent
                power.is_charging = batt.power_plugged
                power.power_mode = "ac" if batt.power_plugged else "battery"
        except ImportError as e:
            _logger.debug("_scan_power 操作失败: %s", e)
        return power

    # ── 文件系统 ──

    def read_file(self, path: str) -> Optional[bytes]:
        try:
            with open(path, "rb") as f:
                return f.read()
        except Exception as e:
            _logger.debug("read_file失败 %s: %s", path, e)
            return None

    def write_file(self, path: str, data: bytes) -> bool:
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
            return True
        except Exception as e:
            _logger.debug("write_file失败 %s: %s", path, e)
            return False

    def list_dir(self, path: str) -> List[str]:
        try:
            return os.listdir(path)
        except Exception as e:
            _logger.debug("list_dir失败 %s: %s", path, e)
            return []

    def make_dir(self, path: str) -> bool:
        try:
            os.makedirs(path, exist_ok=True)
            return True
        except Exception as e:
            _logger.debug("make_dir失败 %s: %s", path, e)
            return False

    # ── 进程管理 ──

    def enable_process_tree_kill(self) -> bool:
        """[P484] Windows Job Object + KILL_ON_JOB_CLOSE：主进程关闭→系统自动终止全部子进程。

        架构铁律落实：子进程只能经主进程(start_process)启动，父死时子进程不得悬空直连
        系统/硬件。KILL_ON_JOB_CLOSE 须经 JobObjectExtendedLimitInformation 设置
        （Basic 结构单设该 flag 在 Win10/11 报 ERROR_INVALID_PARAMETER 87，实测 Extended 可行）。
        """
        import sys as _sys
        if _sys.platform != "win32":
            return False
        try:
            import win32job
            job = win32job.CreateJobObject(None, "tiandao_proc_tree_job")
            ext = win32job.QueryInformationJobObject(
                job, win32job.JobObjectExtendedLimitInformation)
            ext["BasicLimitInformation"]["LimitFlags"] |= (
                win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
            win32job.SetInformationJobObject(
                job, win32job.JobObjectExtendedLimitInformation, ext)
            self._job_handle = job
            return True
        except Exception as e:
            _logger.debug("enable_process_tree_kill失败(需pywin32): %s", e)
            return False

    def _assign_to_job(self, proc) -> None:
        """[P484] 把 subprocess.Popen 子进程 Assign 到 Job Object（父死自动终止）。"""
        job = getattr(self, "_job_handle", None)
        if not job:
            return
        try:
            import win32job, win32api, win32con
            h_proc = win32api.OpenProcess(
                win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE,
                0, int(proc.pid))
            if h_proc:
                win32job.AssignProcessToJobObject(job, h_proc)
                win32api.CloseHandle(h_proc)
        except Exception as e:
            _logger.debug("_assign_to_job 操作失败: %s", e)

    def start_process(self, cmd: str, args: Optional[List[str]] = None) -> Optional[int]:
        try:
            import subprocess
            full_cmd = [cmd] + (args or [])
            proc = subprocess.Popen(full_cmd, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._assign_to_job(proc)  # [P484] 父死子亡：子进程随主进程终止
            return proc.pid
        except Exception as e:
            _logger.debug("start_process失败 %s: %s", cmd, e)
            return None

    # ── [P398] 进程查询扩展（已拆至 ProcessQueryMixin，P515 去 psutil） ──
    # stop_process / get_processes_by_cmdline / process_exists /
    # get_process_start_time 见 process_query_mixin.py（Windows ctypes/WMI 直调）

    # ── [P398] WMI 查询（仅 Windows，内部用 powershell 封装） ──

    def run_wmi_query(self, query: str, properties: List[str],
                      timeout: float = 10.0) -> List[Dict[str, Any]]:
        """执行 WMI 查询（Windows 用 powershell，非 Windows 返回空列表）"""
        if sys.platform != "win32":
            return []
        import json as _json
        import subprocess as _sp
        try:
            prop_str = ",".join(properties)
            ps_cmd = f"Get-CimInstance {query} | Select-Object {prop_str} | ConvertTo-Json -Depth 2"
            result = _sp.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
                capture_output=True, text=True, timeout=timeout
            )
            if result.returncode != 0 or not result.stdout.strip():
                return []
            data = _json.loads(result.stdout)
            if isinstance(data, dict):
                data = [data]
            return data
        except Exception as e:
            _logger.debug("run_wmi_query失败 %s: %s", query, e)
            return []

    def run_wmi_filter_query(self, query: str, filter_clause: str,
                             properties: List[str], timeout: float = 10.0) -> List[Dict[str, Any]]:
        """执行带 -Filter 条件的 WMI 查询（非 Windows 返回空列表）"""
        if sys.platform != "win32":
            return []
        import json as _json
        import subprocess as _sp
        try:
            prop_str = ",".join(properties)
            ps_cmd = (f"Get-CimInstance {query} -Filter \"{filter_clause}\" | "
                      f"Select-Object {prop_str} | ConvertTo-Json -Depth 2")
            result = _sp.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
                capture_output=True, text=True, timeout=timeout
            )
            if result.returncode != 0 or not result.stdout.strip():
                return []
            data = _json.loads(result.stdout)
            if isinstance(data, dict):
                data = [data]
            return data
        except Exception as e:
            _logger.debug("run_wmi_filter_query失败 %s: %s", query, e)
            return []

    # ── 网络 ──

    def http_get(self, url: str, timeout: float = 30.0) -> Optional[bytes]:
        try:
            import urllib.request
            req = urllib.request.Request(url, headers={"User-Agent": "TiandaoSystem/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:
            _logger.debug("http_get失败 %s: %s", url, e)
            return None

    def http_post(self, url: str, data: bytes, timeout: float = 30.0) -> Optional[bytes]:
        try:
            import urllib.request
            req = urllib.request.Request(url, data=data, method="POST",
                                         headers={"User-Agent": "TiandaoSystem/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:
            _logger.debug("http_post失败 %s: %s", url, e)
            return None

    # ── 系统交互（平台特定，覆盖基类） ──

    def show_notification(self, title: str, message: str) -> bool:
        info = self.get_platform_info()
        try:
            if info.os_type == "windows":
                # 优先 win10toast；缺失时回退 powershell Toast（OSAL 内部封装允许）
                try:
                    from win10toast import ToastNotifier
                    ToastNotifier().show_toast(title, message, duration=5)
                    return True
                except ImportError as e:
                    _logger.debug("show_notification 操作失败: %s", e)
                try:
                    import subprocess
                    subprocess.run([
                        "powershell", "-NoProfile", "-Command",
                        f'[Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,'
                        f'ContentType=WindowsRuntime]::CreateToastNotifier("{title}").Show('
                        f'[Windows.UI.Notifications.ToastNotification]::new('
                        f'[Windows.Data.Xml.Dom.XmlDocument]::new().LoadXml('
                        f'"<toast><visual><binding template=\'ToastGeneric\'>'
                        f'<text>{title}</text><text>{message}</text>'
                        f'</binding></visual></toast>")))'
                    ], capture_output=True, timeout=5)
                    return True
                except Exception as e:
                    _logger.debug("show_notification 操作失败: %s", e)
            elif info.os_type == "linux":
                try:
                    import subprocess
                    subprocess.run(["notify-send", title, message], timeout=5)
                    return True
                except Exception as e:
                    _logger.debug("show_notification 操作失败: %s", e)
            elif info.os_type == "macos":
                try:
                    import subprocess
                    subprocess.run(["osascript", "-e",
                                    f'display notification "{message}" with title "{title}"'],
                                   timeout=5)
                    return True
                except Exception as e:
                    _logger.debug("show_notification 操作失败: %s", e)
        except Exception as e:
            _logger.debug("show_notification 操作失败: %s", e)
        return False

    def open_url(self, url: str) -> bool:
        try:
            import webbrowser
            webbrowser.open(url)
            return True
        except Exception:
            return False

    # ── [P398] 系统交互扩展（os_shell 下沉；平台特定命令封装在适配器内） ──

    def lock_screen(self) -> bool:
        try:
            info = self.get_platform_info()
            if info.os_type == "windows":
                import subprocess as _sp
                _sp.run(["rundll32.exe", "user32.dll,LockWorkStation"], timeout=5)
                return True
            elif info.os_type == "linux":
                import subprocess as _sp
                # 优先 loginctl（无桌面依赖），回退 xdg-screensaver
                try:
                    _sp.run(["loginctl", "lock-session"], timeout=5)
                    return True
                except Exception as e:
                    _logger.debug("lock_screen 操作失败: %s", e)
                try:
                    _sp.run(["xdg-screensaver", "lock"], timeout=5)
                    return True
                except Exception as e:
                    _logger.debug("lock_screen 操作失败: %s", e)
            elif info.os_type == "macos":
                import subprocess as _sp
                _sp.run(["/System/Library/CoreServices/Menu Extras/User.menu/Contents/Resources/CGSession", "-suspend"], timeout=5)
                return True
        except Exception as e:
            _logger.debug("lock_screen失败: %s", e)
        return False

    def set_volume(self, percent: int) -> bool:
        percent = max(0, min(100, int(percent)))
        try:
            info = self.get_platform_info()
            if info.os_type == "windows":
                ok = self._win32_volume(percent)
                return ok
            elif info.os_type == "linux":
                import subprocess as _sp
                try:
                    _sp.run(["amixer", "-q", "set", "Master", f"{percent}%"], timeout=5)
                    return True
                except Exception as e:
                    _logger.debug("set_volume 操作失败: %s", e)
                try:
                    _sp.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{percent}%"], timeout=5)
                    return True
                except Exception as e:
                    _logger.debug("set_volume 操作失败: %s", e)
            elif info.os_type == "macos":
                import subprocess as _sp
                _sp.run(["osascript", "-e", f"set volume output volume {percent}"], timeout=5)
                return True
        except Exception as e:
            _logger.debug("set_volume失败: %s", e)
        return False

    def get_volume(self) -> Optional[int]:
        try:
            info = self.get_platform_info()
            if info.os_type == "windows":
                return self._win32_volume(None)
            elif info.os_type == "linux":
                import subprocess as _sp
                try:
                    r = _sp.run(["amixer", "-M", "get", "Master"],
                                 capture_output=True, text=True, timeout=5)
                    import re
                    m = re.search(r'\[(\d+)%\]', r.stdout)
                    if m:
                        return max(0, min(100, int(m.group(1))))
                except Exception as e:
                    _logger.debug("get_volume 操作失败: %s", e)
                try:
                    r = _sp.run(["pactl", "get-sink-volume", "@DEFAULT_SINK@"],
                                 capture_output=True, text=True, timeout=5)
                    import re
                    m = re.search(r'(\d+)%', r.stdout)
                    if m:
                        return max(0, min(100, int(m.group(1))))
                except Exception as e:
                    _logger.debug("get_volume 操作失败: %s", e)
            elif info.os_type == "macos":
                import subprocess as _sp
                r = _sp.run(["osascript", "-e", "output volume of (get volume settings)"],
                            capture_output=True, text=True, timeout=5)
                if r.returncode == 0 and r.stdout.strip():
                    return max(0, min(100, int(r.stdout.strip())))
        except Exception as e:
            _logger.debug("get_volume失败: %s", e)
        return None

    def _win32_volume(self, percent: Optional[int]) -> Optional[int]:
        """Windows 音量读写（ctypes 直调 IAudioEndpointVolume，无子进程依赖）

        percent=None → 读取并返回 0-100；否则设置并返回 True。
        音频端点不支持 IAudioEndpointVolume 或调用失败时：
          读返回 None，写返回 False（L8 降级）。
        """
        import ctypes
        import struct
        from ctypes import c_void_p, c_int, c_float, c_ubyte, POINTER, byref, cast, Structure

        class _GUID(Structure):
            _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16),
                        ("Data3", ctypes.c_uint16), ("Data4", c_ubyte * 8)]

        def _mk_guid(s):
            s = s.strip("{}").replace("-", "")
            return _GUID(int(s[0:8], 16), int(s[8:12], 16), int(s[12:16], 16),
                         (c_ubyte * 8)(*bytes.fromhex(s[16:32])))

        CLSCTX_ALL = 0x17
        eRender, eConsole = 0, 0
        try:
            ole32 = ctypes.oledll.ole32
            ole32.CoInitialize(None)
            enum_ptr = c_void_p()
            r = ole32.CoCreateInstance(
                byref(_mk_guid("BCDE0395-E52F-467C-8E3D-C4579291692E")), None,
                CLSCTX_ALL,
                byref(_mk_guid("A95664D2-9614-4F35-A746-DE8DB63617E6")),
                byref(enum_ptr))
            if r != 0 or not enum_ptr.value:
                return None if percent is None else False
            vt = cast(enum_ptr, POINTER(POINTER(c_void_p))).contents
            GET_DEFAULT = ctypes.WINFUNCTYPE(c_int, c_void_p, c_int, c_int, POINTER(c_void_p))
            get_default = cast(vt[4], GET_DEFAULT)
            dev_ptr = c_void_p()
            r = get_default(enum_ptr, eRender, eConsole, byref(dev_ptr))
            if r != 0 or not dev_ptr.value:
                return None if percent is None else False
            vt2 = cast(dev_ptr, POINTER(POINTER(c_void_p))).contents
            ACTIVATE = ctypes.WINFUNCTYPE(
                c_int, c_void_p, POINTER(_GUID), c_int, c_void_p, POINTER(c_void_p))
            activate = cast(vt2[3], ACTIVATE)
            vol_ptr = c_void_p()
            r = activate(dev_ptr, byref(_mk_guid("5DFF9DC0-20C3-41D4-9D4E-66C9E4A2B2C0")),
                         CLSCTX_ALL, None, byref(vol_ptr))
            if r != 0 or not vol_ptr.value:
                return None if percent is None else False
            vt3 = cast(vol_ptr, POINTER(POINTER(c_void_p))).contents
            GET_VOL = ctypes.WINFUNCTYPE(c_int, c_void_p, POINTER(c_float))
            get_vol = cast(vt3[9], GET_VOL)
            SET_VOL = ctypes.WINFUNCTYPE(c_int, c_void_p, c_float, c_void_p)
            set_vol = cast(vt3[7], SET_VOL)
            if percent is None:
                f = c_float(0.0)
                r = get_vol(vol_ptr, byref(f))
                return max(0, min(100, int(round(f.value * 100)))) if r == 0 else None
            else:
                r = set_vol(vol_ptr, c_float(percent / 100.0), None)
                return r == 0
        except Exception as e:
            _logger.debug("_win32_volume失败: %s", e)
            return None if percent is None else False
        finally:
            try:
                ctypes.oledll.ole32.CoUninitialize()
            except Exception as e:
                _logger.debug("_win32_volume 操作失败: %s", e)

    def sleep_system(self) -> bool:
        try:
            info = self.get_platform_info()
            if info.os_type == "windows":
                import subprocess as _sp
                _sp.run(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"], timeout=5)
                return True
            elif info.os_type == "linux":
                import subprocess as _sp
                _sp.run(["systemctl", "suspend"], timeout=5)
                return True
            elif info.os_type == "macos":
                import subprocess as _sp
                _sp.run(["pmset", "sleepnow"], timeout=5)
                return True
        except Exception as e:
            _logger.debug("sleep_system失败: %s", e)
        return False

    def launch_app(self, app_name: str, path: Optional[str] = None) -> bool:
        try:
            info = self.get_platform_info()
            import subprocess as _sp
            if info.os_type == "windows":
                mapping = {
                    "notepad": ["notepad.exe"],
                    "calc": ["calc.exe"],
                    "explorer": ["explorer.exe", path or os.path.expanduser("~")],
                    "terminal": ["cmd.exe"],
                }
            elif info.os_type == "linux":
                mapping = {
                    "notepad": ["gedit"],
                    "calc": ["gnome-calculator"],
                    "explorer": ["xdg-open", path or os.path.expanduser("~")],
                    "terminal": ["x-terminal-emulator"],
                }
            elif info.os_type == "macos":
                mapping = {
                    "notepad": ["open", "-a", "TextEdit"],
                    "calc": ["open", "-a", "Calculator"],
                    "explorer": ["open", path or os.path.expanduser("~")],
                    "terminal": ["open", "-a", "Terminal"],
                }
            else:
                return False
            cmd = mapping.get(app_name)
            if not cmd:
                _logger.debug("launch_app未知应用: %s", app_name)
                return False
            # [P728] 非侵入：Windows GUI 应用后台启动不弹窗不激活——
            # CREATE_NO_WINDOW 禁控制台窗口；STARTUPINFO SW_HIDE 隐藏应用首窗
            # （不抢用户焦点、不窗口弹出干扰，P727 Phase 1 项 1）。
            _creation = 0
            _startup = None
            _before_windows = set()
            if info.os_type == "windows":
                import ctypes as _ct0
                _creation = getattr(_sp, "CREATE_NO_WINDOW", 0)
                _startup = _sp.STARTUPINFO()
                _startup.dwFlags |= getattr(_sp, "STARTF_USESHOWWINDOW", 0)
                _startup.wShowWindow = getattr(_sp, "SW_HIDE", 0)
                # 启动前记录现有窗口句柄（兜底隐藏只藏"新出现的窗口"，不误伤既有窗口）
                try:
                    _u32 = _ct0.windll.user32
                    _cb_t = _ct0.WINFUNCTYPE(_ct0.c_bool, _ct0.c_void_p, _ct0.c_void_p)
                    _pre_cb = _cb_t(lambda _hwnd, _l: (_before_windows.add(int(_hwnd)), True)[1])
                    _u32.EnumWindows(_pre_cb, 0)
                except Exception as e:
                    _logger.debug("launch_app 操作失败: %s", e)
            _proc = _sp.Popen(cmd, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL,
                              creationflags=_creation, startupinfo=_startup)
            # [P728] 兜底隐藏：部分现代应用（UWP notepad/calc 等）忽略 STARTUPINFO，
            # 且存根进程（notepad.exe）立即退出、窗口属宿主进程——按 PID 枚举无效；
            # 改为后台线程延迟枚举"启动前不存在的新窗口" ShowWindow(SW_HIDE)。
            if info.os_type == "windows":
                import threading as _th
                _before = _before_windows

                def _hide_new_windows():
                    import time as _t, ctypes as _ct
                    _t.sleep(0.8)  # 等窗口创建（Popen 立即返回，窗口稍后创建）
                    try:
                        _u32 = _ct.windll.user32
                        _cb_t2 = _ct.WINFUNCTYPE(_ct.c_bool, _ct.c_void_p, _ct.c_void_p)

                        def _cb(_hwnd, _lparam):
                            _hid = int(_hwnd)
                            if _hid not in _before and _u32.IsWindowVisible(_hid):
                                _u32.ShowWindow(_hid, 0)  # SW_HIDE
                            return True

                        _u32.EnumWindows(_cb_t2(_cb), 0)
                    except Exception as e:
                        _logger.debug("_hide_new_windows 操作失败: %s", e)

                _th.Thread(target=_hide_new_windows, daemon=True).start()
            return True
        except Exception as e:
            _logger.debug("launch_app失败 %s: %s", app_name, e)
            return False

    def close_app(self, app_name: str) -> bool:
        """按进程名关闭应用（psutil 跨平台；app_name 同 launch_app 映射）"""
        try:
            import psutil
            info = self.get_platform_info()
            if info.os_type == "windows":
                names = {
                    "notepad": ["notepad.exe"],
                    "calc": ["calc.exe"],
                    "explorer": ["explorer.exe"],
                    "terminal": ["cmd.exe"],
                }.get(app_name)
            elif info.os_type == "linux":
                names = {
                    "notepad": ["gedit"],
                    "calc": ["gnome-calculator"],
                    "terminal": ["x-terminal-emulator"],
                }.get(app_name)
            elif info.os_type == "macos":
                names = {
                    "notepad": ["TextEdit"],
                    "calc": ["Calculator"],
                    "terminal": ["Terminal"],
                }.get(app_name)
            else:
                return False
            if not names:
                _logger.debug("close_app未知应用: %s", app_name)
                return False
            if info.os_type == "windows":
                # [P515 修复] Windows 去 psutil.process_iter（Job Object 下可触发
                # 静默退出/崩溃）；用 taskkill 按镜像名杀（映射表已在上面给出 exe 名）。
                import subprocess
                for n in names:
                    try:
                        subprocess.run(
                            ["taskkill", "/IM", n, "/F"],
                            capture_output=True, timeout=8, check=False,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # [P877] 弹窗治理
                        )
                        killed = True
                    except Exception:
                        continue
                return killed
            killed = False
            for proc in psutil.process_iter(["name"]):
                try:
                    pname = (proc.info.get("name") or "").lower()
                    if any(pname == n.lower() for n in names):
                        proc.terminate()
                        killed = True
                except Exception:
                    continue
            return killed
        except Exception as e:
            _logger.debug("close_app失败 %s: %s", app_name, e)
            return False

    # ── [P413] 文件系统信息 ──

    def get_fs_type(self, path: str = ".") -> str:
        """获取文件系统类型，失败返回 unknown"""
        try:
            import platform
            if self.is_windows():
                return "NTFS"
            elif self.is_linux():
                return "ext4"
            elif self.is_macos():
                return "APFS"
            else:
                return "unknown"
        except Exception:
            return "unknown"

    def is_fs_case_sensitive(self, path: str = ".") -> bool:
        """文件系统是否区分大小写（Windows 不区分，Linux 区分）"""
        return not self.is_windows()

