# -*- coding: utf-8 -*-
"""P196 移动端OS抽象适配器 — MobileOSAdapter

继承OSAbstractionLayer基类（机制同步，复用全部接口和AdaptiveConfig），
实现移动端（Android/手机/嵌入式）平台适配：

  - 平台信息：android/mobile载体检测
  - 硬件扫描：摄像头/麦克风/扬声器/IMU/GPS/光线/接近/触摸屏
              + 电池/温度/网络（wifi/蜂窝）/CPU/内存/存储
  - 自适应配置：复用基类mobile模式（d_model=64/NPU/低功耗）
  - 文件/进程/网络/系统交互：Android路径适配，缺失降级（L8）

资源约束（手机<桌面）：所有探测轻量化，不可用功能返回None/空结果不报错。

创建：2026-09-07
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

_logger = logging.getLogger(__name__)

# Android专属模块（仅Android环境存在，缺失时降级）
try:
    import android  # type: ignore  # noqa: F401
    _ANDROID = True
except ImportError:
    _ANDROID = False


class MobileOSAdapter(OSAbstractionLayer):
    """移动端OS抽象适配器

    适用Android手机/平板/嵌入式移动设备。
    在非Android环境（PC开发）运行时，所有移动专属探测返回空/降级，
    与GenericOSAdapter一致的L8降级策略。
    """

    def __init__(self, mock_sensors: bool = False):
        self._platform_info: Optional[PlatformInfo] = None
        self._hardware_cache: Optional[HardwareInfo] = None
        self._cache_time: float = 0.0
        self._cache_ttl: float = 5.0          # 移动端扫描缓存5秒（省电）
        self._android_module = _ANDROID       # android模块是否可导入（仅传感器高级API）
        # 平台检测：不依赖android模块，Termux里platform.system()直接返回"Android"
        self._android_available = self._detect_android_platform()
        # [规则R 2026-10-08] 模拟传感器仅显式启用（mock_sensors=True）。
        # 禁止"非 Android 自动启用模拟"：非 Android 环境传感器读取返回空（诚实暴露
        # unavailable），不假装有数据；模拟数据只服务显式声明的开发/测试闭环。
        self._mock_sensors = mock_sensors

    @staticmethod
    def _detect_android_platform() -> bool:
        """检测是否真实Android环境（Termux/Linux容器/原生均可）"""
        if platform.system().lower() == "android":
            return True
        if os.path.exists("/system/build.prop"):
            return True
        if "ANDROID_ROOT" in os.environ:
            return True
        if os.path.exists("/system/etc/hosts") and os.path.exists("/proc/self/cmdline"):
            # Android特有：/system目录存在且cmdline可读写
            try:
                with open("/proc/self/cmdline", "rb") as f:
                    f.read()
                return True
            except Exception as e:
                _logger.debug("_detect_android_platform 操作失败: %s", e)
        return False

    # ── 平台信息 ──

    def get_platform_info(self) -> PlatformInfo:
        if self._platform_info is not None:
            return self._platform_info

        info = PlatformInfo()
        info.python_version = sys.version.split()[0]
        info.arch = platform.machine()

        system = platform.system().lower()
        if system == "android":
            info.os_type = "android"
            info.os_version = self._read_android_version()
        elif system == "linux" and (os.path.exists("/system/build.prop")
                                  or "ANDROID_ROOT" in os.environ):
            info.os_type = "android"
            info.os_version = self._read_android_version()
        elif system == "linux":
            info.os_type = "linux"
            info.os_version = platform.release()
        elif system == "windows":
            info.os_type = "windows"
            info.os_version = platform.version()
        elif system == "darwin":
            info.os_type = "macos"
            info.os_version = platform.mac_ver()[0]
        else:
            info.os_type = "unknown"
            info.os_version = system

        # 移动载体：Android或本适配器强制mobile
        info.carrier_type = "mobile"
        info.is_gui_available = True
        self._platform_info = info
        return info

    # ── 硬件扫描 ──

    def scan_hardware(self) -> HardwareInfo:
        now = time.time()
        if (self._hardware_cache is not None
                and now - self._cache_time < self._cache_ttl):
            return self._hardware_cache

        hw = HardwareInfo()
        hw.scan_timestamp = now
        hw.cpu = self._probe_cpu()
        hw.memory = self._probe_memory()
        hw.storage = self._probe_storage()
        hw.sensors = self._probe_sensors()
        hw.network = self._probe_network()
        hw.power = self._probe_power()
        hw.gpus = self._probe_gpus()
        hw.npu = self._probe_npu()

        self._hardware_cache = hw
        self._cache_time = now
        return hw

    def _probe_cpu(self) -> CpuInfo:
        cpu = CpuInfo()
        try:
            import psutil
            cpu.cores = psutil.cpu_count(logical=False) or 0
            cpu.threads = psutil.cpu_count(logical=True) or 0
            cpu.usage_percent = psutil.cpu_percent(interval=None)
            cpu.model = self._android_model_name()
            cpu.architecture = platform.machine()
        except Exception:
            # psutil不可用：读/proc/cpuinfo（Android/Termux通用）
            cpu.model = self._read_cpu_model()
            cpu.architecture = platform.machine()
            try:
                with open("/proc/cpuinfo", "r") as f:
                    content = f.read()
                cpu.threads = content.count("processor")
                # 物理核心数：读cpu cores字段或按physical id去重
                import re as _re
                cores_match = _re.findall(r"cpu cores\s*:\s*(\d+)", content)
                if cores_match:
                    cpu.cores = int(cores_match[0])
                else:
                    physical_ids = set(_re.findall(r"physical id\s*:\s*(\d+)", content))
                    cpu.cores = len(physical_ids) or cpu.threads
            except Exception:
                cpu.cores = os.cpu_count() or 0
                cpu.threads = cpu.cores
        return cpu

    def _probe_memory(self) -> MemoryInfo:
        mem = MemoryInfo()
        try:
            import psutil
            vm = psutil.virtual_memory()
            mem.total_gb = round(vm.total / (1024 ** 3), 2)
            mem.available_gb = round(vm.available / (1024 ** 3), 2)
            mem.used_percent = round(vm.percent, 1)
        except Exception:
            # psutil不可用：读/proc/meminfo（Android/Termux通用）
            try:
                info = {}
                with open("/proc/meminfo", "r") as f:
                    for line in f:
                        parts = line.split(":")
                        if len(parts) == 2:
                            key = parts[0].strip()
                            val = parts[1].strip().split()[0]  # kB值
                            info[key] = int(val)
                total_kb = info.get("MemTotal", 0)
                avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
                mem.total_gb = round(total_kb / (1024 ** 2), 2)
                mem.available_gb = round(avail_kb / (1024 ** 2), 2)
                if total_kb > 0:
                    mem.used_percent = round(
                        (total_kb - avail_kb) / total_kb * 100, 1)
            except Exception as e:
                _logger.debug("_probe_memory 操作失败: %s", e)
        return mem

    def _probe_storage(self) -> List[StorageInfo]:
        storages = []
        paths = ["/sdcard", "/storage/emulated/0", os.path.expanduser("~")]
        try:
            import psutil
            for part in psutil.disk_partitions():
                try:
                    usage = psutil.disk_usage(part.mountpoint)
                    if usage.total <= 0:
                        continue
                    storages.append(StorageInfo(
                        path=part.mountpoint,
                        total_gb=round(usage.total / (1024 ** 3), 2),
                        free_gb=round(usage.free / (1024 ** 3), 2),
                        fs_type=part.fstype,
                    ))
                except Exception:
                    continue
        except Exception as e:
            _logger.debug("_probe_storage 操作失败: %s", e)
        if not storages:
            for p in paths:
                if os.path.isdir(p):
                    try:
                        total, _, free = self._disk_usage(p)
                        storages.append(StorageInfo(
                            path=p,
                            total_gb=round(total / (1024 ** 3), 2),
                            free_gb=round(free / (1024 ** 3), 2),
                        ))
                    except Exception:
                        continue
        return storages

    @staticmethod
    def _disk_usage(path: str):
        import shutil
        usage = shutil.disk_usage(path)
        return usage.total, usage.used, usage.free

    def _probe_sensors(self) -> SensorData:
        """移动传感器探测：Android真实API / sysfs / 显式 mock（开发/测试）

        [规则R 2026-10-08] 非 Android 且未显式 mock_sensors=True 时返回空
        SensorData（诚实 unavailable），不再自动 mock 假装有传感器数据。
        """
        sensors = SensorData()
        if self._android_module:
            self._probe_android_sensors(sensors)
        elif self._android_available:
            # Android平台但无android模块：尝试termux-sensor；仅显式 mock 才补模拟数据
            if not self._probe_termux_sensors(sensors):
                if self._mock_sensors:
                    self._probe_mock_sensors(sensors)
        elif self._mock_sensors:
            self._probe_mock_sensors(sensors)
        return sensors

    def _probe_termux_sensors(self, sensors: SensorData) -> bool:
        """通过termux-sensor命令读取真实传感器（需termux-api包）"""
        try:
            import subprocess
            result = subprocess.run(
                ["termux-sensor", "-s", "accel", "-d", "100", "-n", "1"],
                capture_output=True, text=True, timeout=10)
            if result.returncode == 0 and result.stdout.strip():
                import json as _json
                data = _json.json.loads(result.stdout)
                for k, v in data.items():
                    if "accel" in k.lower() and "values" in v:
                        vals = v["values"]
                        sensors.accelerometer = {
                            "x": vals[0], "y": vals[1], "z": vals[2]}
                sensors.touchscreen = True
                return True
        except Exception as e:
            _logger.debug("_probe_termux_sensors 操作失败: %s", e)
        return False

    def _probe_android_sensors(self, sensors: SensorData) -> None:
        """Android传感器：通过android模块获取（真实设备）"""
        try:
            import android  # type: ignore
            api = android.Android()
            cams = api.cameraGetInfo().result
            if cams:
                for c in cams:
                    sensors.cameras.append({
                        "id": str(c.get("id", 0)),
                        "facing": c.get("facing", "back"),
                    })
            sensors.microphones.append({"id": "mic0", "rate": 48000})
            sensors.speakers.append({"id": "spk0"})
            sensors.touchscreen = True
            accel = api.sensorsGetAccelerometer().result
            gyro = api.sensorsGetGyroscope().result
            if accel:
                sensors.accelerometer = {
                    "x": accel[0], "y": accel[1], "z": accel[2]}
            if gyro:
                sensors.gyroscope = {
                    "x": gyro[0], "y": gyro[1], "z": gyro[2]}
        except Exception as exc:
            _logger.debug("Android传感器探测降级: %s", exc)

    def _probe_mock_sensors(self, sensors: SensorData) -> None:
        """PC开发用模拟传感器（提供完整闭环测试数据）"""
        sensors.cameras.append({"id": "mock0", "facing": "back"})
        sensors.microphones.append({"id": "mock_mic", "rate": 16000})
        sensors.speakers.append({"id": "mock_spk"})
        sensors.touchscreen = True
        sensors.accelerometer = {"x": 0.0, "y": 0.0, "z": 9.81}
        sensors.gyroscope = {"x": 0.0, "y": 0.0, "z": 0.0}

    def _probe_network(self) -> NetworkInfo:
        net = NetworkInfo()
        try:
            import psutil
            addrs = psutil.net_if_addrs()
            for name, infos in addrs.items():
                for info in infos:
                    if info.family == 2 and info.address:
                        net.interfaces.append({
                            "name": name, "ip": info.address})
                        if net.ip_address == "":
                            net.ip_address = info.address
        except Exception:
            # psutil不可用：读/proc/net/dev（Android/Termux通用）
            try:
                with open("/proc/net/dev", "r") as f:
                    for line in f:
                        if ":" in line:
                            iface = line.split(":")[0].strip()
                            if iface and iface != "lo":
                                net.interfaces.append({"name": iface, "ip": ""})
            except Exception as e:
                _logger.debug("_probe_network 操作失败: %s", e)
            # 尝试获取IP（通过ip命令）
            try:
                import subprocess
                result = subprocess.run(
                    ["ip", "-4", "addr", "show"], capture_output=True,
                    text=True, timeout=5)
                if result.returncode == 0:
                    import re as _re
                    for m in _re.finditer(
                            r"inet (\d+\.\d+\.\d+\.\d+).*?(\w+)$",
                            result.stdout, _re.MULTILINE):
                        ip, iface = m.group(1), m.group(2)
                        if not ip.startswith("127."):
                            net.ip_address = ip
                            for i in net.interfaces:
                                if i["name"] == iface:
                                    i["ip"] = ip
                                    break
            except Exception as e:
                _logger.debug("_probe_network 操作失败: %s", e)
        # 连接类型判断
        if self._android_available:
            if any("wlan" in i["name"] or "wifi" in i["name"].lower()
                   for i in net.interfaces):
                net.connection_type = "wifi"
            elif any("rmnet" in i["name"] or "cellular" in i["name"].lower()
                     for i in net.interfaces):
                net.connection_type = "cellular"
            else:
                net.connection_type = "wifi"  # Android默认wifi
        else:
            net.connection_type = "ethernet"
        net.is_connected = bool(net.ip_address) or len(net.interfaces) > 0
        return net

    def _probe_power(self) -> PowerInfo:
        power = PowerInfo()
        if self._android_module:
            try:
                import android  # type: ignore
                api = android.Android()
                level = api.batteryGetLevel().result
                temp = api.batteryGetTemperature().result
                power.has_battery = True
                power.battery_percent = float(level or 0.0)
                power.is_charging = bool(
                    api.batteryGetStatus().result == "charging")
                power.power_mode = ("ac" if power.is_charging
                                   else "battery")
                self._battery_temp = float(temp or 0.0)
                return power
            except Exception as exc:
                _logger.debug("Android电源探测降级: %s", exc)
        # Android sysfs探测（Termux/无android模块通用）
        if self._android_available:
            # 尝试多种电池sysfs路径（不同厂商路径不同）
            for batt_path in ["/sys/class/power_supply/battery",
                              "/sys/class/power_supply/bms",
                              "/sys/class/power_supply/maxfg",
                              "/sys/class/power_supply/pmic"]:
                if not os.path.isdir(batt_path):
                    continue
                try:
                    cap = self._read_sysfs(f"{batt_path}/capacity")
                    if not cap:
                        cap = self._read_sysfs(f"{batt_path}/capacity_raw")
                    status = self._read_sysfs(f"{batt_path}/status", "Unknown")
                    temp = self._read_sysfs(f"{batt_path}/temp", "0")
                    if cap:
                        power.has_battery = True
                        power.battery_percent = float(cap)
                        power.is_charging = status.lower() in (
                            "charging", "full")
                        power.power_mode = ("ac" if power.is_charging
                                           else "battery")
                        self._battery_temp = (
                            float(temp) / 10.0 if temp else 0.0)
                        return power
                except Exception:
                    continue
            # sysfs失败：dumpsys battery（Termux shell通常可用）
            try:
                import subprocess
                result = subprocess.run(
                    ["dumpsys", "battery"], capture_output=True,
                    text=True, timeout=5)
                if result.returncode == 0:
                    for line in result.stdout.splitlines():
                        line = line.strip()
                        if line.startswith("level:"):
                            power.battery_percent = float(
                                line.split(":")[1].strip())
                            power.has_battery = True
                        elif line.startswith("status:"):
                            st = line.split(":")[1].strip().lower()
                            power.is_charging = st in ("2", "charging", "full")
                        elif line.startswith("temperature:"):
                            self._battery_temp = float(
                                line.split(":")[1].strip()) / 10.0
                    if power.has_battery:
                        power.power_mode = ("ac" if power.is_charging
                                           else "battery")
                        return power
            except Exception as e:
                _logger.debug("_probe_power 操作失败: %s", e)
        # 非Android：psutil电池（PC模拟开发）
        try:
            import psutil
            batt = psutil.sensors_battery()
            if batt is not None:
                power.has_battery = True
                power.battery_percent = round(batt.percent, 1)
                power.is_charging = batt.power_plugged
                power.power_mode = ("ac" if batt.power_plugged
                                    else "battery")
        except Exception as e:
            _logger.debug("_probe_power 操作失败: %s", e)
        return power

    def _probe_gpus(self) -> List[GpuInfo]:
        gpus = []
        if self._android_available:
            return gpus  # 手机GPU由NPU/APU承载，不单独建模
        try:
            import psutil
            if not hasattr(psutil, "gpu"):
                return gpus
        except Exception as e:
            _logger.debug("_probe_gpus 操作失败: %s", e)
        return gpus

    def _probe_npu(self) -> Optional[NpuInfo]:
        if not self._android_available:
            return None
        npu = NpuInfo()
        npu.name = "mobile_npu"
        npu.vendor = "arm"
        npu.tops = 10.0  # 移动NPU典型值，可由配置覆盖
        npu.is_available = True
        return npu

    # ── 便捷接口（返回scan_hardware的子字段） ──

    def get_sensor_info(self) -> SensorData:
        """传感器信息（便捷接口，等价scan_hardware().sensors）"""
        return self.scan_hardware().sensors

    def get_power_info(self) -> PowerInfo:
        """电源信息（便捷接口，等价scan_hardware().power）"""
        return self.scan_hardware().power

    def get_network_info(self) -> NetworkInfo:
        """网络信息（便捷接口，等价scan_hardware().network）"""
        return self.scan_hardware().network

    @staticmethod
    def _android_model_name() -> str:
        """Android机型名（非Android返回空）"""
        if _ANDROID:
            try:
                import android  # type: ignore
                return str(android.Android().getBuildModel().result)
            except Exception:
                return "arm64"
        # Termux环境：读build.prop
        model = MobileOSAdapter._read_build_prop("ro.product.model")
        return model or "arm64"

    @staticmethod
    def _read_android_version() -> str:
        """读取Android版本号"""
        ver = MobileOSAdapter._read_build_prop("ro.build.version.release")
        return ver or platform.release()

    @staticmethod
    def _read_build_prop(key: str) -> str:
        """从build.prop读取属性（Termux/Android通用）"""
        for path in ["/system/build.prop", "/vendor/build.prop",
                     "/product/build.prop"]:
            if not os.path.exists(path):
                continue
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.startswith(key + "="):
                            return line.split("=", 1)[1].strip()
            except Exception:
                continue
        return ""

    @staticmethod
    def _read_cpu_model() -> str:
        """读取CPU型号（优先/proc/cpuinfo，其次build.prop）"""
        try:
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    low = line.lower()
                    if low.startswith("hardware") or low.startswith("cpu part"):
                        val = line.split(":", 1)[1].strip()
                        if val:
                            return val
        except Exception as e:
            _logger.debug("_read_cpu_model 操作失败: %s", e)
        # build.prop备选
        for key in ["ro.soc.model", "ro.product.board", "ro.hardware",
                    "ro.product.platform"]:
            val = MobileOSAdapter._read_build_prop(key)
            if val:
                return val
        return MobileOSAdapter._android_model_name() or "arm64"

    @staticmethod
    def _read_sysfs(path: str, default: str = "") -> str:
        """读取sysfs文件（Android设备属性）"""
        try:
            with open(path, "r") as f:
                return f.read().strip()
        except Exception:
            return default

    # ── 文件系统（Android路径适配） ──

    def read_file(self, path: str) -> Optional[bytes]:
        if not os.path.exists(path):
            return None
        try:
            with open(path, "rb") as f:
                return f.read()
        except Exception:
            return None

    def write_file(self, path: str, data: bytes) -> bool:
        try:
            with open(path, "wb") as f:
                f.write(data)
            return True
        except Exception:
            return False

    def list_dir(self, path: str) -> List[str]:
        try:
            return sorted(os.listdir(path))
        except Exception:
            return []

    def make_dir(self, path: str) -> bool:
        try:
            os.makedirs(path, exist_ok=True)
            return True
        except Exception:
            return False

    # ── 进程管理 ──

    def start_process(self, cmd: str,
                      args: Optional[List[str]] = None) -> Optional[int]:
        try:
            import subprocess
            full = [cmd] + (args or [])
            proc = subprocess.Popen(full, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            # [P484] 规则O 父死子亡：子进程 Assign 到主进程 Job Object（若已启用）
            try:
                from common.L3_0_base.os_abstraction import get_os_adapter
                get_os_adapter()._assign_to_job(proc)
            except Exception as e:
                _logger.debug("start_process 操作失败: %s", e)
            return proc.pid
        except Exception:
            return None

    def stop_process(self, pid: int) -> bool:
        try:
            import subprocess
            subprocess.run(["kill", str(pid)], timeout=10)
            return True
        except Exception:
            return False

    # ── 网络 ──

    def http_get(self, url: str, timeout: float = 30.0) -> Optional[bytes]:
        try:
            import urllib.request
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            return None

    def http_post(self, url: str, data: bytes,
                  timeout: float = 30.0) -> Optional[bytes]:
        try:
            import urllib.request
            req = urllib.request.Request(url, data=data,
                                         method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            return None

    # ── 系统交互 ──

    def show_notification(self, title: str, message: str) -> bool:
        if self._android_available:
            try:
                import android  # type: ignore
                api = android.Android()
                api.notify(title, message)
                return True
            except Exception:
                return False
        return False

    def get_clipboard(self) -> Optional[str]:
        if self._android_available:
            try:
                import android  # type: ignore
                return str(android.Android().getClipboard().result)
            except Exception:
                return None
        return None

    def set_clipboard(self, text: str) -> bool:
        if self._android_available:
            try:
                import android  # type: ignore
                android.Android().setClipboard(text)
                return True
            except Exception:
                return False
        return False

    def open_url(self, url: str) -> bool:
        if self._android_available:
            try:
                import android  # type: ignore
                android.Android().startActivity(
                    "android.intent.action.VIEW", url)
                return True
            except Exception:
                return False
        return False

    # ── 移动专属 ──

    def get_battery_temperature(self) -> float:
        """电池温度（摄氏度），不可用返回0.0"""
        return getattr(self, "_battery_temp", 0.0)

    def get_power_mode(self) -> str:
        """当前电源模式：ac / battery / low_power"""
        power = self._probe_power()
        if power.battery_percent < 20.0 and not power.is_charging:
            return "low_power"
        return power.power_mode
