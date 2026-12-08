# -*- coding: utf-8 -*-
"""
OS抽象层基类 — 统一操作系统接口，屏蔽平台差异

P143: 天道系统通过此层访问传统操作系统功能，支持Windows/Linux/macOS/Android/嵌入式。
所有平台适配都继承此基类，不可用的功能返回None或空结果（L8降级）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


# ═══════════════════════════════════════════════════════════════
# 数据类
# ═══════════════════════════════════════════════════════════════

@dataclass
class PlatformInfo:
    """平台信息"""
    os_type: str = "unknown"       # windows / linux / macos / android / embedded
    os_version: str = ""
    arch: str = ""                 # x86_64 / arm64 / armv7 / ...
    carrier_type: str = "unknown"  # laptop / desktop / server / mobile / embedded
    python_version: str = ""
    is_gui_available: bool = False


@dataclass
class CpuInfo:
    """CPU信息"""
    model: str = ""
    cores: int = 0
    threads: int = 0
    frequency_mhz: float = 0.0
    architecture: str = ""
    usage_percent: float = 0.0


@dataclass
class GpuInfo:
    """GPU信息"""
    name: str = ""
    vendor: str = ""              # nvidia / amd / intel / apple
    memory_mb: int = 0
    compute_capability: str = ""
    driver_version: str = ""
    device_index: int = 0
    is_available: bool = False


@dataclass
class NpuInfo:
    """NPU信息"""
    name: str = ""
    vendor: str = ""
    tops: float = 0.0             # 算力 TOPS
    driver_version: str = ""
    is_available: bool = False


@dataclass
class MemoryInfo:
    """内存信息"""
    total_gb: float = 0.0
    available_gb: float = 0.0
    used_percent: float = 0.0
    swap_total_gb: float = 0.0
    swap_used_gb: float = 0.0


@dataclass
class StorageInfo:
    """存储信息"""
    path: str = ""
    total_gb: float = 0.0
    free_gb: float = 0.0
    fs_type: str = ""             # NTFS / ext4 / APFS / ...
    is_ssd: bool = False


@dataclass
class SensorData:
    """传感器数据（移动/嵌入式设备）"""
    cameras: List[Dict[str, Any]] = field(default_factory=list)
    microphones: List[Dict[str, Any]] = field(default_factory=list)
    speakers: List[Dict[str, Any]] = field(default_factory=list)
    touchscreen: bool = False
    gps: Optional[Dict[str, Any]] = None
    accelerometer: Optional[Dict[str, Any]] = None
    gyroscope: Optional[Dict[str, Any]] = None


@dataclass
class NetworkInfo:
    """网络信息"""
    interfaces: List[Dict[str, Any]] = field(default_factory=list)
    ip_address: str = ""
    connection_type: str = ""      # wifi / ethernet / cellular / none
    is_connected: bool = False


@dataclass
class PowerInfo:
    """电源信息"""
    has_battery: bool = False
    battery_percent: float = 0.0
    is_charging: bool = False
    power_mode: str = "unknown"    # ac / battery / low_power


@dataclass
class HardwareInfo:
    """完整硬件信息"""
    cpu: CpuInfo = field(default_factory=CpuInfo)
    gpus: List[GpuInfo] = field(default_factory=list)
    npu: Optional[NpuInfo] = None
    memory: MemoryInfo = field(default_factory=MemoryInfo)
    storage: List[StorageInfo] = field(default_factory=list)
    sensors: SensorData = field(default_factory=SensorData)
    network: NetworkInfo = field(default_factory=NetworkInfo)
    power: PowerInfo = field(default_factory=PowerInfo)
    scan_timestamp: float = 0.0


@dataclass
class AdaptiveConfig:
    """自适应配置 — 根据硬件扫描结果自动生成"""
    run_mode: str = "standard"     # full / standard / light / minimal / mobile
    d_model: int = 128
    transformer_layers: int = 1
    transformer_heads: int = 4
    # [P169] 循环Transformer配置：循环次数，有效深度 = layers * num_loops
    # 在不增加参数量的情况下提高有效计算深度
    transformer_num_loops: int = 1  # 默认1（不循环），建议4-8
    active_brain_regions: List[str] = field(default_factory=list)
    batch_size: int = 1
    primary_device: str = "cpu"    # cpu / gpu / npu
    secondary_devices: List[str] = field(default_factory=list)
    enable_training: bool = True
    enable_gui: bool = True
    enable_network: bool = True
    max_context_length: int = 4096
    config_reason: str = ""


# ═══════════════════════════════════════════════════════════════
# 抽象基类
# ═══════════════════════════════════════════════════════════════

class OSAbstractionLayer(ABC):
    """操作系统抽象层基类

    所有平台适配都继承此类。不可用的功能返回None或空结果，不抛异常。
    """

    # ── 平台信息 ──

    @abstractmethod
    def get_platform_info(self) -> PlatformInfo:
        """获取平台信息"""
        ...

    # ── 硬件扫描 ──

    @abstractmethod
    def scan_hardware(self) -> HardwareInfo:
        """扫描完整硬件环境"""
        ...

    # ── 自适应配置 ──

    def generate_adaptive_config(self, hw: Optional[HardwareInfo] = None) -> AdaptiveConfig:
        """根据硬件信息生成自适应配置

        子类可覆盖此方法以实现平台特定的配置逻辑。
        默认实现基于通用规则。
        """
        if hw is None:
            hw = self.scan_hardware()

        cfg = AdaptiveConfig()
        gpu_mem = max((g.memory_mb for g in hw.gpus if g.is_available), default=0)
        ram = hw.memory.total_gb
        platform_info = self.get_platform_info()

        # 运行模式判断
        if hw.power.has_battery and platform_info.carrier_type == "mobile":
            cfg.run_mode = "mobile"
            cfg.config_reason = "移动设备，使用mobile模式"
        elif gpu_mem >= 8192 and ram >= 16:
            cfg.run_mode = "full"
            cfg.config_reason = "高性能硬件(GPU≥8GB, RAM≥16GB)，使用full模式"
        elif gpu_mem >= 4096 and ram >= 8:
            cfg.run_mode = "standard"
            cfg.config_reason = "标准硬件(GPU≥4GB, RAM≥8GB)，使用standard模式"
        elif ram >= 4:
            cfg.run_mode = "light"
            cfg.config_reason = "轻量硬件(无GPU或RAM<8GB)，使用light模式"
        else:
            cfg.run_mode = "minimal"
            cfg.config_reason = "极简硬件(RAM<4GB)，使用minimal模式"

        # 模型配置
        # [P169] 添加num_loops配置：循环次数，有效深度 = layers * num_loops
        # 在不增加参数量的情况下提高有效计算深度
        mode_configs = {
            "full": {"d_model": 256, "layers": 4, "heads": 8, "batch": 4,
                     "regions": ["all"], "device": "gpu", "training": True,
                     "context": 16384, "num_loops": 8},
            "standard": {"d_model": 128, "layers": 2, "heads": 4, "batch": 2,
                         "regions": ["core"], "device": "gpu", "training": True,
                         "context": 8192, "num_loops": 4},
            "light": {"d_model": 64, "layers": 1, "heads": 4, "batch": 1,
                      "regions": ["language", "perception"], "device": "cpu",
                      "training": True, "context": 4096, "num_loops": 2},
            "minimal": {"d_model": 32, "layers": 1, "heads": 2, "batch": 1,
                        "regions": ["language"], "device": "cpu",
                        "training": False, "context": 2048, "num_loops": 1},
            "mobile": {"d_model": 64, "layers": 1, "heads": 4, "batch": 1,
                       "regions": ["core"], "device": "npu",
                       "training": False, "context": 4096, "num_loops": 2},
        }
        mc = mode_configs.get(cfg.run_mode, mode_configs["standard"])
        cfg.d_model = mc["d_model"]
        cfg.transformer_layers = mc["layers"]
        cfg.transformer_heads = mc["heads"]
        cfg.transformer_num_loops = mc["num_loops"]  # [P169] 循环次数
        cfg.batch_size = mc["batch"]
        cfg.active_brain_regions = mc["regions"]
        cfg.primary_device = mc["device"]
        cfg.enable_training = mc["training"]
        cfg.max_context_length = mc["context"]

        # 设备选择
        if any(g.is_available for g in hw.gpus) and cfg.primary_device == "gpu":
            cfg.primary_device = "gpu"
        elif hw.npu and hw.npu.is_available and cfg.primary_device == "npu":
            cfg.primary_device = "npu"
        else:
            cfg.primary_device = "cpu"

        # GUI和网络
        cfg.enable_gui = platform_info.is_gui_available and cfg.run_mode != "minimal"
        cfg.enable_network = hw.network.is_connected

        return cfg

    # ── 文件系统 ──

    @abstractmethod
    def read_file(self, path: str) -> Optional[bytes]:
        """读取文件内容，失败返回None"""
        ...

    @abstractmethod
    def write_file(self, path: str, data: bytes) -> bool:
        """写入文件，成功返回True"""
        ...

    @abstractmethod
    def list_dir(self, path: str) -> List[str]:
        """列出目录内容，失败返回空列表"""
        ...

    @abstractmethod
    def make_dir(self, path: str) -> bool:
        """创建目录，成功返回True"""
        ...

    # ── 进程管理 ──

    @abstractmethod
    def start_process(self, cmd: str, args: Optional[List[str]] = None) -> Optional[int]:
        """启动进程，返回PID，失败返回None"""
        ...

    @abstractmethod
    def stop_process(self, pid: int) -> bool:
        """停止进程，成功返回True"""
        ...

    # ── [P398] 进程查询扩展 ──

    def get_processes_by_cmdline(self, keyword_groups: List[List[str]]) -> List[Dict[str, Any]]:
        """按命令行关键词组过滤进程，返回 [{pid, cmd, started}]，不支持返回空列表。

        每组内关键词需全部命中（AND），任一组命中即匹配（OR）。
        如 [["main.py", "start"], ["run_system.py"]]。
        """
        return []

    def process_exists(self, pid: int) -> bool:
        """进程是否存在，无法判断返回False"""
        return False

    def enable_process_tree_kill(self) -> bool:
        """[P484] 启用"进程树随主进程死亡自动终止"（父死子亡）。

        架构铁律：主进程(父)是对接操作系统/硬件的唯一枢纽，子进程只能经主进程
        start_process 启动，不能悬空直连系统/硬件。
        本方法让所有经 start_process 启动的子进程随主进程死亡自动终止（Windows
        用 Job Object + KILL_ON_JOB_CLOSE），防止"父死子活/孤儿僵尸"。
        其他平台或不可用时返回 False（L8 降级，仍可 start_process 但无父死子亡）。
        """
        return False

    def get_process_start_time(self, pid: int) -> Optional[float]:
        """进程启动时间戳（epoch秒），不可用返回None"""
        return None

    # ── [P398] WMI 查询封装（仅 Windows 可用，其他平台 L8 降级空列表） ──

    def run_wmi_query(self, query: str, properties: List[str],
                      timeout: float = 10.0) -> List[Dict[str, Any]]:
        """执行 WMI 查询并返回结构化结果列表（非 Windows 返回空列表）"""
        return []

    def run_wmi_filter_query(self, query: str, filter_clause: str,
                             properties: List[str], timeout: float = 10.0) -> List[Dict[str, Any]]:
        """执行带 -Filter 条件的 WMI 查询（非 Windows 返回空列表）"""
        return []

    # ── 网络 ──

    @abstractmethod
    def http_get(self, url: str, timeout: float = 30.0) -> Optional[bytes]:
        """HTTP GET，失败返回None"""
        ...

    @abstractmethod
    def http_post(self, url: str, data: bytes, timeout: float = 30.0) -> Optional[bytes]:
        """HTTP POST，失败返回None"""
        ...

    # ── 系统交互 ──

    def show_notification(self, title: str, message: str) -> bool:
        """显示系统通知，不支持返回False"""
        return False

    def get_clipboard(self) -> Optional[str]:
        """获取剪贴板内容，不支持返回None"""
        return None

    def set_clipboard(self, text: str) -> bool:
        """设置剪贴板内容，不支持返回False"""
        return False

    def open_url(self, url: str) -> bool:
        """在默认浏览器中打开URL，不支持返回False"""
        return False

    # ── [P398] 系统交互扩展（os_shell 下沉，平台特定实现放适配器内） ──

    def lock_screen(self) -> bool:
        """锁屏，不支持返回False"""
        return False

    def set_volume(self, percent: int) -> bool:
        """设置系统音量 0-100，不支持返回False"""
        return False

    def get_volume(self) -> Optional[int]:
        """获取系统音量 0-100，不支持返回None"""
        return None

    def sleep_system(self) -> bool:
        """系统睡眠/休眠，不支持返回False"""
        return False

    def launch_app(self, app_name: str, path: Optional[str] = None) -> bool:
        """启动桌面应用（app_name: notepad/explorer/calc/terminal/...），不支持返回False"""
        return False

    def close_app(self, app_name: str) -> bool:
        """关闭桌面应用进程（app_name 同 launch_app 映射），不支持返回False"""
        return False

    def text_to_speech(self, text: str, out_wav: str,
                       voice: Optional[str] = None,
                       rate: int = 0, volume: int = 100) -> bool:
        """TTS 合成文本 → WAV 文件（Windows SAPI5 / Linux espeak / macOS say），不支持返回False"""
        return False

    # ── 工具方法 ──

    def get_hardware_summary(self) -> str:
        """获取硬件信息的人类可读摘要"""
        hw = self.scan_hardware()
        lines = [
            "平台: %s %s (%s)" % (
                self.get_platform_info().os_type,
                self.get_platform_info().os_version,
                self.get_platform_info().arch),
            "载体: %s" % self.get_platform_info().carrier_type,
            "CPU: %s (%d核/%d线程)" % (hw.cpu.model, hw.cpu.cores, hw.cpu.threads),
            "内存: %.1fGB (可用%.1fGB)" % (hw.memory.total_gb, hw.memory.available_gb),
        ]
        if hw.gpus:
            for g in hw.gpus:
                lines.append("GPU: %s (%dMB, %s)" % (g.name, g.memory_mb, g.vendor))
        if hw.npu:
            lines.append("NPU: %s (%.1f TOPS)" % (hw.npu.name, hw.npu.tops))
        if hw.power.has_battery:
            lines.append("电池: %.0f%% (%s)" % (
                hw.power.battery_percent,
                "充电中" if hw.power.is_charging else "电池供电"))
        return "\n".join(lines)

    # ── [P413] 路径规范化 ──

    def join_path(self, *paths: str) -> str:
        """拼接路径，自动适配不同操作系统"""
        import os
        return os.path.join(*paths)

    def normalize_path(self, path: str) -> str:
        """规范化路径，自动适配不同操作系统"""
        import os
        return os.path.normpath(path)

    def get_absolute_path(self, path: str) -> str:
        """获取绝对路径"""
        import os
        return os.path.abspath(path)

    # ── [P413] 目录接口 ──

    def get_data_dir(self) -> str:
        """获取数据目录"""
        return "data"

    def get_config_dir(self) -> str:
        """获取配置目录"""
        return "configs"

    def get_log_dir(self) -> str:
        """获取日志目录"""
        return "logs"

    def get_tmp_dir(self) -> str:
        """获取临时目录"""
        import tempfile
        return tempfile.gettempdir()

    # ── [P413] 平台检测接口 ──

    def is_windows(self) -> bool:
        """是否是 Windows 系统"""
        return self.get_platform_info().os_type == "windows"

    def is_linux(self) -> bool:
        """是否是 Linux 系统"""
        return self.get_platform_info().os_type == "linux"

    def is_macos(self) -> bool:
        """是否是 macOS 系统"""
        return self.get_platform_info().os_type == "macos"

    def is_android(self) -> bool:
        """是否是 Android 系统"""
        return self.get_platform_info().os_type == "android"

    # ── [P413] 文件系统信息 ──

    def get_fs_type(self, path: str = ".") -> str:
        """获取文件系统类型，失败返回 unknown"""
        return "unknown"

    def is_fs_case_sensitive(self, path: str = ".") -> bool:
        """文件系统是否区分大小写（Windows 不区分，Linux 区分）"""
        return not self.is_windows()

    # ── [P413] 环境变量 ──

    def get_env(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """获取环境变量"""
        import os
        return os.environ.get(key, default)

    def set_env(self, key: str, value: str) -> bool:
        """设置环境变量，成功返回True"""
        import os
        os.environ[key] = value
        return True
