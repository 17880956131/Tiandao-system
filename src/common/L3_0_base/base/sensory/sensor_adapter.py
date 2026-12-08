# -*- coding: utf-8 -*-
"""
传感器适配器基类 + 5 种新增模态适配器

每种适配器:
  1. 从硬件读取原始数据 → read()
  2. 包装为标准化 SensorPacket → packet()
  3. 校准 → calibrate()

新增适配器: 温度/触觉/化学/本体感/情感
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
from common.L1_0_definitions.strict_init import handle_init_error

from common.L3_0_base.base.module.module import BaseModule
from common.L3_0_base.omni.config import SensorPacket

logger = logging.getLogger("SensorAdapter")


class SensorAdapter(BaseModule):
    """传感器适配器基类

    子系统实现:
      read()     — 读取原始数据
      calibrate() — 校准
      packet()   — 包装为标准 SensorPacket
    """

    def __init__(self, sensor_id: str = "", sample_rate: float = 30.0):
        super().__init__()
        self.sensor_id = sensor_id
        self.sample_rate = sample_rate
        self._calibration: Dict[str, float] = {}
        self._frame_count = 0

    @abstractmethod
    def read(self) -> Any:
        raise NotImplementedError

    def calibrate(self) -> Dict[str, float]:
        return {"offset": 0.0, "scale": 1.0}

    def packet(self, data: Any, shape: Optional[Tuple[int, ...]] = None) -> SensorPacket:
        self._frame_count += 1
        return SensorPacket(
            modality=self.modality_name,
            data=data,
            shape=shape,
            sample_rate=self.sample_rate,
            timestamp=time.time(),
            sensor_id=self.sensor_id,
            calibration=self._calibration,
            metadata={"frame": self._frame_count},
        )

    @property
    @abstractmethod
    def modality_name(self) -> str:
        raise NotImplementedError

    @property
    def frame_count(self) -> int:
        return self._frame_count


class ThermalSensorAdapter(SensorAdapter):
    """温度/红外传感器适配器

    支持: 红外热成像、温度传感器阵列、单点温度计
    输出: H×W 热力图 或 1×N 温度向量
    """

    @property
    def modality_name(self) -> str:
        return "thermal"

    def read(self) -> Any:
        return None

    def calibrate(self) -> Dict[str, float]:
        return {"emissivity": 0.95, "ambient_temp": 25.0, "offset": 0.0}


class HapticSensorAdapter(SensorAdapter):
    """触觉/力反馈传感器适配器

    支持: 力传感器、压力阵列、振动传感器、纹理传感器
    输出: 6-DOF 力/扭矩向量 或 N×N 压力图
    """

    @property
    def modality_name(self) -> str:
        return "haptic"

    def read(self) -> Any:
        return None

    def calibrate(self) -> Dict[str, float]:
        return {"force_zero": 0.0, "torque_zero": 0.0, "sensitivity": 1.0}


class ChemoSensorAdapter(SensorAdapter):
    """化学/气体/嗅觉传感器适配器

    支持: MOS气体传感器、电化学传感器、电子鼻阵列
    输出: N 维气体浓度向量或光谱数据
    """

    @property
    def modality_name(self) -> str:
        return "olfactory"

    def read(self) -> Any:
        return None

    def calibrate(self) -> Dict[str, float]:
        return {"baseline": 0.0, "sensitivity_ppm": 1.0, "temp_compensation": 25.0}


class ProprioSensorAdapter(SensorAdapter):
    """本体感/IMU传感器适配器

    支持: IMU(加速度+陀螺仪+磁力计)、关节编码器、GPS
    输出: 9-DOF 运动向量 (ax,ay,az,gx,gy,gz,mx,my,mz)
    """

    @property
    def modality_name(self) -> str:
        return "proprioception"

    def read(self) -> Any:
        return None

    def calibrate(self) -> Dict[str, float]:
        return {
            "accel_bias_x": 0.0, "accel_bias_y": 0.0, "accel_bias_z": 0.0,
            "gyro_bias_x": 0.0, "gyro_bias_y": 0.0, "gyro_bias_z": 0.0,
            "mag_hard_iron_x": 0.0, "mag_hard_iron_y": 0.0, "mag_hard_iron_z": 0.0,
        }


class EmotionSensorAdapter(SensorAdapter):
    """情感信号传感器适配器

    支持: 面部表情、语音情感、文本情感、生理信号(心率/皮电)
    输出: 8 维情感向量 (valence, arousal, dominance,
                         joy, sadness, anger, fear, surprise)
    """

    @property
    def modality_name(self) -> str:
        return "emotion"

    def read(self) -> Any:
        return None

    def calibrate(self) -> Dict[str, float]:
        return {
            "valence_neutral": 0.0,
            "arousal_baseline": 0.5,
            "personal_baseline": 0.0,
        }


class InteroceptionSensorAdapter(SensorAdapter):
    """内脏感/生理传感器适配器

    支持: 心率、呼吸、皮电、血氧、血压
    输出: 16 维生物信号向量
    """

    @property
    def modality_name(self) -> str:
        return "interoception"

    def read(self) -> Any:
        return None

    def calibrate(self) -> Dict[str, float]:
        return {
            "resting_hr": 70.0, "resting_rr": 16.0,
            "resting_sc": 1.0, "spo2_baseline": 98.0,
        }


class WiFiCsiSensorAdapter(SensorAdapter):
    """WiFi CSI（信道状态信息）传感器适配器 — 多数据源可插拔（sim / file / live）

    [P512] WiFi 作为粗粒度感知源（分辨率受带宽锁死，无法做穿透结构反演）。
    本适配器提供 CSI 特征读取接口：幅度/相位/多径（默认 64 维），
    供 WiFiCsiComponent 编码为多假设 latent。

    数据源（sim-to-real 就绪，P512④）：
      - sim   默认仿真（无真实硬件时的占位，向后兼容）
      - file  真实 CSI 采集文件（npy/csv，每行/样本一条特征），实现解析 + 预处理
      - live  实时网卡 CSI 流（接口预留：需 Linux + Intel5300/Atheros/Nexmon 驱动，
               Windows 环境不可用，降级仿真并告警）

    说明：Intel 5300 CSI Tool 的 .dat 原始格式解析属采集侧专用解析器，
    本适配器对接"已预处理的特征文件"（npy/csv），保持数据源接入与感知建模解耦。

    参考：TouchEncoder / 触觉感知接入范式（P225）。
    """

    def __init__(self, sensor_id: str = "wifi_csi", sample_rate: Optional[float] = None,
                 source: Optional[str] = None, source_path: Optional[str] = None,
                 feature_dim: Optional[int] = None, scan_interval_s: Optional[float] = None,
                 bandwidth_mhz: Optional[float] = None):
        """多数据源适配器；未显式传入的参数从通用配置读取（configs/systems/sensory_wifi_csi.yaml）"""
        cfg = self._load_sensor_config()
        super().__init__(sensor_id=sensor_id,
                         sample_rate=float(sample_rate if sample_rate is not None
                                           else cfg.get("sample_rate", 20.0)))
        self.source = source if source is not None else cfg.get("source", "sim")
        self.source_path = source_path if source_path is not None else cfg.get("source_path")
        self.feature_dim = int(feature_dim if feature_dim is not None
                               else cfg.get("feature_dim", 64))
        self.scan_interval_s = float(scan_interval_s if scan_interval_s is not None
                                     else cfg.get("scan_interval_s", 5.0))
        self.bandwidth_mhz = float(bandwidth_mhz if bandwidth_mhz is not None
                                   else cfg.get("bandwidth_mhz", 80.0))
        self._file_samples = None      # 文件数据源缓存（加载后复用）
        self._file_index = 0
        self._sys_cache = None         # system 数据源缓存（netsh 调用开销大）
        self._sys_cache_time = 0.0

    @staticmethod
    def _load_sensor_config() -> Dict[str, Any]:
        """从通用配置读取数据源默认值（config_router 自动扫描注册）"""
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("systems_sensory_wifi_csi", required=False)
            return (cfg or {}).get("wifi_csi_sensor", {}) or {}
        except Exception as e:  # noqa: BLE001
            handle_init_error("sensor_adapter", e, logger=logger)
            return {}

    @property
    def modality_name(self) -> str:
        return "wifi_csi"

    def read(self) -> Any:
        if self.source == "file":
            return self._read_from_file()
        if self.source == "live":
            return self._read_from_live()
        if self.source == "system":
            return self._read_system()
        return self._read_sim()

    def _read_sim(self) -> Any:
        """仿真 CSI（占位）：幅度/相位/多径 → feature_dim"""
        import numpy as np
        rng = np.random.default_rng(seed=self._frame_count)
        n_amp = self.feature_dim // 2
        n_phase = n_mp = max(1, (self.feature_dim - n_amp) // 2)
        amp = rng.uniform(0.1, 1.0, size=n_amp)
        phase = rng.uniform(-np.pi, np.pi, size=n_phase)
        multipath = rng.uniform(0.0, 0.5, size=n_mp)
        csi = np.concatenate([amp, phase, multipath]).astype("float32")
        return csi

    def _read_from_file(self) -> Any:
        """真实 CSI 文件数据源：逐样本轮询返回预处理后的特征

        支持格式：
          - .npy：形状 (n, D) 直接特征，或 (n, n_sub, 3)（幅度/相位/多径）→ 展平预处理
          - .csv：每行一条 CSI 特征（float，逗号分隔）
        文件缺失/解析失败 → 降级仿真（诚实降级，不抛异常）。
        """
        if self._file_samples is None:
            self._file_samples = self._load_file_samples()
        if not len(self._file_samples):
            logger.warning("[WiFiCsi] 文件数据源为空，降级仿真")
            return self._read_sim()
        idx = self._file_index % len(self._file_samples)
        self._file_index += 1
        return self._file_samples[idx]

    def _load_file_samples(self) -> List[Any]:
        import os
        import numpy as np
        path = self.source_path
        try:  # 数据路径规范（P382：走 canonicalize，不直接写相对路径）
            from common.L5_0_core.path_canon import path_canon
            resolved = path_canon.canonicalize(path)
            if resolved:
                path = resolved
        except Exception as e:
            logger.debug("_load_file_samples 操作失败: %s", e)
        if not path or not os.path.exists(path):
            logger.warning("[WiFiCsi] source_path 缺失或不存在(%s)，降级仿真", path)
            return []
        try:
            if path.endswith(".npy"):
                arr = np.load(path, allow_pickle=False)
                if arr.ndim == 3:
                    arr = arr.reshape(arr.shape[0], -1)      # (n, n_sub, 3) → (n, 3*n_sub)
                elif arr.ndim == 1:
                    arr = arr[None, :]
            elif path.endswith(".csv"):
                arr = np.loadtxt(path, delimiter=",", dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr[None, :]
            else:
                logger.warning("[WiFiCsi] 不支持的文件格式(%s)，降级仿真", path)
                return []
            return [self._preprocess(s.reshape(-1)) for s in arr]
        except Exception as e:
            logger.warning("[WiFiCsi] 文件解析失败(%s)，降级仿真: %s", path, e)
            return []

    def _preprocess(self, raw: Any) -> Any:
        """数值安全裁剪 + 线性归一化到 [0,1] + 对齐 feature_dim"""
        import numpy as np
        raw = np.nan_to_num(np.asarray(raw, dtype="float32"))
        rmin, rmax = float(raw.min()), float(raw.max())
        if rmax - rmin < 1e-8:
            norm = np.zeros_like(raw)
        else:
            norm = (raw - rmin) / (rmax - rmin)
        if norm.size >= self.feature_dim:
            return norm[: self.feature_dim].astype("float32")
        return np.pad(norm, (0, self.feature_dim - norm.size)).astype("float32")

    def _read_from_live(self) -> Any:
        """实时网卡 CSI 流（接口预留，sim-to-real 的最终形态）

        需 Linux + 支持 CSI 提取的网卡/驱动（Intel 5300 + CSI Tool / Atheros / Nexmon），
        当前 Windows 环境不可用；降级仿真并告警，接口预留给真实硬件接入。
        """
        logger.warning(
            "[WiFiCsi] live 实时采集需 Linux + CSI 驱动（Intel5300/Atheros/Nexmon），"
            "当前环境不可用，降级仿真")
        return self._read_sim()

    def _read_system(self) -> Any:
        """系统 WiFi 真实信号级数据（当前 Windows 环境可拿到的真实 WiFi 感知）

        解析 netsh（当前连接 RSSI/信号/信道/频段/速率 + 周边 BSSID 信号指纹）→ 64 维特征。
        netsh 子进程调用开销大，scan_interval_s 内复用缓存；查询失败 → 诚实降级仿真。
        """
        now = time.time()
        if self._sys_cache is not None and (now - self._sys_cache_time) < self.scan_interval_s:
            return self._sys_cache
        vec = self._query_system_wifi()
        if vec is None:
            vec = self._read_sim()
        self._sys_cache = vec
        self._sys_cache_time = now
        return vec

    def _query_system_wifi(self) -> Optional[Any]:
        """查询系统 WiFi 并构造 64 维特征；失败返回 None（由调用方降级）"""
        import subprocess
        import os
        try:
            if os.name != "nt":
                logger.warning("[WiFiCsi] system 数据源当前仅支持 Windows(netsh)，其他平台降级仿真")
                return None
            _cf = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # [P877] 弹窗治理：netsh 子进程不弹控制台窗
            r1 = subprocess.run(["netsh", "wlan", "show", "interfaces"],
                                capture_output=True, text=True, timeout=8,
                                creationflags=_cf).stdout or ""
            r2 = subprocess.run(["netsh", "wlan", "show", "networks", "mode=bssid"],
                                capture_output=True, text=True, timeout=8,
                                creationflags=_cf).stdout or ""
            if not r1.strip():
                logger.warning("[WiFiCsi] netsh 无输出（可能无 WiFi 网卡/未连接），降级仿真")
                return None
            return _parse_system_wifi_text(r1, r2, self.feature_dim)
        except Exception as e:
            logger.warning("[WiFiCsi] 系统 WiFi 查询失败，降级仿真: %s", e)
            return None

    def calibrate(self) -> Dict[str, float]:
        return {
            "bandwidth_mhz": self.bandwidth_mhz,
            "range_resolution_m": 1.9,       # 80MHz → ΔR = c/(2B) ≈ 1.9m（诚实标注模糊性）
            "carrier_ghz": 5.0,
            "sim_only": 1.0 if self.source == "sim" else 0.0,
            "source": self.source,
        }


def _parse_system_wifi_text(r1: str, r2: str, feature_dim: int = 64) -> Any:
    """解析 netsh 输出文本 → 归一化特征向量（纯函数，可单测）

    r1 = `netsh wlan show interfaces`（当前连接）
    r2 = `netsh wlan show networks mode=bssid`（周边网络）
    特征布局： [0]RSSI [1]信号 [2]信道 [3]频段 [4]速率 + 周边 topN BSSID 指纹(信号/信道/频段×3) + 补零
    """
    import re
    import numpy as np

    def g(pattern: str, text: str, default: float = 0.0) -> float:
        m = re.search(pattern, text)
        return float(m.group(1)) if m else default

    def band_norm(ghz: float) -> float:
        if ghz >= 6.0:
            return 1.0
        if ghz >= 5.0:
            return 0.5
        return 0.0

    rssi = g(r"Rssi\s*:\s*(-?\d+)", r1)
    signal = g(r"Signal\s*:\s*(\d+)%", r1)
    channel = g(r"Channel\s*:\s*(\d+)", r1)
    band_ghz = g(r"Band\s*:\s*([\d.]+)\s*GHz", r1)
    rate = g(r"Receive rate \(Mbps\)\s*:\s*(\d+)", r1)

    feats = [
        max(0.0, min(1.0, (rssi + 100.0) / 90.0)),   # RSSI → [0,1]（-100dBm≈0, -10dBm≈1）
        max(0.0, min(1.0, signal / 100.0)),
        max(0.0, min(1.0, channel / 200.0)),
        band_norm(band_ghz),
        max(0.0, min(1.0, rate / 1000.0)),
    ]
    # 周边 BSSID 指纹（按信号降序取 top，每块 3 维）
    blocks = re.split(r"(?=BSSID\s*\d+\s*:)", r2)
    fingerprints = []
    for b in blocks[1:]:
        bs = g(r"Signal\s*:\s*(\d+)%", b)
        bc = g(r"Channel\s*:\s*(\d+)", b)
        bb = band_norm(g(r"Band\s*:\s*([\d.]+)\s*GHz", b))
        fingerprints.append((bs, bc, bb))
    fingerprints.sort(key=lambda t: -t[0])
    top = min(19, len(fingerprints))                # 19×3=57，5+57=62，补零到 64
    for bs, bc, bb in fingerprints[:top]:
        feats += [max(0.0, min(1.0, bs / 100.0)), max(0.0, min(1.0, bc / 200.0)), bb]
    feats = np.asarray(feats, dtype="float32")
    if feats.size >= feature_dim:
        return feats[:feature_dim]
    return np.pad(feats, (0, feature_dim - feats.size)).astype("float32")
