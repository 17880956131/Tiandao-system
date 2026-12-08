"""
UnifiedPerceptionSpace — 核心感知逻辑 v1.0

包含 UnifiedPerceptionSpace 主类:
  - tick(): 单次感知周期
  - _encode(): 感知融合编码
  - describe(): 自然语言描述生成
  - get_fused_vector(): 获取256D融合向量
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from common.L1_0_definitions.brand import get_logger
import time
from collections import deque
from typing import Dict, Optional

import numpy as np

from ...spatial import (
    _AudioChannel,
    _HapticChannel,
    _ProprioChannel,
    _VisionChannel,
    _WorkspaceMirrorChannel,
)
from .types import SensorFrame
from common.L4_0_engines.hardware.sensors.sensor.pool._types import SensorType
from common.L4_0_engines.hardware.sensors.sensor.pool.fan_probe import (
    DEFAULT_FAN_NORM_MAX_RPM,
    fan_norm,
    fan_rpm,
    load_interoception_cfg,
)
_logger = logging.getLogger(__name__)

_log = get_logger("perception_space")


class UnifiedPerceptionSpace(BaseModule):
    """
    统一感知空间 — 传感器阵列 + 工作空间镜像反馈

    5 通道:
      ┌─ 视觉 (物理摄像头)      —— 128D  持续
      ├─ 听觉 (麦克风)          ——  64D  持续
      ├─ 触觉 (鼠标/触控板)     ——  64D  持续
      ├─ 本体 (CPU/内存/风扇)   ——  64D  持续
      └─ 镜像 (工作空间虚拟屏)  —— 128D  操作时激活

    使用:
      ups = UnifiedPerceptionSpace()
      ups.open_all()
      ups.mirror.attach(avs)        # 连接工作空间虚拟屏
      ups.mirror.set_active(True)    # 模型操作时激活
      frame = ups.tick()
    """

    def __init__(self, device: str = "cpu"):
        self.vision = _VisionChannel()
        self.audio = _AudioChannel()
        self.haptic = _HapticChannel()
        self.proprio = _ProprioChannel()
        self.mirror = _WorkspaceMirrorChannel()

        self._channels_open = 0
        self._tick_count = 0
        self._vec_history: deque = deque(maxlen=50)

        self.w_vision = 0.30
        self.w_audio = 0.20
        self.w_haptic = 0.10
        self.w_proprio = 0.20
        self.w_mirror = 0.20

        # 呼吸（只读）采集开关：默认关（Rule E），关闭时不接入本体 [7]，旧向量逐位不变
        _intero = load_interoception_cfg()
        self._breathing_enabled = bool(_intero.get("enabled", False))
        self._fan_max_rpm = _intero.get("fan_norm_max_rpm", DEFAULT_FAN_NORM_MAX_RPM)

    def open_all(self, channels: str = "all") -> int:
        """打开传感器通道。channels: all / vision / audio / haptic / proprio"""
        opened = 0
        mapping = {
            "vision": self.vision,
            "audio": self.audio,
            "haptic": self.haptic,
            "proprio": self.proprio,
            "mirror": self.mirror,
        }
        if channels == "all":
            for ch in mapping.values():
                if ch.open():
                    opened += 1
        else:
            for name in channels.split(","):
                ch = mapping.get(name.strip())
                if ch and ch.open():
                    opened += 1
        self._channels_open = opened
        _log.info("感知空间: %d/%d 通道就绪", opened, len(mapping))
        return opened

    def close_all(self):
        self.vision.close()
        self.audio.close()
        self.haptic.close()
        self.proprio.close()
        self.mirror.close()
        self._channels_open = 0

    def tick(self) -> SensorFrame:
        """单次感知周期 — 采集所有通道并融合"""
        self._tick_count += 1
        sf = SensorFrame(
            sensor_type=SensorType.CUSTOM,
            data=None,
            timestamp=time.time(),
            source="unified_perception",
        )

        frame = self.vision.read()
        if frame is not None:
            sf.camera_frame = frame.copy()
            sf.camera_available = True

        self.audio.read_chunk()
        sf.audio_level = self.audio.get_level()
        sf.audio_sampled = self.audio._available

        try:
            import pyautogui
            sf.mouse_x, sf.mouse_y = pyautogui.position()
        except Exception as e:
            _logger.warning("tick 执行失败: %s", e)
        sf.haptic_active = self.haptic._available

        if os.name == "nt":
            # [P515 修复] Windows 去 psutil（Job Object 下可触发静默退出/崩溃）：
            # CPU 非进程/内存类保守 0；内存 ctypes 直读。
            try:
                from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                _st = _w32.mem_status()
                sf.cpu_pct = 0
                sf.memory_pct = float(_st[2]) if _st else 0
            except Exception as e:
                _logger.warning("tick 执行失败: %s", e)
                sf.cpu_pct = 0
                sf.memory_pct = 0
        else:
            sf.cpu_pct = self.proprio._psutil.cpu_percent() if self.proprio._available else 0
            sf.memory_pct = self.proprio._psutil.virtual_memory().percent if self.proprio._available else 0

        # 呼吸（只读）：风扇 rpm → SensorFrame.fan_speed_rpm + 本体通道 [7]；关闭时不触碰（零回归）
        if self._breathing_enabled:
            rpm = fan_rpm()
            sf.fan_speed_rpm = rpm
            self.proprio.set_fan_norm(fan_norm(rpm, self._fan_max_rpm))

        sf.encoded = self._encode(sf)

        return sf

    def _encode(self, sf: SensorFrame) -> Dict:
        """把 SensorFrame 编码为结构化感知数据"""
        vision_vec = self.vision.extract_features(
            sf.camera_frame) if sf.camera_available else np.zeros(128, dtype=np.float32)
        audio_vec = self.audio.extract_features()
        haptic_vec = self.haptic.extract_features()
        proprio_vec = self.proprio.extract_features()
        mirror_vec = self.mirror.extract_features()

        w_vis = self.w_vision
        w_aud = self.w_audio
        w_hap = self.w_haptic
        w_pro = self.w_proprio
        w_mir = self.w_mirror

        if not self.mirror.available:
            w_mir = 0.0
            scale = 1.0 / (w_vis + w_aud + w_hap + w_pro)
            w_vis, w_aud, w_hap, w_pro = [x * scale for x in [w_vis, w_aud, w_hap, w_pro]]

        fused = np.concatenate([
            vision_vec * w_vis,
            np.pad(audio_vec * w_aud, (0, max(0, 64 - len(audio_vec))))[:64],
            haptic_vec * w_hap,
            proprio_vec * w_pro,
            mirror_vec * w_mir,
        ])[:256]

        self._vec_history.append(fused)
        sf.encoded = {
            "vision_vec": vision_vec,
            "audio_vec": audio_vec,
            "haptic_vec": haptic_vec,
            "proprio_vec": proprio_vec,
            "mirror_vec": mirror_vec,
            "fused_vec": fused,
            "channels": {
                "vision": sf.camera_available,
                "audio": sf.audio_sampled,
                "haptic": sf.haptic_active,
                "proprio": self.proprio._available,
                "mirror": self.mirror.available,
            },
            "weights": {
                "vision": w_vis, "audio": w_aud, "haptic": w_hap,
                "proprio": w_pro, "mirror": w_mir,
            },
        }
        return sf.encoded

    def describe(self, sf: SensorFrame = None) -> str:
        """从当前感知帧生成自然语言描述"""
        if sf is None:
            sf = self.tick()
        e = sf.encoded or {}

        c = e.get("channels", {})
        vision_vec = e.get("vision_vec", np.zeros(128))
        audio_vec = e.get("audio_vec", np.zeros(64))
        haptic_vec = e.get("haptic_vec", np.zeros(64))
        proprio_vec = e.get("proprio_vec", np.zeros(64))

        if c.get("vision"):
            brightness = float(vision_vec[31])
            contrast = float(vision_vec[32])
            n_contours = int(float(vision_vec[35]) * 50)
            if brightness > 0.7:
                bdesc = "画面非常亮 (可能面向光源/窗户)"
            elif brightness > 0.4:
                bdesc = "画面明亮 (正常室内照明)"
            elif brightness > 0.15:
                bdesc = "画面偏暗 (室内柔和光)"
            else:
                bdesc = "画面很暗 (可能背光/遮挡)"

            if n_contours < 3:
                odesc = "几乎看不到显著物体轮廓 — 环境简单空旷"
            elif n_contours < 10:
                odesc = f"可见约{n_contours}个物体轮廓 — 日常室内场景"
            else:
                odesc = f"画面中有很多物体({n_contours}个轮廓) — 丰富场景"

            vis_desc = f"[视觉] 摄像头就绪: {bdesc}, {odesc}。对比度{contrast:.2f}"
        else:
            vis_desc = "[视觉] 摄像头不可用 — 盲感知模式"

        if c.get("audio"):
            level = float(audio_vec[0])
            if level > 0.3:
                adesc = "有较响的声音"
            elif level > 0.05:
                adesc = "有轻微环境声"
            elif level > 0.005:
                adesc = "非常安静"
            else:
                adesc = "近乎无声"
            aud_desc = f"[听觉] 麦克风就绪: {adesc} (音量{level:.3f})"
        else:
            aud_desc = "[听觉] 麦克风未就绪"

        if c.get("haptic"):
            mx = float(haptic_vec[0])
            my = float(haptic_vec[1])
            mv = float(haptic_vec[2])
            if mv > 0.3:
                mdesc = "鼠标正在快速移动"
            elif mv > 0.05:
                mdesc = "鼠标在缓慢移动"
            else:
                mdesc = "鼠标几乎静止"
            hap_desc = f"[触觉] 鼠标XY=({mx*100:.0f}%,{my*100:.0f}%): {mdesc}"
        else:
            hap_desc = "[触觉] 鼠标/触控板未就绪"

        cpu = float(proprio_vec[0]) * 100
        mem = float(proprio_vec[1]) * 100
        temp = float(proprio_vec[5]) * 100
        bat = float(proprio_vec[6]) * 100
        fan = float(proprio_vec[7])

        if temp > 70:
            tdesc = f"温度偏高 ({temp:.0f}°C)"
        elif temp > 50:
            tdesc = f"温度正常 ({temp:.0f}°C)"
        else:
            tdesc = f"温度偏低 ({temp:.0f}°C)"

        if bat < 100:
            badesc = f"电池 {bat:.0f}%"
        else:
            badesc = "使用外接电源"

        pro_desc = f"[本体] CPU {cpu:.0f}%, 内存 {mem:.0f}%, {tdesc}, {badesc}"
        if fan > 0.5:
            pro_desc += ", 风扇转速较高"
        elif fan > 0.2:
            pro_desc += ", 风扇低速运转"

        if c.get("mirror"):
            mirror_vec = e.get("mirror_vec", np.zeros(128))
            left_r = float(mirror_vec[24])
            right_r = float(mirror_vec[25])
            text_d = float(mirror_vec[28]) * 100
            edge_d = float(mirror_vec[27]) * 100
            changed = int(mirror_vec[29] * 20)

            if text_d > 15:
                tdesc = "大量文字内容可见"
            elif text_d > 5:
                tdesc = "有文字内容"
            else:
                tdesc = "以结构/目录为主"

            mir_desc = (
                f"[镜像] 工作空间虚拟屏反馈: {tdesc}, "
                f"已变化{changed}次, 内容密度{edge_d:.1f}%"
            )
        else:
            mir_desc = "[镜像] 工作空间未激活 — 仅物理感知"

        lines = [
            "我对自己当前物理环境的统一感知:",
            "",
            f"  {vis_desc}",
            f"  {aud_desc}",
            f"  {hap_desc}",
            f"  {pro_desc}",
            f"  {mir_desc}",
            "",
            f"  融合感知向量: 256D ({', '.join(f'{k}={v:.2f}' for k,v in e.get('weights',{}).items() if v > 0)})",
            f"  可用通道: {'|'.join(f'{k}={v}' for k,v in c.items() if v)}",
        ]
        return "\n".join(lines)

    def get_fused_vector(self, sf: SensorFrame = None) -> np.ndarray:
        if sf is None:
            sf = self.tick()
        e = sf.encoded or self._encode(sf)
        return e.get("fused_vec", np.zeros(256, dtype=np.float32))

    @property
    def tick_count(self) -> int:
        return self._tick_count


def get_perception_space() -> UnifiedPerceptionSpace:
    """获取全局单例 UnifiedPerceptionSpace 实例"""
    if "_global_ups" not in get_perception_space.__dict__:
        get_perception_space._global_ups = UnifiedPerceptionSpace()
    return get_perception_space._global_ups


__all__ = [
    "UnifiedPerceptionSpace",
    "get_perception_space",
]
