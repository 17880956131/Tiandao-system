"""
UnifiedPerceptionSpace — 统一感知空间 v1.0

架构原则:
  "摄像头" 不等于 "摄像头硬件"，它是所有感知层物理硬件的抽象集合:
    ├── 视觉通道:  物理摄像头 (cv2.VideoCapture)  → 128D
    ├── 听觉通道:  麦克风 (PyAudio/sounddevice)    → 64D
    ├── 触觉通道:  鼠标/触控板/键盘 (pynput/win32)  → 64D
    ├── 本体通道:  CPU/内存/磁盘/风扇/温度 (psutil) → 64D
    └── 跨模态融合: 0.35×视觉 + 0.25×听觉 + 0.15×触觉 + 0.25×本体 → 256D

关键约束:
  ⛔ 永远不要截取自己的屏幕
  ⛔ 不可用 mss/pyautogui/pillow-grab 抓取桌面
  ⛔ "工作空间" 是输出工具，不是感知输入
  ⛔ 第一视角运行时 (daemon/后台)，自我截屏 = 无限镜面崩溃

  正确做法:
  ✅ 摄像头 = 所有硬件传感器的统称
  ✅ 屏幕内容只有在用户明确要求"帮我操作GUI"时，才作为一次性按需工具读取
  ✅ 后台运行时，只通过统一的传感器阵列感知物理环境

模块拆分:
  - unified_perception_space_types.py: SensorFrame 类型定义
  - unified_perception_space_spatial.py: 5个感知通道实现
  - unified_perception_space_core.py: UnifiedPerceptionSpace 主类
"""

from __future__ import annotations

from .types import SensorFrame
from ...spatial import (
    WorkspaceTool,
    _AudioChannel,
    _HapticChannel,
    _ProprioChannel,
    _VisionChannel,
    _WorkspaceMirrorChannel,
)
from .core import (
    UnifiedPerceptionSpace,
    get_perception_space,
)

__all__ = [
    "UnifiedPerceptionSpace",
    "SensorFrame",
    "WorkspaceTool",
    "_VisionChannel",
    "_AudioChannel",
    "_HapticChannel",
    "_ProprioChannel",
    "_WorkspaceMirrorChannel",
    "get_perception_space",
]
