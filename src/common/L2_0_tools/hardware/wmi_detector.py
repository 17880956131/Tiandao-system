# -*- coding: utf-8 -*-
"""
Windows WMI 硬件检测器 — [P398] 已收敛为 hw_detector 委托壳

历史定位: 直接从设备管理器获取准确数据（替代 Python 库扫描）。
现状: 与 hw_detector.py 功能重复（规则F），且无外部调用方。
[P398] 改造: 全部函数委托 hw_detector（其内部已走 OSAL WMI 接口），
本模块仅保留函数签名兼容，防止任何存量动态导入断裂。
标记 deprecated，新增代码请直接使用 hw_detector 或 OSAL。

修复案例: 见 docs/archive/tasks_completed/HARDWARE_DETECT_FIX_CASE.md
"""
import logging
from typing import Dict, List

_logger = logging.getLogger("WMI")


def run_wmi_query(query: str, properties: List[str], timeout: int = 10) -> List[Dict]:
    """执行 WMI 查询（[P398] 委托 hw_detector → OSAL）"""
    from common.L2_0_tools.hardware.hw_detector import run_wmi_query as _run_wmi_query
    return _run_wmi_query(query, properties, timeout)


def run_wmi_filter_query(query: str, filter_clause: str, properties: List[str], timeout: int = 10) -> List[Dict]:
    """执行带过滤条件的 WMI 查询（[P398] 委托 OSAL）"""
    from common.L3_0_base.os_abstraction import get_os_adapter
    return get_os_adapter().run_wmi_filter_query(query, filter_clause, properties, timeout)


def detect_gpu() -> Dict:
    """检测 GPU 信息（[P398] 委托 hw_detector）"""
    from common.L2_0_tools.hardware.hw_detector import detect_gpu as _detect_gpu
    return _detect_gpu()


def detect_npu() -> Dict:
    """检测 NPU / AI 加速器（[P398] 委托 hw_detector）"""
    from common.L2_0_tools.hardware.hw_detector import detect_npu as _detect_npu
    return _detect_npu()


def detect_audio_input() -> Dict:
    """检测音频输入设备（麦克风，[P398] 委托 hw_detector）"""
    from common.L2_0_tools.hardware.hw_detector import detect_audio_input as _detect_audio_input
    return _detect_audio_input()


def detect_camera() -> Dict:
    """检测摄像头（[P398] 委托 hw_detector）"""
    from common.L2_0_tools.hardware.hw_detector import detect_camera as _detect_camera
    return _detect_camera()


def get_full_hardware_profile() -> Dict:
    """获取完整硬件档案（[P398] 委托 hw_detector）"""
    from common.L2_0_tools.hardware.hw_detector import get_full_hardware_profile as _get_profile
    return _get_profile()


# 导出（保持旧签名）
__all__ = [
    "run_wmi_query",
    "detect_gpu",
    "detect_npu",
    "detect_audio_input",
    "detect_camera",
    "get_full_hardware_profile",
]
