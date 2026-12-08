# -*- coding: utf-8 -*-
"""硬件网关适配层 + GUI 理解 + 手机操作闭环 + 语音操作闭环"""
from .hardware_gateway import HardwareGateway
from .autonomic_regulator import AutonomicRegulator
from .gui_understanding import GuiUnderstanding
from .phone_loop import PhoneOperationLoop
from .voice_operation_loop import VoiceOperationLoop
# [M2 2026-09-12 行动落地硬件] 运动命令 → HardwareGateway.control 薄桥接（配置门控，默认关）
from .action_bridge import HardwareActionBridge

__all__ = ["HardwareGateway", "AutonomicRegulator", "GuiUnderstanding",
           "PhoneOperationLoop", "VoiceOperationLoop", "HardwareActionBridge"]
