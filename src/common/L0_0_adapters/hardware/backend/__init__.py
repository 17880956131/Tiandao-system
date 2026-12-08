# -*- coding: utf-8 -*-
"""硬件后端模块"""

from .variants.simulated import SimulatedBackend, create_simulated_backend
from .variants.adb import ADBBackend
from .variants.hdc import HDCBackend
from .variants.physical import PhysicalBackend
from .variants.ios import IOSBackend
from .variants.virtual_chassis import VirtualChassisBackend, VirtualDifferentialChassis
from .variants.smart_actuator import SmartActuatorBackend

__all__ = [
    'SimulatedBackend',
    'ADBBackend',
    'HDCBackend',
    'PhysicalBackend',
    'IOSBackend',
    'VirtualChassisBackend',
    'VirtualDifferentialChassis',
    'SmartActuatorBackend',
    'create_simulated_backend',
]