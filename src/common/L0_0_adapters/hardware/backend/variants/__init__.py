# -*- coding: utf-8 -*-
"""硬件后端变体"""

from .simulated import SimulatedBackend, create_simulated_backend
from .adb import ADBBackend
from .hdc import HDCBackend
from .physical import PhysicalBackend
from .ios import IOSBackend

__all__ = [
    'SimulatedBackend',
    'ADBBackend',
    'HDCBackend',
    'PhysicalBackend',
    'IOSBackend',
    'create_simulated_backend',
]