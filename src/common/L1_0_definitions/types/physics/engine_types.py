# -*- coding: utf-8 -*-
"""纯物理引擎类型定义 — L1 定义层版本"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Tuple

import numpy as np


class BodyType(Enum):
    DYNAMIC = "dynamic"
    STATIC = "static"
    KINEMATIC = "kinematic"


class ShapeType(Enum):
    SPHERE = "sphere"
    BOX = "box"
    CYLINDER = "cylinder"
    PLANE = "plane"


@dataclass
class RigidBody:
    body_id: str
    body_type: BodyType = BodyType.DYNAMIC
    shape: ShapeType = ShapeType.SPHERE
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    orientation: np.ndarray = field(default_factory=lambda: np.array([1, 0, 0, 0], dtype=np.float32))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    mass: float = 1.0
    radius: float = 0.5
    half_extents: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5, 0.5], dtype=np.float32))
    restitution: float = 0.3
    friction: float = 0.5
    is_ground: bool = False
    is_active: bool = True
    color: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    label: str = ""


@dataclass
class ContactPoint:
    body_a: str
    body_b: str
    position: np.ndarray
    normal: np.ndarray
    penetration: float
    impulse: float = 0.0


@dataclass
class PhysicsState:
    bodies: List[RigidBody] = field(default_factory=list)
    contacts: List[ContactPoint] = field(default_factory=list)
    simulation_time: float = 0.0
    step_count: int = 0
    total_energy: float = 0.0
    collision_count: int = 0


__all__ = [
    "BodyType", "ShapeType", "RigidBody", "ContactPoint", "PhysicsState",
]
