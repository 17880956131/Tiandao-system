# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum


class DeploymentTier(Enum):
    MICRO = "micro"
    EMBEDDED = "embedded"
    DESKTOP = "desktop"
    SERVER = "server"
    CLOUD = "cloud"
    CLOUD_SUPER = "cloud_super"


from common.L1_0_definitions.types.self.evolving.types import HardwareProfile


@dataclass
class KernelConfig:
    enable_kg: bool = True
    enable_time_coord: bool = True
    enable_source_layer: bool = True
    enable_conflict_arbiter: bool = False
    enable_inference_chain: bool = False
    enable_anti_bubble: bool = False
    enable_integrity: bool = False
    enable_cognitive_matrix: bool = True
    enable_learning: bool = False
    enable_web_fetch: bool = False
    enable_response_composer: bool = True
