# -*- coding: utf-8 -*-
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.vision.optical_flow_types import (
    OpticalFlowAlgorithm, OpticalFlowRepresentation, OpticalFlowConfig,
)
"""统一光流计算模块 - Unified Optical Flow

实现统一的光流计算,支持多种算法和表示形式
"""

from typing import Dict, Any
import numpy as np
import logging
_logger = logging.getLogger(__name__)


class UnifiedOpticalFlow(BaseModule):
    """统一的光流计算器"""

    def __init__(self, config: OpticalFlowConfig):
        self.config = config
        self.flow_field = None
        self._initialized = False
        self._device = None
        self._algorithm = None

        if not config.lazy_init:
            self.initialize()

    def initialize(self):
        """延迟初始化:到第一次调用时才真正初始化""",

        if self._initialized:
            return

        try:
            self._device = self._try_initialize_device(
                self.config.preferred_device,
                self.config.fallback_devices
            )

            self._algorithm = self._load_algorithm(
                self.config.algorithm,
                self._device
            )

            self._initialized = True
            print(
                f"✓ OpticalFlow initialized: {self.config.algorithm.value} on {self._device}")

        except Exception as e:
            self._handle_init_failure(e)

    def _try_initialize_device(self, preferred, fallbacks):
        """智能设备选择和初始化"""
        devices_to_try = [preferred] + (fallbacks or [])

        for device in devices_to_try:
            try:
                if device == "gpu":
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        return "gpu"
                elif device == "npu":
                    try:
                        return "npu"
                    except ImportError as e:
                        _logger.debug("_try_initialize_device 执行失败: %s", e)
                        print("⚠ NPU not available, skipping")
                        continue
                elif device == "cpu":
                    return "cpu"
            except Exception as e:
                print(f"⚠ Device {device} init failed: {e}")
                continue

        raise RuntimeError(f"No device available from {devices_to_try}")

    def _load_algorithm(self, algo: OpticalFlowAlgorithm, device: str):
        """根据设备和算法选择实现"""

        if algo == OpticalFlowAlgorithm.RAFT:
            if device == "gpu":
                try:
                    from .algorithms.raft.gpu import RAFT_GPU
                    # [收口 2026-08-18] 原 device="cuda" 硬编码 → RAFT_GPU 内部按
                    # 注册表 perception.optical_flow 解析（xpu→cuda→cpu），配置驱动
                    return RAFT_GPU(
                        num_iterations=self.config.num_iterations,
                    )
                except ImportError as e:
                    print(f"⚠ RAFT GPU unavailable: {e}, falling back to CPU")
                    # [修复 2026-08-17 懒加载死引用] raft_cpu 无实现 → L8 降级 Farneback
                    try:
                        from .algorithms.raft_cpu import RAFT_CPU
                        return RAFT_CPU(
                            num_iterations=self.config.num_iterations)
                    except ImportError as e2:
                        logging.getLogger(__name__).warning(
                            "raft_cpu 不可用，降级 Farneback: %s", e2)
                        from common.L4_0_engines.vision.optical_flow.algorithms.farneback import Farneback
                        return Farneback(
                            poly_n=self.config.poly_n, device="cpu")

        elif algo == OpticalFlowAlgorithm.FARNEBACK:
            # [修复 2026-08-17 懒加载死引用] .algorithms.farneback 无实现 → 真实落点
            from common.L4_0_engines.vision.optical_flow.algorithms.farneback import Farneback
            return Farneback(
                poly_n=self.config.poly_n,
                device=device
            )

        elif algo == OpticalFlowAlgorithm.LUCASKANADE:
            # [修复 2026-08-17 懒加载死引用] lucas_kanade 无实现 → L8 降级 Farneback
            try:
                from .algorithms.lucas_kanade import LucasKanade
            except ImportError as e:
                _logger.debug("_load_algorithm 执行失败: %s", e)
                logging.getLogger(__name__).warning(
                    "lucas_kanade 不可用，降级 Farneback")
                from common.L4_0_engines.vision.optical_flow.algorithms.farneback import Farneback
                return Farneback(
                    poly_n=self.config.poly_n, device=device)
            return LucasKanade(
                window_size=self.config.window_size,
                device=device
            )

    def compute(self, frame_t: np.ndarray, frame_t1: np.ndarray) -> Dict[str, np.ndarray]:
        """计算光流,返回统一的多种表示"""
        if not self._initialized:
            self.initialize()

        try:
            self.flow_field = self._algorithm.compute(frame_t, frame_t1)
            return self._represent_flow(self.flow_field)

        except Exception as e:
            print(f"❌ OpticalFlow computation failed: {e}")
            return self._get_fallback_flow()

    def _represent_flow(self, flow_vector: np.ndarray) -> Dict[str, np.ndarray]:
        """将向量场转换为配置指定的表示形式"""
        results = {}

        results['vector'] = flow_vector

        magnitude = np.sqrt(flow_vector[..., 0]**2 + flow_vector[..., 1]**2)
        angle = np.arctan2(flow_vector[..., 1], flow_vector[..., 0])
        results['magnitude'] = magnitude
        results['angle'] = angle
        results['polar'] = np.stack([magnitude, angle], axis=-1)

        results['components'] = flow_vector

        rep_type = self.config.representation.value
        return {rep_type: results[rep_type]}

    def _get_fallback_flow(self) -> Dict[str, np.ndarray]:
        """计算失败时的零值回退"""

        if self.flow_field is not None:
            H, W = self.flow_field.shape[:2]
        else:
            H, W = 480, 640

        return {
            'vector': np.zeros((H, W, 2), dtype=np.float32),
            'scalar': np.zeros((H, W), dtype=np.float32),
            'magnitude': np.zeros((H, W), dtype=np.float32),
            'polar': np.zeros((H, W, 2), dtype=np.float32),
            'components': np.zeros((H, W, 2), dtype=np.float32),
        }

    def _handle_init_failure(self, error: Exception):
        """初始化失败时的优雅降级"""

        logging.error(f"OpticalFlow initialization failed: {error}")
        logging.warning("System will use zero-flow fallback mode")
        logging.warning("Physical environment verification will be limited")

        print(f"❌ OpticalFlow initialization failed: {error}")
        print("⚠️ System will use zero-flow fallback mode")
        print(" Physical environment verification will be limited")

        self.record_to_eye({
            "event": "optical_flow_init_failure",
            "error": str(error),
            "recovery_mode": "zero_flow",
        })

        self._initialized = False

    def record_to_eye(self, event: Dict):
        """上报到天眼监控系统"""

    def get_status(self) -> Dict[str, Any]:
        """获取光流计算器状态"""
        return {
            'initialized': self._initialized,
            'device': self._device,
            'algorithm': self.config.algorithm.value if self._initialized else None,
            'representation': self.config.representation.value,
            'status': 'ready' if self._initialized else 'fallback'
        }


class BaseOpticalFlowAlgorithm(BaseModule):
    """光流算法基类"""

    def compute(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """计算光流"""
        raise NotImplementedError


def create_optical_flow_config(
    algorithm: str = "farneback",
    representation: str = "vector",
    preferred_device: str = "gpu",
    fallback_devices: list = None,
) -> OpticalFlowConfig:
    """创建光流配置"""
    return OpticalFlowConfig(
        algorithm=OpticalFlowAlgorithm(algorithm),
        representation=OpticalFlowRepresentation(representation),
        preferred_device=preferred_device,
        fallback_devices=fallback_devices or ["cpu"]
    )


def create_unified_optical_flow(config: OpticalFlowConfig = None) -> UnifiedOpticalFlow:
    """创建统一光流计算器"""

    if config is None:
        config = create_optical_flow_config()
    return UnifiedOpticalFlow(config)
