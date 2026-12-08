# -*- coding: utf-8 -*-
"""OpenVINO 引擎适配器 — P499.10

把 common/L4_0_engines/inference/backend.py 的 OpenVINO 推理后端
包装成通用引擎接口。利用 Intel Arc GPU / NPU 做硬件加速。
"""
from __future__ import annotations
import logging
from typing import Any, Dict, Optional

from common.L4_0_engines.model_engine_base import ModelEngineBase
from common.L1_0_definitions.strict_init import handle_init_error

logger = logging.getLogger("openvino_engine")


class OpenVinoEngine(ModelEngineBase):
    """OpenVINO 硬件加速引擎"""

    def __init__(self):
        self._backend = None
        self._loaded = False
        self._device = None

    def load(self, config: Dict[str, Any]) -> bool:
        """探测 OpenVINO 运行时与可用设备。

        引擎层只负责“运行时是否可用 + 设备清单”。具体组件的
        OpenVINOBackend 构造必须提供 name/model/input_shape，由
        InferenceDispatcher 在注册具体组件时创建，本处无具体模型、
        不应也无法无参实例化。
        """
        try:
            from common.L4_0_engines.inference.backend import (
                _HAS_OPENVINO,
                _detect_ov_devices,
                _select_inference_device,
            )
        except Exception as e:  # noqa: BLE001
            # 编程错误（坏导入等）直接抛出；环境故障登记后降级返回 False
            handle_init_error("openvino_engine", e, logger=logger)
            return False

        if not _HAS_OPENVINO:
            logger.info("OpenVINO 运行时未安装或已被 NO_OPENVINO 禁用")
            return False

        devices = _detect_ov_devices()
        if not devices:
            logger.warning("OpenVINO 运行时已安装，但无可用设备")
            return False

        # 复用 backend 既有 NPU>GPU>CPU 优先级与环境变量过滤口径，避免静默落 CPU
        self._device = _select_inference_device()
        self._loaded = True
        logger.info("OpenVINO 就绪, 设备=%s (全部设备=%s)", self._device, devices)
        return True

    def unload(self) -> None:
        self._backend = None
        self._loaded = False

    def think(self, text: str, context: Optional[Dict] = None) -> str:
        # OpenVINO 后端主要用于视觉/多模态推理，不是文本生成
        # 文本生成还是走 llama_cpp 或 full_brain
        return ""

    def get_state(self) -> Dict[str, Any]:
        return {
            "loaded": self._loaded,
            "backend": "openvino",
            "device": self._device,
        }
