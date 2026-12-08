# -*- coding: utf-8 -*-
"""
SelfAssemblingModel 尾部 Mixin — P168 代码长度治理提取

从 model.py 提取：
  - project_hidden_to_cognitive / _run_core_encoder
  - _find_mmproj_path / inject_pretrained_vision_weights / _detect_hardware
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

# [P400] 修复：导入HardwareProfile，解决 name 'HardwareProfile' is not defined
from common.L1_0_definitions.types.self.evolving.types import HardwareProfile
from common.L1_0_definitions.strict_init import handle_init_error

logger = logging.getLogger("SelfAssemblingModel")


class SelfTailMixin:
    """自装配模型尾部 Mixin：hidden投影 + 核心编码 + mmproj + 硬件检测"""

    def project_hidden_to_cognitive(self, hidden: torch.Tensor) -> torch.Tensor:
        """把训练时 hidden 张量投影到 256D 认知空间

        - 1D/2D/3D 输入均支持, 自动取最后时间步
        - 维度匹配通过可训练 Linear, 而非截断
        - 该层会随 train_step 反向传播逐步学会最优投影
        """
        if hidden is None:
            return None
        _h = hidden
        if _h.dim() >= 2:
            _h = _h.reshape(-1, _h.shape[-1])[-1]  # [D]
        _in_dim = _h.shape[-1]
        self._ensure_hidden_proj(_in_dim)
        _proj = self.layers["hidden_to_cognitive"](_h.unsqueeze(0))
        return _proj.squeeze(0)  # [256]

    def _run_core_encoder(self, hidden: torch.Tensor) -> torch.Tensor:
        """运行 core_encoder 对 hidden 进行 self-attention 处理

        统一处理 ModuleList / ModuleDict / 单层 三种情况,
        供 forward 和 generate_from_cognitive_state 复用。

        Args:
            hidden: [B, T, d_model]
        Returns:
            [B, T, d_model] 经过 core_encoder 后的 hidden
        """
        if "core_encoder" not in self.layers:
            return hidden

        ce = self.layers["core_encoder"]

        # 情况1: ModuleList — 多层 transformer encoder
        if isinstance(ce, nn.ModuleList):
            x = hidden
            for enc in ce:
                # self-attention (FHA 4头 或 MultiheadAttention)
                if "fha" in enc:
                    fha = enc["fha"]
                    # [P0-fix] FourHeadAttention.forward(x, mask=None) 只接受1-2个参数
                    # 不是 MultiheadAttention 的 (q, k, v) 三参数形式
                    # [P226] Pre-LN: 先归一化再注意力（Qwen标准）
                    normed_x = enc["norm1"](x)
                    if "FourHeadAttention" in type(fha).__name__ or hasattr(fha, '_inner'):
                        attn_out = fha(normed_x)
                        if isinstance(attn_out, tuple):
                            attn_out = attn_out[0]
                    else:
                        attn_out, _ = fha(normed_x, normed_x, normed_x)
                else:
                    normed_x = enc["norm1"](x)
                    attn_out, _ = enc["attn"](normed_x, normed_x, normed_x)
                x = x + attn_out
                # FFN: [P226] Pre-LN + SwiGLU
                if "gate_proj" in enc:
                    normed_x = enc["norm2"](x)
                    gate = torch.nn.functional.silu(enc["gate_proj"](normed_x))
                    up = enc["ff1"](normed_x)
                    ff_out = enc["ff2"](gate * up)
                else:
                    normed_x = enc["norm2"](x)
                    ff_out = enc["ff2"](enc["act"](enc["ff1"](normed_x)))
                x = x + ff_out
            # 深度门控（标准模式下禁用，Qwen标准架构无此门控）
            if "core_stack_depth" in self.layers and not getattr(self, '_use_standard_attention', False):
                gate = torch.sigmoid(self.layers["core_stack_depth"]["gate"](x))
                x = gate * x + (1 - gate) * hidden
            return x

        # 情况2: ModuleDict — 单层
        if isinstance(ce, (dict, nn.ModuleDict)):
            x = hidden
            if "fha" in ce:
                fha = ce["fha"]
                # [P226] Pre-LN: 先归一化再注意力
                normed_x = ce["norm1"](x)
                if "FourHeadAttention" in type(fha).__name__ or hasattr(fha, '_inner'):
                    attn_out = fha(normed_x)
                    if isinstance(attn_out, tuple):
                        attn_out = attn_out[0]
                else:
                    attn_out, _ = fha(normed_x, normed_x, normed_x)
                x = x + attn_out
                # FFN: [P226] Pre-LN + SwiGLU
                if "gate_proj" in ce:
                    normed_x = ce["norm2"](x)
                    gate = torch.nn.functional.silu(ce["gate_proj"](normed_x))
                    up = ce["ff1"](normed_x)
                    ff_out = ce["ff2"](gate * up)
                else:
                    normed_x = ce["norm2"](x)
                    ff_out = ce["ff2"](ce["act"](ce["ff1"](normed_x)))
                x = x + ff_out
            if "core_stack_depth" in self.layers and not getattr(self, '_use_standard_attention', False):
                gate = torch.sigmoid(self.layers["core_stack_depth"]["gate"](x))
                x = gate * x + (1 - gate) * hidden
            return x

        # 情况3: 单个 nn.Module
        try:
            return ce(hidden)
        except Exception as e:
            logger.warning("_run_core_encoder 执行失败: %s", e)
            return hidden

    @staticmethod
    @torch.no_grad()
    def _find_mmproj_path() -> Optional[str]:
        """在种子/统一模型目录中查找 mmproj 文件
        [P505] data/seeds 已迁移到 data/models/gguf/mmproj（DOCUMENT_STATUS 2026-09-15），
        旧路径不再存在导致 mmproj 运行时找不到文件（"完全未使用"根因之一）。现优先查统一目录，兼容旧 seeds。
        """
        try:
            from common.L5_0_core.path_canon import path_canon
            candidates = [
                path_canon.canonicalize("data/models/gguf/mmproj"),
                os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', '..', '..', 'data', 'seeds'),
            ]
            for seeds_dir in candidates:
                seeds_dir = os.path.normpath(seeds_dir)
                if not os.path.isdir(seeds_dir):
                    continue
                for fname in os.listdir(seeds_dir):
                    if fname.startswith('mmproj-') and fname.endswith('.gguf'):
                        return os.path.join(seeds_dir, fname)
        except Exception as e:  # noqa: BLE001
            handle_init_error("model_tail_mixin", e, logger=logger)
            logger.warning("_find_mmproj_path 执行失败: %s", e)
        return None

    def inject_pretrained_vision_weights(self) -> dict:
        """注入预训练视觉权重（mmproj）

        Returns:
            注入结果统计 dict
        """
        result = {
            "success": False,
            "vision_encoder_type": getattr(self, '_vision_encoder_type', 'simple'),
            "loaded_count": 0,
            "total_params": 0,
            "error": None,
        }
        if getattr(self, '_vision_encoder_type', 'simple') != "qwen_vl":
            result["error"] = "vision encoder 不是 qwen_vl 类型"
            return result
        mmproj_path = getattr(self, '_mmproj_path', None)
        if mmproj_path is None:
            result["error"] = "未找到 mmproj 文件"
            return result
        try:
            encoder = self.layers["vision_encoder"]
            stats = encoder.load_mmproj_weights(mmproj_path)
            result["success"] = stats.get("success", False)
            result["loaded_count"] = stats.get("loaded", 0)
            result["total_params"] = stats.get("total", 0)
            result["mmproj_path"] = mmproj_path
        except Exception as e:  # noqa: BLE001
            handle_init_error("model_tail_mixin", e, logger=logger)
            result["error"] = str(e)
        return result

    @staticmethod
    def _detect_hardware() -> HardwareProfile:
        """检测硬件配置 — 跨平台检测器优先，Python 库补充

        修复案例: 见 docs/archive/tasks_completed/CROSSPLATFORM_HW_DETECTION.md

        [Phase 6.5 P3 T7] 测试环境跳过：TIANDAO_SKIP_HW_DETECT=1 时返回默认
        HardwareProfile，避免 pytest collect 阶段触发 PowerShell 卡住。
        生产环境不设置该变量，保持真实硬件检测。
        """
        import os
        if os.environ.get("TIANDAO_SKIP_HW_DETECT") == "1":
            logger.info("跳过硬件检测（TIANDAO_SKIP_HW_DETECT=1），返回默认 HardwareProfile")
            return HardwareProfile()

        hw = HardwareProfile()

        # 1. CPU / RAM — 跨平台检测器
        try:
            from common.L2_0_tools.hardware.hw_detector import detect_cpu, detect_ram
            cpu_info = detect_cpu()
            ram_info = detect_ram()
            hw.cpu_cores = cpu_info.get("cores_logical", 1)
            hw.ram_mb = ram_info.get("total_mb", 1024)
        except Exception as e:  # noqa: BLE001
            handle_init_error("model_tail_mixin", e, logger=logger)
            logger.debug("_detect_hardware 执行失败: %s", e)
            try:
                import os
                if os.name == "nt":
                    # [P515 修复] Windows ctypes 直读（去 psutil）
                    from common.L3_0_base.os_abstraction import win32_ctypes as _w32
                    _st = _w32.mem_status()
                    hw.cpu_cores = os.cpu_count() or 1
                    hw.ram_mb = (_st[0] // 1048576) if _st else 1024
                else:
                    import psutil
                    hw.cpu_cores = psutil.cpu_count(logical=True)
                    hw.ram_mb = psutil.virtual_memory().total // 1048576
            except Exception as e:  # noqa: BLE001
                handle_init_error("model_tail_mixin", e, logger=logger)
                logger.debug("_detect_hardware 执行失败: %s", e)

        # 2. GPU — 跨平台检测器（WMI / lspci / system_profiler）
        try:
            from common.L2_0_tools.hardware.hw_detector import detect_gpu
            gpu_info = detect_gpu()
            if gpu_info["available"]:
                hw.gpu_type = gpu_info["type"]
                hw.gpu_mem_mb = gpu_info["mem_mb"]
                hw.has_cuda = gpu_info["type"] == "nvidia"
                hw.has_xpu = gpu_info["type"] == "intel_arc"
                hw.has_rocm = gpu_info["type"] == "amd"
                hw.has_mps = gpu_info["type"] == "apple_mps"
                hw.gpu_devices = [d["name"] for d in gpu_info.get("devices", [])]
                logger.info(f"GPU: {hw.gpu_type} {hw.gpu_mem_mb}MB - {hw.gpu_devices}")
        except Exception as e:  # noqa: BLE001
            handle_init_error("model_tail_mixin", e, logger=logger)
            logger.debug(f"GPU 检测失败，回退到 torch: {e}")
            try:
                import torch
                hw.has_cuda = torch.cuda.is_available()
                if hw.has_cuda:
                    hw.gpu_type = "nvidia"
                    hw.gpu_mem_mb = torch.cuda.get_device_properties(0).total_memory // 1048576
                if hasattr(torch, 'xpu') and torch.xpu.is_available():
                    hw.has_xpu = True
                    hw.gpu_type = "intel_arc"
                    hw.gpu_mem_mb = torch.xpu.get_device_properties(0).total_memory // 1048576
                if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    hw.has_mps = True
                    hw.gpu_type = "apple_mps"
            except Exception as e:  # noqa: BLE001
                handle_init_error("model_tail_mixin", e, logger=logger)
                logger.debug("_detect_hardware 执行失败: %s", e)

        # 3. NPU — 跨平台检测器（WMI PNP / /sys/class/accel）
        try:
            from common.L2_0_tools.hardware.hw_detector import detect_npu
            npu_info = detect_npu()
            hw.npu_available = npu_info["available"]
            hw.npu_devices = npu_info.get("devices", [])
            if hw.npu_available:
                logger.info(f"NPU: {hw.npu_devices}")
        except Exception as e:  # noqa: BLE001
            handle_init_error("model_tail_mixin", e, logger=logger)
            logger.debug(f"NPU 检测失败: {e}")
            try:
                import openvino as ov
                hw.npu_available = "NPU" in ov.Core().available_devices
                hw.has_openvino = True
            except Exception as e:  # noqa: BLE001
                handle_init_error("model_tail_mixin", e, logger=logger)
                logger.debug("_detect_hardware 执行失败: %s", e)

        # 4. 摄像头 — 跨平台检测器
        try:
            from common.L2_0_tools.hardware.hw_detector import detect_camera
            cam_info = detect_camera()
            hw.camera_available = cam_info["available"]
        except Exception as e:  # noqa: BLE001
            handle_init_error("model_tail_mixin", e, logger=logger)
            logger.debug("_detect_hardware 执行失败: %s", e)
            try:
                import cv2
                cap = cv2.VideoCapture(0)
                hw.camera_available = cap.isOpened()
                cap.release()
            except Exception as e:  # noqa: BLE001
                handle_init_error("model_tail_mixin", e, logger=logger)
                logger.debug("_detect_hardware 执行失败: %s", e)

        # 5. 麦克风 — 跨平台检测器
        try:
            from common.L2_0_tools.hardware.hw_detector import detect_audio_input
            audio_info = detect_audio_input()
            hw.mic_available = audio_info["available"]
        except Exception as e:  # noqa: BLE001
            handle_init_error("model_tail_mixin", e, logger=logger)
            logger.debug("_detect_hardware 执行失败: %s", e)
            try:
                import sounddevice as sd
                _devices = sd.query_devices()
                hw.mic_available = any(d['max_input_channels'] > 0 for d in _devices) if _devices else False
            except Exception as e:  # noqa: BLE001
                handle_init_error("model_tail_mixin", e, logger=logger)
                logger.debug("_detect_hardware 执行失败: %s", e)

        return hw







