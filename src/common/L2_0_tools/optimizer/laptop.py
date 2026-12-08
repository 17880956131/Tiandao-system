# -*- coding: utf-8 -*-
# 重导出——实现已拆分到独立文件

from __future__ import annotations

import gc
import logging
from common.L1_0_definitions.brand import get_logger
from typing import Any, Dict, Optional

from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L2_0_tools.precision_level import PrecisionLevel
from common.L2_0_tools.memory_estimate import MemoryEstimate
from common.L2_0_tools.kv_cache import KVCacheKvCache

logger = get_logger("laptop_opt")


class LaptopOptimizer(ToolBase):
    """笔记本推理优化器 — 统一入口

    自动检测硬件能力并选择最优配置:
      - 有 CUDA GPU → FP16 + Flash Attention
      - 仅 CPU → INT8 量化 + ONNX Runtime
      - 内存 <8GB → INT4 量化 + 梯度检查点
    """

    def __init__(self, model: Any = None, precision: PrecisionLevel = None):
        super().__init__()
        self._model = model
        self._precision = precision
        self._kv_cache: Dict[str, KVCacheKvCache] = {}
        self._use_gpu = self._detect_gpu()
        self._ram_mb = self._detect_ram()
        self._quantized = False
        self._checkpoint_enabled = False

        logger.info(
            "LaptopOptimizer: gpu=%s ram=%dMB precision=%s",
            self._use_gpu, int(self._ram_mb),
            (precision or PrecisionLevel.FP16).value,
        )

    def _detect_gpu(self) -> bool:
        # [P603] 统一权威口径：capabilities.is_gpu_available() 覆盖 cuda/xpu/mps。
        # P595 曾把 cuda-only 扩为 cuda OR xpu（修复 Arc 误判）；本轮进一步收敛到
        # 能力层单一来源，避免各消费方自带探测口径打架。失败时降级为本地探测。
        try:
            from common.L3_0_base.hardware.capabilities import is_gpu_available
            result = is_gpu_available()
            logger.info("[P603] 笔记本优化 GPU 探测（权威口径 is_gpu_available）→ %s",
                        "Y" if result else "N")
            return result
        except ImportError as e:
            logger.debug("_detect_gpu 操作失败: %s", e)
        try:
            import torch
            if torch.cuda.is_available():
                return True
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                return True
            return False
        except ImportError:
            return False

    def _detect_ram(self) -> float:
        try:
            import psutil
            return psutil.virtual_memory().total / (1024 * 1024)
        except ImportError:
            return 8192.0

    def estimate_memory(self, param_count: int = 0) -> MemoryEstimate:
        if param_count == 0 and self._model is not None:
            param_count = sum(p.numel() for p in self._model.parameters())

        bpw = {
            PrecisionLevel.FP32: 4, PrecisionLevel.FP16: 2,
            PrecisionLevel.BF16: 2, PrecisionLevel.INT8: 1,
            PrecisionLevel.INT4: 0.5, PrecisionLevel.MIXED: 2.5,
        }
        bytes_per = bpw.get(self._precision or PrecisionLevel.FP16, 2)
        param_mb = param_count * bytes_per / (1024 * 1024)
        grad_mb = param_mb * 1.0
        opt_mb = param_mb * 2.0

        return MemoryEstimate(
            precision=self._precision or PrecisionLevel.FP16,
            param_count=param_count,
            param_mb=param_mb,
            gradient_mb=grad_mb,
            optimizer_mb=opt_mb,
            total_mb=param_mb + grad_mb + opt_mb,
        )

    def quantize_model(self) -> Any:
        """量化模型到目标精度"""
        if self._model is None:
            raise RuntimeError("No model bound. Call LaptopOptimizer(model, ...)")

        precision = self._precision or PrecisionLevel.FP16

        try:
            import torch

            if precision == PrecisionLevel.FP16:
                self._model = self._model.half()
                logger.info("Quantized to FP16")

            elif precision == PrecisionLevel.INT8:
                self._model = torch.quantization.quantize_dynamic(
                    self._model,
                    {torch.nn.Linear},
                    dtype=torch.qint8,
                )
                logger.info("Quantized to INT8 (dynamic)")

            elif precision == PrecisionLevel.INT4:
                try:
                    import bitsandbytes as bnb
                    for name, module in self._model.named_modules():
                        if isinstance(module, torch.nn.Linear):
                            setattr(
                                self._model, name.split('.')[-1] if '.' not in name else None,
                                bnb.nn.Linear4bit(
                                    module.in_features, module.out_features,
                                    bias=module.bias is not None,
                                ),
                            )
                    logger.info("Quantized to INT4 (bitsandbytes 4-bit)")
                except ImportError:
                    logger.warning("bitsandbytes not installed. Falling back to FP16.")
                    self._model = self._model.half()

            elif precision == PrecisionLevel.MIXED:
                self._model = self._model.half()
                for name, module in self._model.named_modules():
                    if isinstance(module, torch.nn.Linear):
                        try:
                            module = torch.quantization.quantize_dynamic(
                                module, {torch.nn.Linear}, dtype=torch.qint8)
                        except Exception as e:
                            logger.warning("quantize_model 操作失败: %s", e)
                logger.info("Mixed precision: FP16 base + INT8 Linear layers")

            self._quantized = True

        except ImportError:
            logger.warning("PyTorch not available. Model not quantized.")

        gc.collect()
        return self._model

    def enable_kv_cache(self, num_layers: int = 1):
        for i in range(num_layers):
            self._kv_cache[f"layer_{i}"] = KVCacheKvCache()
        logger.info("KV-Cache enabled for %d layers", num_layers)

    def clear_kv_cache(self):
        for cache in self._kv_cache.values():
            cache.clear()

    def get_kv_cache(self, layer_idx: int) -> Optional[KVCacheKvCache]:
        return self._kv_cache.get(f"layer_{layer_idx}")

    def enable_gradient_checkpointing(self):
        if self._model is None:
            return
        try:
            import torch
            if hasattr(self._model, 'gradient_checkpointing_enable'):
                self._model.gradient_checkpointing_enable()
            self._checkpoint_enabled = True
            logger.info("Gradient checkpointing enabled")
        except ImportError:
            logger.warning("PyTorch not available. Checkpointing not enabled.")

    def cpu_inference_path(self) -> Dict[str, bool]:
        """检测 CPU 推理可用路径"""
        paths = {}

        try:
            import onnxruntime
            paths["onnx_cpu"] = (
                "CPUExecutionProvider" in onnxruntime.get_available_providers())
        except ImportError:
            paths["onnx_cpu"] = False

        try:
            import openvino
            paths["openvino"] = True
        except ImportError:
            paths["openvino"] = False

        paths["pytorch_cpu"] = True
        paths["numpy_fallback"] = True

        return paths

    def profile_model(self, sample_input: Any = None) -> Dict[str, Any]:
        if self._model is None:
            return {}

        import time
        import torch

        param_count = sum(p.numel() for p in self._model.parameters())
        est = self.estimate_memory(param_count)

        if sample_input is not None:
            self._model.eval()
            with torch.no_grad():
                t0 = time.time()
                for _ in range(5):
                    _ = self._model(sample_input)
                elapsed = (time.time() - t0) / 5.0

                if self._use_gpu:
                    torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(10):
                    _ = self._model(sample_input)
                    if self._use_gpu:
                        torch.cuda.synchronize()
                avg_ms = (time.time() - t0) / 10.0 * 1000.0

            return {
                **est.to_dict(),
                "avg_latency_ms": round(avg_ms, 1),
                "warmup_s": round(elapsed, 1),
                "device": "cuda" if self._use_gpu else "cpu",
                "ram_mb": int(self._ram_mb),
                "quantized": self._quantized,
                "kv_cache_layers": len(self._kv_cache),
                "checkpointing": self._checkpoint_enabled,
                "cpu_backends": self.cpu_inference_path(),
            }

        return est.to_dict()

    def get_recommendation(self) -> Dict[str, Any]:
        ram = self._ram_mb
        gpu = self._use_gpu

        if gpu and ram >= 16384:
            rec = {"precision": "fp16", "batch_size": 8,
                   "strategy": "GPU FP16 + Flash Attention", "kv_cache": True}
        elif gpu and ram >= 8192:
            rec = {"precision": "fp16", "batch_size": 4,
                   "strategy": "GPU FP16 + Gradient Checkpointing", "kv_cache": True}
        elif ram >= 16384:
            rec = {"precision": "int8", "batch_size": 4,
                   "strategy": "CPU INT8 + ONNX Runtime", "kv_cache": True}
        elif ram >= 8192:
            rec = {"precision": "int8", "batch_size": 2,
                   "strategy": "CPU INT8 + Gradient Checkpointing", "kv_cache": False}
        else:
            rec = {"precision": "int4", "batch_size": 1,
                   "strategy": "CPU INT4 (bitsandbytes) + Minimal", "kv_cache": False}

        rec["ram_mb"] = int(ram)
        rec["gpu_available"] = gpu
        return rec

    @property
    def is_quantized(self) -> bool:
        return self._quantized

    @property
    def model(self) -> Any:
        return self._model
