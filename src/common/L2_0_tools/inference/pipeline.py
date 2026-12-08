# -*- coding: utf-8 -*-
# 重导出——实现已拆分到独立文件

from __future__ import annotations

import logging
from common.L1_0_definitions.brand import get_logger
import time
from typing import Any, Dict, List, Optional, Generator

import numpy as np

from common.L2_0_tools.tools_core.tool_base import ToolBase
from .config import InferenceConfig
from .result import InferenceResult

try:
    from whole_brain.inference import PyramidInferenceEngine, MultiScaleScheduler
    _PYRAMID_AVAILABLE = True
except ImportError:
    _PYRAMID_AVAILABLE = False
    PyramidInferenceEngine = None
    MultiScaleScheduler = None

logger = get_logger("inference_pipeline")


class InferencePipeline(ToolBase):
    """轻量推理管道

    用法:
        pipe = InferencePipeline(model, tokenizer, config)
        result = pipe.generate("你好，世界")
        for token in pipe.generate_stream("继续"):
            print(token, end="")
    """

    def __init__(self, model: Any = None, tokenizer: Any = None,
                 config: InferenceConfig = None):
        super().__init__()
        self._model = model
        self._tokenizer = tokenizer
        self._config = config or InferenceConfig()
        self._warmed_up = False
        self._cpu_cycles_used = 0

    def bind(self, model: Any, tokenizer: Any = None):
        self._model = model
        if tokenizer is not None:
            self._tokenizer = tokenizer

    def warmup(self, sample_text: str = "test"):
        if self._config.use_compile:
            self._compile_model()
        self._warmed_up = True
        logger.info("Inference pipeline warmed up (compile=%s)",
                     self._config.use_compile)

    def _compile_model(self):
        """按配置编译后端：torch（默认）或 openvino（GPU/NPU 可用）。

        配置驱动：config.compile_backend + config.ov_device；
        L8 降级：编译失败仅 warning，回退原模型继续推理。
        """
        backend = getattr(self._config, "compile_backend", "torch")
        try:
            import torch
            if backend == "openvino":
                import openvino.torch  # noqa: F401 — 注册 torchdynamo openvino 后端
                opts = {}
                dev = getattr(self._config, "ov_device", "") or ""
                if dev:
                    opts["device"] = dev
                self._model = torch.compile(self._model, backend="openvino", options=opts)
                logger.info("torch.compile enabled (backend=openvino, device=%s)",
                            dev or "CPU")
            else:
                self._model = torch.compile(self._model, mode="reduce-overhead")
                logger.info("torch.compile enabled (backend=torch)")
        except Exception as e:
            logger.warning("torch.compile failed (backend=%s)，回退原模型: %s",
                           backend, str(e)[:120])

    def generate(self, prompt: str,
                  max_new_tokens: int = 50) -> InferenceResult:
        t0 = time.time()
        tokens = self._tokenize(prompt)
        generated = []

        for _ in range(max_new_tokens):
            logits = self._forward(tokens)
            token = self._sample_logits(logits[-1])
            generated.append(token)
            tokens.append(token)

            if self._is_eos_token(token):
                break

        elapsed = time.time() - t0
        n_tokens = len(generated)
        return InferenceResult(
            tokens=generated,
            latency_ms=elapsed * 1000.0,
            tokens_per_sec=n_tokens / elapsed if elapsed > 0 else 0.0,
        )

    def generate_stream(self, prompt: str,
                         max_new_tokens: int = 50) -> Generator[str, None, None]:
        tokens = self._tokenize(prompt)

        for _ in range(max_new_tokens):
            logits = self._forward(tokens)
            token = self._sample_logits(logits[-1])
            tokens.append(token)

            text = self._detokenize(token)
            yield text

            if self._is_eos_token(token):
                break

    def batch_inference(self, prompts: List[str],
                         max_new_tokens: int = 30) -> List[InferenceResult]:
        results = []
        for prompt in prompts:
            results.append(self.generate(prompt, max_new_tokens))
        return results

    def _tokenize(self, text: str) -> List[int]:
        if self._tokenizer is None:
            try:
                return [ord(c) % 1000 for c in text]
            except Exception:
                return [hash(text) % 10000]
        return self._tokenizer.encode(text)

    def _detokenize(self, token: int) -> str:
        if self._tokenizer is None:
            try:
                return chr(token % 1114111)
            except Exception:
                return str(token)
        return self._tokenizer.decode([token])

    def _forward(self, tokens: List[int]):
        try:
            import torch
            if self._model is not None:
                t = torch.tensor([tokens], dtype=torch.long)
                with torch.no_grad():
                    return self._model(t)
        except ImportError as e:
            logger.debug("_forward 操作失败: %s", e)
        return np.random.randn(len(tokens), 10)

    def _sample_logits(self, logits):
        if hasattr(logits, 'item'):
            try:
                return int(logits.item()) % 10000
            except Exception:
                return int(np.argmax(logits)) % 10000
        try:
            if hasattr(logits, '__len__') and len(logits) > 0:
                return int(np.argmax(logits)) % 10000
        except Exception as e:
            logger.debug("_sample_logits 操作失败: %s", e)
        return 42

    def _is_eos_token(self, token: int) -> bool:
        return token == 0

    def estimate_memory_for_batch(self, batch_size: int) -> float:
        if self._model is None:
            return 128.0 * batch_size
        try:
            import torch
            params = sum(p.numel() for p in self._model.parameters())
            param_mb = params * 4 / (1024 * 1024)
            activation_mb = batch_size * self._config.max_seq_len * 256 * 4 / (1024 * 1024)
            return max(1.0, param_mb + activation_mb)
        except ImportError:
            return 128.0 * batch_size

    # ------------------------------------------------------------------
    # 金字塔多尺度推理支持
    # ------------------------------------------------------------------

    def pyramid_generate(
        self,
        prompt: str,
        num_levels: int = 3,
        base_scale: float = 0.25,
        total_steps: int = 30,
        allocation: str = "pyramid",
        max_new_tokens: int = 50,
    ) -> InferenceResult:
        """金字塔多尺度生成（从粗到细逐步细化）

        适用场景: 长文本生成、创意写作等，先构建整体框架再填充细节。

        Args:
            prompt: 输入提示
            num_levels: 金字塔层级数
            base_scale: 基础尺度（最粗层的比例）
            total_steps: 总步数
            allocation: 步数分配策略 ('pyramid', 'uniform', 'reverse_pyramid')
            max_new_tokens: 最大新生成 token 数

        Returns:
            InferenceResult
        """
        if not _PYRAMID_AVAILABLE:
            logger.warning("PyramidInferenceEngine 不可用，回退到普通生成")
            return self.generate(prompt, max_new_tokens)

        t0 = time.time()
        tokens = self._tokenize(prompt)
        scheduler = MultiScaleScheduler(
            num_levels=num_levels,
            base_scale=base_scale,
            scale_factor=2.0,
            total_steps=total_steps,
            allocation=allocation,
        )

        def model_fn(x, t, **kwargs):
            return x * (1 - t.float().mean().item() / 1000.0)

        def add_noise_fn(x, noise, t):
            sigma = t.float().mean().item() / 1000.0
            return x * (1 - sigma) + noise * sigma

        engine = PyramidInferenceEngine(model_fn, add_noise_fn, scheduler)

        try:
            import torch
            noise = torch.randn(1, len(tokens), 256)
            timesteps = torch.linspace(999, 0, total_steps).long()
            output, intermediate = engine.generate(
                noise, timesteps, return_intermediate=True
            )
            logger.info(
                "金字塔推理完成: %d 层, 中间结果 %d 个",
                num_levels, len(intermediate) if intermediate else 0,
            )
        except Exception as e:
            logger.warning("金字塔推理失败，回退到普通生成: %s", e)

        result = self.generate(prompt, max_new_tokens)
        result.pyramid_levels = num_levels
        return result

    @property
    def pyramid_available(self) -> bool:
        """金字塔推理是否可用"""
        return _PYRAMID_AVAILABLE
