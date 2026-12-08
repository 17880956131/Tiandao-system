# -*- coding: utf-8 -*-
"""StableDiffusionBridge — 第三方 Stable Diffusion v1.5 权重桥接（bridge 模式）

[P415] 第三方模型统一接入：image_generation 区域 bridge 模式
[P422] 外部权重=老师，参数扩散进全脑（用完即散，最终全脑自建图像生成）

作用：
    1. text2img(prompt)     → PIL.Image（图像生成接口）
    2. encode_text(prompt)  → [77,768] 文本编码特征（text_encoder 输出）
    3. to_brain(features)   → 768 → 全脑视觉认知矩阵（参数扩散入口）

结构：
    diffusers StableDiffusionPipeline（本地完整目录，离线加载）
    ├─ text_encoder → CLIP 文本特征 [77,768]
    ├─ unet/vae → 图像生成
    └─ 768→128 投影层 → 全脑视觉认知矩阵

注册：
    configs/model/language_model_tree.yaml  models.stable-diffusion-v1.5（bridge_class 指向本类）

日期: 2026-09-29
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger("StableDiffusionBridge")

# 全脑视觉认知矩阵维度（visual_cortex）
BRAIN_VISION_DIM = 128
# SD v1.5 text_encoder 输出维度（CLIP ViT-L/14）
CLIP_TEXT_DIM = 768
# CLIP 序列长度（text_encoder 固定 77 tokens）
CLIP_SEQ_LEN = 77


class StableDiffusionBridge:
    """bridge 模式：diffusers SD v1.5 外部权重 → 全脑视觉认知矩阵"""

    def __init__(
        self,
        encoder_path: str = "data/models/stable-diffusion-v1-5",
        hidden_dim: int = BRAIN_VISION_DIM,
        device: str = "cpu",
        torch_dtype: str = "float16",
    ):
        self.encoder_path = encoder_path
        self.target_dim = hidden_dim
        self.device = device
        self.torch_dtype = torch_dtype
        self.available = False
        self._pipe = None
        self.projection = None

        try:
            import torch
            from diffusers import StableDiffusionPipeline
            path = str(encoder_path)
            if not Path(path, "model_index.json").exists():
                logger.warning("SD 目录缺少 model_index.json: %s", path)
                return
            dtype = getattr(torch, self.torch_dtype, torch.float32)
            # 本地文件为 fp16 变体（diffusion_pytorch_model.fp16.safetensors）；safety_checker 缺文件 → 跳过（可选组件）
            variant = "fp16" if dtype == torch.float16 else None
            self._pipe = StableDiffusionPipeline.from_pretrained(
                path, torch_dtype=dtype, variant=variant,
                safety_checker=None, local_files_only=True,
            )
            self._pipe.to(self.device)
            # text_encoder 特征 → 全脑视觉维投影（参数扩散层：初始随机，后续可被全脑训练接管）
            self.projection = torch.nn.Linear(CLIP_TEXT_DIM, self.target_dim)
            self.projection.eval()
            self.available = True
            logger.info("StableDiffusionBridge 就绪: %s (device=%s)", path, self.device)
        except Exception as e:
            logger.warning("StableDiffusionBridge 加载失败: %s", e)

    # ── 图像生成接口 ────────────────────────────────────────
    def text2img(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        steps: int = 20,
        height: int = 512,
        width: int = 512,
        seed: Optional[int] = None,
    ) -> Any:
        """文本 → 图像（PIL.Image），无 GPU 时自动用 CPU（慢但能跑）"""
        if not self.available:
            logger.warning("SD 不可用，无法生成")
            return None
        try:
            import torch
            gen = None
            if seed is not None:
                gen = torch.Generator(device=self.device).manual_seed(seed)
            img = self._pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=steps,
                height=height,
                width=width,
                generator=gen,
            ).images[0]
            return img
        except Exception as e:
            logger.warning("SD 生成失败: %s", e)
            return None

    # ── 特征桥接（外部权重参数扩散入口）──────────────────
    def encode_text(self, prompt: str) -> np.ndarray:
        """CLIP text_encoder 特征 [77, 768]（外部权重语义特征，供投影扩散）"""
        if not self._pipe is None:
            try:
                import torch
                with torch.no_grad():
                    te = self._pipe.text_encoder
                    tok = self._pipe.tokenizer(
                        prompt, return_tensors="pt", padding="max_length",
                        truncation=True, max_length=CLIP_SEQ_LEN,
                    )
                    feats = te(input_ids=tok.input_ids.to(self.device)).last_hidden_state
                return feats.detach().cpu().numpy().astype(np.float32)  # [1, 77, 768]
            except Exception as e:
                logger.warning("SD 文本编码失败: %s", e)
        return np.zeros((1, CLIP_SEQ_LEN, CLIP_TEXT_DIM), dtype=np.float32)

    def to_brain(self, features: np.ndarray) -> np.ndarray:
        """768 → 128 投影 → 全脑 visual_cortex 认知矩阵特征 [77, 128]"""
        if self.projection is None or len(features) == 0:
            return np.zeros((1, self.target_dim), dtype=np.float32)
        import torch
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(features, dtype=np.float32))
            if x.dim() == 2:
                x = x.unsqueeze(0)  # [1, T, 768]
            proj = self.projection(x)  # [1, T, 128]
        return proj.squeeze(0).numpy().astype(np.float32)

    def prompt_to_brain(self, prompt: str) -> np.ndarray:
        """端到端：文本 → CLIP 编码 → 投影 → 全脑 128 维特征 [77, 128]"""
        return self.to_brain(self.encode_text(prompt))

    # ── 状态 ────────────────────────────────────────────────
    def get_status(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "encoder_path": self.encoder_path,
            "text_dim": CLIP_TEXT_DIM,
            "brain_dim": self.target_dim,
            "device": self.device,
            "torch_dtype": self.torch_dtype,
        }


__all__ = ["StableDiffusionBridge", "BRAIN_VISION_DIM", "CLIP_TEXT_DIM"]
