# -*- coding: utf-8 -*-
"""
扩散模型桥接器 — 从 HuggingFace 下载开源扩散模型, 接入天道视觉管道

开源扩散模型三选一 (按速度排序):
  LCM-LoRA  (最快)   → latent-consistency/lcm-lora-sdv1-5  (150MB LoRA + 4GB SD1.5基座)
                       4-8步去噪, 512×512 ~1s (GPU) / ~30s (CPU)
  SD-Turbo  (快)      → stabilityai/sd-turbo                (2.5GB)
                       1-4步去噪, 512×512 ~0.5s (GPU) / ~20s (CPU)
  SSD-1B    (小)      → segmind/SSD-1B                     (2.1GB, SDXL蒸馏)
                       20-30步, 1024×1024 ~1.5s (GPU)

推荐: LCM-LoRA (速度快, 质量可接受, 社区最活跃)

用法:
  bridge = DiffusionModelBridge(model_type="lcm_lora")
  bridge.download_and_load()           # 首次自动从HuggingFace下载(约4.2GB)
  next_frame = bridge.predict_frame(   # 帧预测: img2img
      previous_frame,                  # 前一帧 (numpy/PIL)
      guidance_scale=2.0,               # 条件跟随强度
      strength=0.3,                     # 变化幅度 (0=不变, 1=完全重绘)
  )
  bridge.generate(                     # 条件生成
      prompt="apple rolling on table",
      condition_image=frame,
      strength=0.5,
  )

依赖:
  pip install diffusers accelerate transformers safetensors

与天道已有管道集成:
  YOLO检测 → condition_prompt → DiffusionModelBridge → 下一帧 → 认知矩阵
"""
from __future__ import annotations
from common.L2_0_tools.tools_core.tool_base import ToolBase
from common.L2_0_tools.path.canon import path_canon

import logging
import os
import sys
import time
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from common.L2_0_tools.engines_toolkit.diffusion._types import (
    DiffusionModelType,
    DownloadSource,
    DiffusionModelConfig,
)

logger = logging.getLogger("DiffusionBridge")

_DIFFUSION_CACHE: Optional[str] = None

def _get_diffusion_cache() -> str:
    global _DIFFUSION_CACHE
    if _DIFFUSION_CACHE is None:
        _DIFFUSION_CACHE = str(path_canon.get_data_dir("diffusion_cache"))
        os.makedirs(_DIFFUSION_CACHE, exist_ok=True)
    return _DIFFUSION_CACHE

def __getattr__(name: str):
    if name == "DIFFUSION_CACHE":
        return _get_diffusion_cache()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# modelscope 模型ID映射 (国内可直接下载)
MODELSCOPE_MAP = {
    "runwayml/stable-diffusion-v1-5": "AI-ModelScope/stable-diffusion-v1-5",
    "latent-consistency/lcm-lora-sdv1-5": "AI-ModelScope/lcm-lora-sdv1-5",
    "stabilityai/sd-turbo": "AI-ModelScope/sd-turbo",
    "segmind/SSD-1B": "AI-ModelScope/SSD-1B",
    "nota-ai/bk-sdm-small": "AI-ModelScope/bk-sdm-small",
}


def _download_from_modelscope(model_id: str, cache_dir: str) -> Optional[str]:
    try:
        from modelscope import snapshot_download
        ms_id = MODELSCOPE_MAP.get(model_id, model_id.replace("/", "_"))
        logger.info("  从 ModelScope 下载: %s → %s", model_id, ms_id)
        local_dir = snapshot_download(
            ms_id,
            cache_dir=cache_dir,
            revision="master",
        )
        return local_dir
    except Exception as e:
        logger.warning("  ModelScope 下载失败: %s", e)
        return None


def _download_from_hf_mirror(model_id: str, cache_dir: str) -> Optional[str]:
    try:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        from huggingface_hub import snapshot_download
        logger.info("  从 HF-Mirror 下载: %s", model_id)
        local_dir = snapshot_download(
            model_id,
            cache_dir=cache_dir,
        )
        return local_dir
    except Exception as e:
        logger.warning("  HF-Mirror 下载失败: %s", e)
        return None


def _download_from_huggingface(model_id: str, cache_dir: str) -> Optional[str]:
    try:
        from huggingface_hub import snapshot_download
        logger.info("  从 HuggingFace 下载: %s", model_id)
        local_dir = snapshot_download(
            model_id,
            cache_dir=cache_dir,
        )
        return local_dir
    except Exception as e:
        logger.warning("  HuggingFace 下载失败: %s", e)
        return None


def download_model(model_id: str, cache_dir: str,
                   sources: Optional[List[DownloadSource]] = None) -> Optional[str]:
    if sources is None:
        sources = [
            DownloadSource.MODELSCOPE,
            DownloadSource.HF_MIRROR,
            DownloadSource.HUGGINGFACE,
        ]

    for source in sources:
        if source == DownloadSource.MODELSCOPE:
            path = _download_from_modelscope(model_id, cache_dir)
        elif source == DownloadSource.HF_MIRROR:
            path = _download_from_hf_mirror(model_id, cache_dir)
        elif source == DownloadSource.HUGGINGFACE:
            path = _download_from_huggingface(model_id, cache_dir)
        else:
            continue
        if path:
            return path

    return None


MODEL_REGISTRY: Dict[DiffusionModelType, DiffusionModelConfig] = {
    DiffusionModelType.LCM_LORA: DiffusionModelConfig(
        model_id="latent-consistency/lcm-lora-sdv1-5",
        base_model_id="runwayml/stable-diffusion-v1-5",
        lora_id="latent-consistency/lcm-lora-sdv1-5",
        description="LCM-LoRA: SD1.5 + Latent Consistency Model LoRA, 4-8步去噪",
        num_inference_steps=4,
        default_guidance_scale=1.5,
        image_size=512,
        estimated_download_gb=4.2,
    ),
    DiffusionModelType.SD_TURBO: DiffusionModelConfig(
        model_id="stabilityai/sd-turbo",
        base_model_id="",
        lora_id="",
        description="SD-Turbo: 1-4步去噪, 最快的扩散模型之一",
        num_inference_steps=2,
        default_guidance_scale=0.0,
        image_size=512,
        estimated_download_gb=2.5,
    ),
    DiffusionModelType.SSD_1B: DiffusionModelConfig(
        model_id="segmind/SSD-1B",
        base_model_id="",
        lora_id="",
        description="SSD-1B: SDXL蒸馏版, 删除30%参数, 支持1024×1024",
        num_inference_steps=20,
        default_guidance_scale=7.5,
        image_size=1024,
        estimated_download_gb=2.1,
    ),
    DiffusionModelType.BK_SDM_SMALL: DiffusionModelConfig(
        model_id="nota-ai/bk-sdm-small",
        base_model_id="",
        lora_id="",
        description="BK-SDM-Small: 极致轻量, ~500MB, 1步去噪, 适合嵌入式/CPU",
        num_inference_steps=1,
        default_guidance_scale=0.0,
        image_size=512,
        estimated_download_gb=0.5,
    ),
}


# ═══ DiffusionModelBridge ═══

class DiffusionModelBridge(ToolBase):
    """
    扩散模型桥接器 — 下载 + 推理

    首次调用 download_and_load() 时自动从 HuggingFace 下载模型。

    下载来源: HuggingFace Hub (https://huggingface.co)
    - LCM-LoRA:    huggingface.co/latent-consistency/lcm-lora-sdv1-5
    - SD-Turbo:    huggingface.co/stabilityai/sd-turbo
    - SSD-1B:      huggingface.co/segmind/SSD-1B

    速度参考 (GPU=RTX3060 12GB):
      LCM-LoRA:  4步  ~0.8s  / 8步  ~1.5s
      SD-Turbo:  2步  ~0.4s
      SSD-1B:    20步 ~1.2s
    """

    def __init__(
        self,
        model_type: DiffusionModelType = DiffusionModelType.LCM_LORA,
        device: str = "auto",
        dtype: str = "float16",
    ):
        self.model_type = model_type
        self.config = MODEL_REGISTRY[model_type]
        self._device = device
        self._dtype = dtype
        self._pipe: Any = None
        self._loaded = False
        self._lock = threading.RLock()
        self._stats: Dict[str, Any] = {
            "generations": 0,
            "total_inference_ms": 0.0,
            "download_status": "not_started",
        }

    # ── 依赖检查 ──

    def check_dependencies(self) -> Dict[str, bool]:
        deps = {}
        checks = [
            ("diffusers", "diffusers"),
            ("torch", "torch"),
            ("transformers", "transformers"),
            ("PIL/Pillow", "PIL"),
        ]
        for label, module in checks:
            try:
                __import__(module)
                deps[label] = True
            except ImportError:
                deps[label] = False
        return deps

    def install_missing_deps(self) -> bool:
        deps = self.check_dependencies()
        missing = [k for k, v in deps.items() if not v]
        if not missing:
            return True
        logger.info("安装缺失依赖: %s", missing)
        try:
            import subprocess
            pkgs = []
            if "diffusers" in missing:
                pkgs.append("diffusers")
            if "transformers" in missing:
                pkgs.append("transformers")
            if "torch" in missing:
                pkgs.append("torch")
            if pkgs:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install"] + pkgs,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            return True
        except Exception:
            return False

    # ── 下载与加载 ──

    def download_and_load(self, force_redownload: bool = False) -> bool:
        with self._lock:
            if self._loaded and not force_redownload:
                return True

            logger.info("下载/加载扩散模型: %s", self.config.model_id)
            self._stats["download_status"] = "downloading"

            # 多源下载 → 本地路径
            local_model_path = download_model(
                self.config.model_id, DIFFUSION_CACHE,
            )
            if local_model_path:
                logger.info("  模型已下载到: %s", local_model_path)
            model_source = local_model_path if local_model_path else self.config.model_id

            try:
                import torch

                # 解析设备
                if self._device == "auto":
                    # [DeviceRole-P1 2026-08-18] 硬编码设备收口
                    from common.L2_0_tools.hardware.device_role import resolve_device_default
                    device = resolve_device_default(None, "inference.generate_decoder")
                else:
                    device = self._device

                dtype_map = {
                    "float16": torch.float16,
                    "float32": torch.float32,
                    "bfloat16": torch.bfloat16,
                }
                torch_dtype = dtype_map.get(self._dtype, torch.float16)

                logger.info("  设备: %s, 精度: %s", device, self._dtype)

                if self.model_type == DiffusionModelType.LCM_LORA:
                    self._load_lcm_lora(device, torch_dtype, model_source)
                elif self.model_type == DiffusionModelType.SD_TURBO:
                    self._load_sd_turbo(device, torch_dtype, model_source)
                elif self.model_type == DiffusionModelType.SSD_1B:
                    self._load_ssd_1b(device, torch_dtype, model_source)
                elif self.model_type == DiffusionModelType.BK_SDM_SMALL:
                    self._load_bk_sdm(device, torch_dtype, model_source)

                self._loaded = True
                self._stats["download_status"] = "ready"
                logger.info("模型加载完成: %s", self.config.description)
                return True

            except Exception as e:
                self._stats["download_status"] = f"failed: {e}"
                logger.error("模型加载失败: %s", e)
                return False

    def _load_lcm_lora(self, device: str, torch_dtype, model_source: str):
        from diffusers import StableDiffusionImg2ImgPipeline, LCMScheduler

        self._pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            self.config.base_model_id if model_source == self.config.model_id else model_source,
            torch_dtype=torch_dtype,
            cache_dir=DIFFUSION_CACHE,
            safety_checker=None,
        )
        self._pipe.scheduler = LCMScheduler.from_config(
            self._pipe.scheduler.config,
        )
        self._pipe.load_lora_weights(
            self.config.lora_id,
            cache_dir=DIFFUSION_CACHE,
        )
        self._pipe.fuse_lora()
        self._pipe.to(device)
        self._pipe.enable_attention_slicing()

    def _load_sd_turbo(self, device: str, torch_dtype, model_source: str):
        from diffusers import AutoPipelineForImage2Image

        self._pipe = AutoPipelineForImage2Image.from_pretrained(
            model_source,
            torch_dtype=torch_dtype,
            cache_dir=DIFFUSION_CACHE if model_source == self.config.model_id else None,
            variant="fp16" if "16" in str(torch_dtype) else None,
        )
        self._pipe.to(device)

    def _load_ssd_1b(self, device: str, torch_dtype, model_source: str):
        from diffusers import StableDiffusionXLPipeline

        self._pipe = StableDiffusionXLPipeline.from_pretrained(
            model_source,
            torch_dtype=torch_dtype,
            cache_dir=DIFFUSION_CACHE if model_source == self.config.model_id else None,
            use_safetensors=True,
        )
        self._pipe.to(device)

    def _load_bk_sdm(self, device: str, torch_dtype, model_source: str):
        from diffusers import StableDiffusionPipeline

        self._pipe = StableDiffusionPipeline.from_pretrained(
            model_source,
            torch_dtype=torch_dtype,
            cache_dir=DIFFUSION_CACHE if model_source == self.config.model_id else None,
            safety_checker=None,
        )
        self._pipe.to(device)

    # ── 帧预测 (img2img) ──

    def predict_frame(
        self,
        image: Any,
        prompt: str = "",
        guidance_scale: Optional[float] = None,
        strength: float = 0.35,
        num_inference_steps: Optional[int] = None,
        negative_prompt: str = "",
        seed: Optional[int] = None,
    ) -> Optional[Any]:
        """
        帧预测 — img2img 前向生成

        Args:
          image:        前一帧 (PIL.Image, numpy (H,W,3) uint8, 或文件路径)
          prompt:       条件文本 (如 "a red apple rolling on a wooden table")
          guidance_scale: 条件跟随强度 (LCM建议 1.0~2.0, SSD建议 5~10)
          strength:     变化幅度 (0=完全不改变原图, 1=完全忽略原图重绘)
          num_inference_steps: 去噪步数 (LCM=4, SD-Turbo=2)
          negative_prompt: 负面引导
          seed:         随机种子 (None=随机)

        Returns:
          PIL.Image — 预测的下一帧
        """
        if not self._loaded:
            ok = self.download_and_load()
            if not ok:
                return None

        with self._lock:
            gs = guidance_scale if guidance_scale is not None else self.config.default_guidance_scale
            steps = num_inference_steps or self.config.num_inference_steps

            pil_img = self._to_pil(image)
            if pil_img is None:
                return None

            pil_img = pil_img.resize(
                (self.config.image_size, self.config.image_size),
            )

            generator = None
            if seed is not None:
                try:
                    import torch
                    generator = torch.Generator(device=self._device).manual_seed(seed)
                except Exception as e:
                    logger.debug("predict_frame 操作失败: %s", e)

            t0 = time.perf_counter()

            try:
                result = self._pipe(
                    image=pil_img,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    guidance_scale=gs,
                    strength=strength,
                    num_inference_steps=steps,
                    generator=generator,
                )
                output = result.images[0]
            except Exception as e:
                logger.error("扩散推理失败: %s", e)
                return None

            elapsed = (time.perf_counter() - t0) * 1000
            self._stats["generations"] += 1
            self._stats["total_inference_ms"] += elapsed

            logger.info(
                "frame_predict: steps=%d strength=%.2f gs=%.1f → %.0fms",
                steps, strength, gs, elapsed,
            )
            return output

    def predict_frame_with_flow(
        self,
        image: Any,
        flow_field_u: np.ndarray,
        flow_field_v: np.ndarray,
        prompt: str = "",
        strength: float = 0.35,
        guidance_scale: Optional[float] = None,
    ) -> Optional[Any]:
        """
        光流引导帧预测 — 用光流场 warp 源帧后再扩散细化

        流程:
          1. 光流 warp:   warped = warp(previous_frame, flow_u, flow_v)
          2. 扩散细化:    output = sd_img2img(warped, prompt, strength=0.2)

        这结合了光流的运动准确性 + 扩散的纹理补全能力。
        """
        try:
            import cv2
        except ImportError:
            return self.predict_frame(image, prompt, guidance_scale, strength)

        pil_img = self._to_pil(image)
        if pil_img is None:
            return None

        _h, _w = pil_img.height, pil_img.width
        pil_img = pil_img.resize(
            (self.config.image_size, self.config.image_size),
        )
        base = np.array(pil_img, dtype=np.float32) / 255.0

        fh, fw = flow_field_u.shape[:2]
        if (fh, fw) != (base.shape[0], base.shape[1]):
            import cv2
            flow_u_r = cv2.resize(flow_field_u, (base.shape[1], base.shape[0]))
            flow_v_r = cv2.resize(flow_field_v, (base.shape[1], base.shape[0]))
        else:
            flow_u_r, flow_v_r = flow_field_u, flow_field_v

        yy, xx = np.mgrid[0:base.shape[0], 0:base.shape[1]]
        map_x = (xx + flow_u_r).astype(np.float32)
        map_y = (yy + flow_v_r).astype(np.float32)

        warped = np.zeros_like(base)
        for c in range(min(base.shape[2], 3)):
            warped[:, :, c] = cv2.remap(
                base[:, :, c], map_x, map_y,
                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )

        from PIL import Image
        warped_pil = Image.fromarray((np.clip(warped, 0, 1) * 255).astype(np.uint8))
        warped_pil = warped_pil.resize(
            (self.config.image_size, self.config.image_size),
        )

        return self.predict_frame(
            warped_pil, prompt=prompt,
            guidance_scale=guidance_scale,
            strength=min(strength * 0.6, 0.25),
        )

    def predict_frame_oscillator_enhanced(
        self,
        image: Any,
        prompt: str = "",
        guidance_scale: Optional[float] = None,
        strength: float = 0.35,
        num_inference_steps: Optional[int] = None,
        negative_prompt: str = "",
        seed: Optional[int] = None,
        oscillator_refinement: bool = True,
        flow_field_u: Optional[np.ndarray] = None,
        flow_field_v: Optional[np.ndarray] = None,
    ) -> Optional[Any]:
        """
        振子增强的帧预测 — 扩散生成 + 振子动力学精化

        核心优势:
          1. 减少扩散步数 (用振子精化替代部分扩散步)
          2. 提升细节保留 (振子相位同步保护边缘纹理)
          3. 光流引导 (视频帧间一致性更好)

        工作流程:
          1. 扩散少步数生成 (如 2-4 步替代 4-8 步)
          2. 振子场编码 (振幅+相位)
          3. Kuramoto 相位演化 (精化细节)
          4. 振子场解码 (输出最终图像)

        Args:
          image:        前一帧
          prompt:       条件文本
          guidance_scale: 条件跟随强度
          strength:     变化幅度
          num_inference_steps: 扩散步数 (振子模式下建议减半)
          oscillator_refinement: 是否启用振子精化
          flow_field_u/v: 光流场 (视频模式下使用)

        Returns:
          PIL.Image — 振子增强的预测帧
        """
        if not oscillator_refinement:
            return self.predict_frame(
                image, prompt, guidance_scale, strength,
                num_inference_steps, negative_prompt, seed
            )

        # 1. 减少扩散步数 (振子可以补偿质量损失)
        reduced_steps = num_inference_steps or self.config.num_inference_steps
        reduced_steps = max(1, reduced_steps // 2)  # 减半步数

        # 2. 执行扩散生成 (少步数)
        base_result = self.predict_frame(
            image, prompt, guidance_scale, strength,
            reduced_steps, negative_prompt, seed
        )

        if base_result is None:
            return None

        # 3. 振子精化 (后处理增强)
        try:
            from .local.diffusion.local_diffusion_engine import OscillatorDenoiser
            from PIL import Image

            base_np = np.array(base_result, dtype=np.float32) / 255.0

            osc_denoiser = OscillatorDenoiser(
                mode="flow_guided" if (flow_field_u is not None) else "amplitude_adapt",
                coupling_strength=0.5,
                evolution_steps=4,
                flow_influence=0.2,
            )

            if flow_field_u is not None and flow_field_v is not None:
                osc_denoiser.set_flow_condition(flow_field_u, flow_field_v)

            # 用振子去噪器精化 (t=0 表示低噪声水平的精化)
            from .local.diffusion.local_diffusion_engine import NoiseSchedule
            schedule = NoiseSchedule.fast(steps=20)

            refined = osc_denoiser.predict_x0(base_np, 2, schedule)

            # 混合: 保留原始的大部分，振子提供细节增强
            enhanced = 0.7 * base_np + 0.3 * refined
            enhanced = np.clip(enhanced, 0.0, 1.0)

            return Image.fromarray((enhanced * 255).astype(np.uint8))

        except ImportError:
            return base_result

    def generate(
        self,
        prompt: str = "",
        condition_image: Optional[Any] = None,
        guidance_scale: Optional[float] = None,
        strength: float = 0.6,
        num_inference_steps: Optional[int] = None,
        negative_prompt: str = "",
        width: Optional[int] = None,
        height: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Optional[Any]:
        return self.predict_frame(
            image=condition_image,
            prompt=prompt,
            guidance_scale=guidance_scale,
            strength=strength,
            num_inference_steps=num_inference_steps,
            negative_prompt=negative_prompt,
            seed=seed,
        )

    # ── 工具 ──

    @staticmethod
    def _to_pil(image: Any):
        if image is None:
            return None
        try:
            from PIL import Image
        except ImportError:
            return None

        if isinstance(image, Image.Image):
            return image
        if isinstance(image, np.ndarray):
            if image.dtype == np.float32 or image.dtype == np.float64:
                image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
            if image.ndim == 3 and image.shape[2] >= 3:
                return Image.fromarray(image[:, :, :3])
            return Image.fromarray(image)
        if isinstance(image, (str, Path)):
            return Image.open(str(image))
        return None

    # ── 状态 ──

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def pipe(self) -> Any:
        return self._pipe

    def unload(self):
        with self._lock:
            if self._pipe is not None:
                del self._pipe
                self._pipe = None
            self._loaded = False
            import gc
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception as e:
                logger.debug("unload 操作失败: %s", e)

    def get_statistics(self) -> Dict[str, Any]:
        avg_ms = (
            self._stats["total_inference_ms"] / self._stats["generations"]
            if self._stats["generations"] > 0 else 0.0
        )
        return {
            "model_type": self.model_type.value,
            "model_id": self.config.model_id,
            "description": self.config.description,
            "loaded": self._loaded,
            "device": self._device,
            "generations": self._stats["generations"],
            "avg_inference_ms": round(avg_ms, 1),
            "estimated_download_gb": self.config.estimated_download_gb,
            "download_status": self._stats["download_status"],
            "cache_dir": DIFFUSION_CACHE,
        }


# ═══ 一键入口 ═══

def create_diffusion_bridge(
    model_type: str = "lcm_lora",
) -> DiffusionModelBridge:
    mt = DiffusionModelType(model_type)
    return DiffusionModelBridge(model_type=mt)


def list_available_models() -> List[Dict[str, Any]]:
    return [
        {
            "type": k.value,
            "id": v.model_id,
            "description": v.description,
            "steps": v.num_inference_steps,
            "download_gb": v.estimated_download_gb,
        }
        for k, v in MODEL_REGISTRY.items()
    ]


def demo_diffusion_info():
    print("=" * 60)
    print("扩散模型桥接器 — 可用开源模型")
    print("=" * 60)

    deps_ok = {
        "diffusers": False, "torch": False, "transformers": False, "PIL": False,
    }
    for lib in list(deps_ok.keys()):
        try:
            __import__(lib.lower())
            deps_ok[lib] = True
        except ImportError as e:
            logger.debug("demo_diffusion_info 操作失败: %s", e)

    print()
    print("[依赖]")
    for lib, ok in deps_ok.items():
        print(f"  {lib:15s} {'✅' if ok else '❌ (pip install {lib.lower()})'}")

    print()
    print("[可用模型]")
    for model in list_available_models():
        print(f"  [{model['type']:12s}] {model['id']:50s}")
        print(f"    {model['description']}")
        print(f"    steps={model['steps']}, download={model['download_gb']}GB")
        print()

    print("[快速开始]")
    print('  bridge = DiffusionModelBridge(model_type="lcm_lora")')
    print('  bridge.check_dependencies()')
    print('  bridge.download_and_load()        # 首次约4.2GB, 3~10分钟')
    print('  frame2 = bridge.predict_frame(frame1, "a red apple")')
    print()

    print("[下载来源] HuggingFace Hub (https://huggingface.co)")
    print("  LCM-LoRA: huggingface.co/latent-consistency/lcm-lora-sdv1-5")
    print("  SD-Turbo: huggingface.co/stabilityai/sd-turbo")
    print("  SSD-1B:   huggingface.co/segmind/SSD-1B")
    print("=" * 60)


__all__ = [
    "DiffusionModelType", "DiffusionModelConfig",
    "DiffusionModelBridge", "MODEL_REGISTRY",
    "create_diffusion_bridge", "list_available_models",
    "demo_diffusion_info",
]
