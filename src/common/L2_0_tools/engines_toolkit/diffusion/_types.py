# -*- coding: utf-8 -*-
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum


class DiffusionModelType(Enum):
    LCM_LORA = "lcm_lora"
    SD_TURBO = "sd_turbo"
    SSD_1B = "ssd_1b"
    BK_SDM_SMALL = "bk_sdm_small"


class DownloadSource(Enum):
    HUGGINGFACE = "huggingface"
    MODELSCOPE = "modelscope"
    HF_MIRROR = "hf_mirror"


@dataclass
class DiffusionModelConfig:
    model_id: str
    base_model_id: str
    lora_id: str
    description: str
    num_inference_steps: int
    default_guidance_scale: float
    image_size: int
    estimated_download_gb: float
