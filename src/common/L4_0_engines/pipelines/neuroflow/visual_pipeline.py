"""NeuroVisualPipeline: NeuroFlow 训练与推断编排器

将 NeuroVAE + XFM + VisionEncoder + DiffusionDecoder 组合为端到端管道

训练流程:
  1. VisionEncoder(image) → z_vis (视觉潜在)
  2. NeuroVAE.encode(fMRI) → z_neuro (神经潜在, 含采样)
  3. XFM.compute_flow_loss(z_vis, z_neuro) → 流匹配损失
  4. NeuroVAE.compute_loss(fMRI, z_vis) → VAE重建+KL+视觉对齐

推断流程:
  编码: image → VisionEncoder → z_vis → XFM.encode(z_vis) → z_neuro → NeuroVAE.decode → 合成fMRI
  解码: fMRI → NeuroVAE.encode → z_neuro → XFM.decode(z_neuro) → z_vis → DiffusionDecoder → 合成图像
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, Any, Tuple
import logging
_logger = logging.getLogger(__name__)


try:
    from common.L2_0_tools.hardware.device_role import resolve_device_default
except Exception as e:  # pragma: no cover — L8
    _logger.warning("visual_pipeline 执行失败: %s", e)
    def resolve_device_default(explicit, role_path, default="cpu"):  # type: ignore
        return explicit if explicit is not None else default


class NeuroVisualPipeline(nn.Module):
    def __init__(self, neuro_vae, xfm, vision_encoder=None, diffusion_decoder=None):
        super().__init__()
        self.neuro_vae = neuro_vae
        self.xfm = xfm
        self.vision_encoder = vision_encoder
        self.diffusion_decoder = diffusion_decoder
        self._device = resolve_device_default(None, "inference.neuro_visual")

    def to(self, device):
        self._device = device
        self.neuro_vae.to(device)
        self.xfm.to(device)
        if self.vision_encoder is not None:
            try: self.vision_encoder.to(device)
            except Exception as e:
                _logger.warning("to 执行失败: %s", e)
        if self.diffusion_decoder is not None:
            try: self.diffusion_decoder.to(device)
            except Exception as e:
                _logger.warning("to 执行失败: %s", e)
        return self

    def train(self, mode: bool = True):
        self.neuro_vae.train(mode)
        self.xfm.train(mode)
        return self

    def eval(self):
        self.neuro_vae.eval()
        self.xfm.eval()
        return self

    def encode_vision(self, image: torch.Tensor) -> Optional[torch.Tensor]:
        if self.vision_encoder is not None:
            with torch.no_grad():
                return self.vision_encoder.encode_visual(image)
        return image

    def train_step(self, fmri: torch.Tensor, image: Optional[torch.Tensor] = None):
        z_vis = self.encode_vision(image) if image is not None else None

        nvae_out = self.neuro_vae.compute_loss(fmri, visual_gt=z_vis)
        nvae_loss = nvae_out[0]
        z_vis = z_vis if z_vis is not None else nvae_out[1]["z"]
        z_neuro = nvae_out[1]["z"]

        flow_loss = self.xfm.compute_flow_loss(z_vis, z_neuro)

        total_loss = nvae_loss + 1.0 * flow_loss

        return total_loss, {
            "nvae_loss": float(nvae_loss.item()),
            "flow_loss": float(flow_loss.item()),
            "total_loss": float(total_loss.item()),
            "nvae_stats": nvae_out[1],
            "z_vis": z_vis,
            "z_neuro": z_neuro,
        }

    def encode_fmri_to_visual(self, fmri: torch.Tensor, steps: int = 50) -> torch.Tensor:
        mu, _, _ = self.neuro_vae.encode(fmri)
        z_vis = self.xfm.decode(mu, steps=steps)
        return z_vis

    def decode_visual_to_fmri(self, image: torch.Tensor, steps: int = 50) -> torch.Tensor:
        z_vis = self.encode_vision(image)
        z_neuro = self.xfm.encode(z_vis, steps=steps)
        fmri_pred = self.neuro_vae.decode(z_neuro)
        return fmri_pred

    def generate_image_from_fmri(self, fmri: torch.Tensor, steps: int = 50) -> Optional[np.ndarray]:
        z_vis = self.encode_fmri_to_visual(fmri, steps=steps)
        if self.diffusion_decoder is not None:
            with torch.no_grad():
                return self.diffusion_decoder.generate(z_vis)
        return None

    def get_parameters(self):
        return list(self.neuro_vae.parameters()) + list(self.xfm.parameters())

    def save_checkpoint(self, path: str):
        torch.save({
            "neuro_vae": self.neuro_vae.state_dict(),
            "xfm": self.xfm.state_dict(),
        }, path)

    def load_checkpoint(self, path: str) -> bool:
        try:
            ckpt = torch.load(path, map_location=self._device, weights_only=True)
            self.neuro_vae.load_state_dict(ckpt["neuro_vae"])
            self.xfm.load_state_dict(ckpt["xfm"])
            return True
        except Exception as e:
            _logger.error("load_checkpoint 执行失败: %s", e)
            return False
