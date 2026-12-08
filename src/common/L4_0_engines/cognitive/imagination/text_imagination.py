# -*- coding: utf-8 -*-
"""读文本脑内多模态想象桥（读文本脑内多模态想象专项 v1.0）

审计结论（G1/G2/G3）：当前模型读文本时脑内无多模态想象画面——
  - G1 文本读取路径不触发想象（generate_with_intent 全程 text→token→four_head→compact→decoder→text）；
  - G2 想象力子系统是"文本创意"（ImaginationGateway 输出 final_idea/top_candidates，TEXT）；
  - G3 生图/解码器与文本无耦合，latent 随机（ImaginationDrawingTrainer.latent = randn*0.1）。

本桥打通 [读文本语义 → 脑内场景 latent → 内部画卷 → 感知确认] 的多模态想象链路：
  读文本 text/语义 sem_vec
    → text_to_latent(sem_vec)   # 文本语义 → 场景 latent（可微投影，替代随机初始化）
    → ImageDecoder(latent)      # 脑内预想画卷 (1,3,H,W)
    → VisionEncoder(画卷)       # 感知确认（想象被感知系统认出来）→ latent'
    → MSE(latent', latent)      # grounding_loss（语义锚·主锚，可微）
    → 循环：预想被感知校准，向文本语义靠拢（非线性随机漂移 → 语义锚定）

一致性约束：
  - 模型不是 one-shot 伸图，而是"脑内预想画卷 → 感知确认 → 再调整"闭环（全脑生图双轨 v1.4 范式）。
  - 文本语义经可微投影得到 latent（语义锚前端），不再随机初始化。
  - L8 全降级、L13 报告（沿用想象力网关/世界模型网关纪律）。
  - 音频想象为接口预留（audio_bus），本专项实现视觉画卷（见方案 §四 诚实边界）。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("tiandao.text_imagination")


def _load_config() -> Dict[str, Any]:
    try:
        from common.L1_0_definitions.config.manager import get_config
        cfg = get_config("text_imagination")
        if isinstance(cfg, dict):
            return cfg.get("text_imagination", {}) or cfg
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_config 执行失败: %s", e)
    return {}


class TextImaginationBridge(BaseSingleton):
    """读文本脑内多模态想象桥（单例）：文本语义 → 场景 latent → 脑内画卷 → 感知确认

    L8：组件（decoder/encoder/投影）不可用 → 结构化空结果/0 损失，不 crash。
    可微：text_to_latent + decoder 参数并入统一优化器（grounding_loss/forward 反传）。
    """

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or _load_config()
        self.ok = bool(cfg.get("enabled", True))
        self.seed = int(cfg.get("seed", 42))
        self.latent_dim = int(cfg.get("latent_dim", 128))
        self.image_size = int(cfg.get("image_size", 64))
        self.channels = int(cfg.get("channels", 3))
        self.consistency_weight = float(cfg.get("consistency_weight", 1.0))
        self.device = str(cfg.get("device", "cpu"))
        self.audio_bus_enabled = bool(cfg.get("audio_bus_enabled", False))

        # 懒加载组件（decoder/encoder/投影）；首调 text_to_latent/imaginate 时构建
        self.decoder: Optional[nn.Module] = None
        self.encoder: Optional[nn.Module] = None
        self.text_proj: Optional[nn.Linear] = None
        self.audio_bus: Optional[Any] = None  # 音频想象预留槽（本专项未实现）
        self._components_ready = False

        # 动态推断的文本语义维度（首调 text_to_latent 时确定）
        self._sem_dim: Optional[int] = None

        # 当前活动的场景 latent（训练/感知确认锚共享，forward 设置）
        self._active_latent: Optional[torch.Tensor] = None

        # 最近一次脑内画卷（numpy，供可视化/验证读取，不进返回 dict）
        self._last_canvas: Optional[np.ndarray] = None

        self._stats: Dict[str, int] = {
            "imagine_frames": 0, "degraded": 0, "grounding_anchors": 0,
        }
        logger.info("TextImaginationBridge 激活: enabled=%s latent=%d→%d@%s",
                    self.ok, self.latent_dim, self.image_size, self.device)

    # ── 组件懒加载（L8 降级） ──

    def _ensure_components(self) -> bool:
        """懒加载 decoder/encoder；每次调用仅构建一次。失败 → 置空 + 返回 False。"""
        if self._components_ready:
            return self.decoder is not None and self.encoder is not None
        # 脑内预想解码器（torch 可训练）
        try:
            from common.L4_1_models.multimodal.image_decoder import ImageDecoder
            self.decoder = ImageDecoder(
                latent_dim=self.latent_dim, image_size=self.image_size,
                channels=self.channels)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("TextImaginationBridge: decoder 不可用(降级): %s", e)
            self.decoder = None
        # 感知确认编码器（预训练，冻结参数：梯度流经但不更新）
        try:
            from common.L4_1_models.sensory.vision_encoder import VisionEncoderL425
            enc = VisionEncoderL425(model_type="lightweight", device=self.device)
            enc.initialize()
            enc.eval()
            for p in enc.parameters():
                p.requires_grad_(False)
            if hasattr(enc, "to") and next(enc.parameters(), None) is not None:
                enc.to(self.device)
            self.encoder = enc
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("TextImaginationBridge: encoder 不可用(降级): %s", e)
            self.encoder = None
        # 音频想象预留槽（接口预留，未实现）
        if self.audio_bus_enabled:
            self.audio_bus = {"ok": False, "note": "audio_bus_reserved"}
        self._components_ready = True
        return self.decoder is not None and self.encoder is not None

    @property
    def _param_device(self) -> str:
        """统一投影/解码参数所在设备（decoder 可用时以其为准，否则配置 device）。"""
        if self.decoder is not None:
            try:
                p = next(self.decoder.parameters())
                return str(p.device)
            except StopIteration as e:
                logger.warning("_param_device 执行失败: %s", e)
        return self.device

    # ── 文本语义 → 场景 latent（可微投影） ──

    def _as_tensor(self, vec: Any) -> torch.Tensor:
        """统一转换为 float32 torch 向量/张量（numpy / torch / list）。"""
        if vec is None:
            return torch.zeros(self.latent_dim, dtype=torch.float32)
        if isinstance(vec, np.ndarray):
            return torch.from_numpy(vec).float()
        if isinstance(vec, torch.Tensor):
            return vec.float()
        return torch.tensor(vec, dtype=torch.float32)

    def text_to_latent(self, sem_vec: Any) -> torch.Tensor:
        """文本语义 → 场景 latent（可微投影，替代随机初始化）。

        懒式首调自动推断 sem_dim：首次调用时按输入维度创建 nn.Linear(sem_dim→latent_dim)。
        组件可用但投影未建且输入为空 → 零向量（L8）；不可用 → 零向量。
        """
        if not self.ok:
            return torch.zeros(self.latent_dim, dtype=torch.float32)
        vec = self._as_tensor(sem_vec)
        if vec.numel() == 0:
            return torch.zeros(self.latent_dim, dtype=torch.float32)
        if vec.dim() > 1:
            vec = vec.reshape(-1)
        if not self._components_ready:
            self._ensure_components()
        if self._sem_dim is None:
            self._sem_dim = int(vec.shape[-1])
            self.text_proj = nn.Linear(self._sem_dim, self.latent_dim)
            device = self._param_device
            if device != "cpu":
                self.text_proj.to(device)
            logger.info("TextImaginationBridge: text_proj 懒建 sem_dim=%d→latent=%d",
                        self._sem_dim, self.latent_dim)
        if self.text_proj is None:
            return torch.zeros(self.latent_dim, dtype=torch.float32)
        # 设备对齐：输入与投影参数不同设备（cuda/xpu/mps/cpu 任意组合）→ detach 迁到参数设备
        _proj_dev = self.text_proj.weight.device
        if vec.device != _proj_dev:
            vec = vec.detach().to(_proj_dev)
        return self.text_proj(vec)

    # ── 感知确认（latent → 画卷 → 编码 → latent'） ──

    def _latent_from_canvas(self, img: torch.Tensor) -> Optional[torch.Tensor]:
        """画卷 → 感知编码器 → latent'（冻结编码器，仅前向）。不可用 → None。"""
        if self.encoder is None:
            return None
        try:
            _enc_dev = next(self.encoder.parameters()).device
            if img.device != _enc_dev:
                img = img.detach().to(_enc_dev)
            return self.encoder(img)  # (1, feature_dim)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("TextImaginationBridge: 感知确认失败(降级): %s", e)
            return None

    def grounding_loss(self) -> torch.Tensor:
        """感知确认锚（语义锚·主锚）：MSE(encoder(decoder(latent)), latent)。

        约束预想可被感知系统"认出来"（想象要被感知确认）——可微，进统一训练图。
        编码器缺失 / 无活动 latent → 0 降级（不阻塞主链）。
        """
        if not self.ok or self.encoder is None or self.decoder is None:
            return torch.zeros((), dtype=torch.float32, requires_grad=True)
        if self._active_latent is None:
            return torch.zeros((), dtype=torch.float32, requires_grad=True)
        try:
            img = self.decoder(self._active_latent.unsqueeze(0))  # (1,3,H,W) 可微
            latent_recon = self._latent_from_canvas(img)
            if latent_recon is None:
                return torch.zeros((), dtype=torch.float32, requires_grad=True)
            anchor = self._active_latent.detach().unsqueeze(0)[:, : latent_recon.shape[-1]]
            if img.device != anchor.device:
                anchor = anchor.to(img.device)
            self._stats["grounding_anchors"] += 1
            return self.consistency_weight * F.mse_loss(latent_recon, anchor)
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("TextImaginationBridge: grounding_loss 降级: %s", e)
            return torch.zeros((), dtype=torch.float32, requires_grad=True)

    def get_extra_loss(self) -> torch.Tensor:
        """统一训练图扩展接口（沿 ImaginationDrawingTrainer）：感知确认锚并入同图。"""
        return self.grounding_loss()

    def forward(self, sem_vec: Any = None) -> Optional[torch.Tensor]:
        """统一训练图接口：返回脑内画卷 (1,3,H,W) 供 MSE 对齐（感知→想象耦合）。

        以文本语义经可微投影得到 latent（非随机），并缓存为活动 latent，
        使 get_extra_loss()/grounding_loss() 在同一前向中复用该 latent。
        """
        if not self.ok:
            return None
        self._ensure_components()
        if self.decoder is None:
            return None
        latent = self.text_to_latent(sem_vec)
        self._active_latent = latent
        return self.decoder(latent.unsqueeze(0))

    # ── 织入编排：文本 → latent → 画卷 → 感知确认 ──

    def imaginate(self, sem_vec: Any, text: Optional[str] = None,
                  store_canvas: bool = True) -> Dict[str, Any]:
        """编排"文本语义 → 场景 latent → 脑内画卷 → 感知确认"，返回结构化想象。

        返回 dict 保持轻量（不进大数组），画卷经 get_last_canvas() 读取。
        可微：latent+decoder 前向在无 no_grad 包裹时可反传（训练/验证用）。
        """
        if not self.ok:
            return {"ok": False, "mode": "degraded",
                    "error": "text_imagination_unavailable"}
        self._ensure_components()
        if self.decoder is None:
            return {"ok": False, "mode": "degraded", "error": "decoder_unavailable"}
        try:
            latent = self.text_to_latent(sem_vec)
            self._active_latent = latent
            img = self.decoder(latent.unsqueeze(0))  # (1,3,H,W)
            if store_canvas:
                self._last_canvas = img.detach().cpu().numpy()[0].astype(float)
            latent_recon = self._latent_from_canvas(img)
            grounding = None
            if latent_recon is not None:
                anchor = latent.detach().unsqueeze(0)[:, : latent_recon.shape[-1]]
                if img.device != anchor.device:
                    anchor = anchor.to(img.device)
                grounding = float(F.mse_loss(latent_recon, anchor).detach())
            self._stats["imagine_frames"] += 1
            return {
                "ok": True,
                "mode": "imagine",
                "marker": "text_to_canvas",
                "canvas_shape": [int(s) for s in img.shape[1:]],
                "grounding_loss": grounding,
                "text": text,
                "sem_dim": int(latent.shape[-1]),
            }
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.warning("TextImaginationBridge: imaginate 降级: %s", e)
            return {"ok": False, "mode": "degraded", "error": "imaginate_failed"}

    def maybe_imaginate(self, sem_vec: Any,
                        text: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """非阻塞读文本触发想象（L8 降级不阻塞生成）。

        用于 generate_with_intent：组件缺失/异常 → 返回 None（零回归，挂 imagination=None）。
        """
        if not self.ok or self.decoder is None:
            return None
        try:
            with torch.no_grad():
                return self.imaginate(sem_vec, text=text)
        except Exception as e:  # noqa: BLE001 — L8
            self._stats["degraded"] += 1
            logger.warning("TextImaginationBridge: maybe_imaginate 降级: %s", e)
            return None

    # ── 辅助读取 ──

    def get_last_canvas(self) -> Optional[np.ndarray]:
        """最近一次脑内画卷（numpy (3,H,W)，值域≈[-1,1]）——可视化/验证读取。"""
        return self._last_canvas

    def latents_require_grad(self) -> bool:
        """text_proj/decoder 是否可反传（验证语义落地：梯度可从 grounding 追到投影）。"""
        return bool(self.text_proj is not None and self.decoder is not None)

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "TextImaginationBridge (读文本脑内多模态想象专项 v1.0)",
            "ok": self.ok,
            "active": self.ok and self.decoder is not None,
            "decoder_ok": self.decoder is not None,
            "encoder_ok": self.encoder is not None,
            "text_proj_ok": self.text_proj is not None,
            "audio_bus": {"reserved": self.audio_bus_enabled,
                          "implemented": self.audio_bus is not None
                          and self.audio_bus.get("ok", False)},
            "latent_dims": {"sem": self._sem_dim, "latent": self.latent_dim,
                            "canvas": self.image_size},
            "stats": dict(self._stats),
            "detail": ("文本语义→场景latent→脑内画卷→感知确认闭环"
                       if self.decoder and self.encoder
                       else "组件部分不可用(降级)"),
        }


__all__ = ["TextImaginationBridge"]
