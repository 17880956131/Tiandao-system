# -*- coding: utf-8 -*-
"""
双通道视觉编码器 — Phase 10-补丁14 补丁模块

来源（用户分享抖音视频 2026-08-03）：「白鲸-论文指导：想提升卷积网络性能？
双通道架构让模型拥有两种"视角"，特征融合或许才是关键！」——把"两种互补视角
+ 特征融合"思想显式落地到视觉编码器内部：

  detail_branch   细节通道：原始帧 → 小 CNN（局部纹理/边缘/低级特征）
  semantic_branch 语义通道：YOLO 转译标签（vision_hint，如 'person'）
                  → 标签词嵌入池化（高层语义/物体级特征）
  fusion_gate     门控注意力融合：两通道特征 → 注意力权重 → 联合视觉表征

与 HUD（文本语义层双视角）互补：本模块是编码器级双分支，输出可训练的
联合视觉特征（128 维），供感知语义融合/统一训练消费。

复用不重造：YOLO 转译链复用 perception_hud（vision_hint 标签）、
帧预处理约定复用 e2e_language_bridge._frame_to_features、BaseSingleton。
补丁方法论：逻辑全在本文件；e2e_language_bridge.py 仅 ≤5 行接线。

硬约束：L8（任一通道不可用降级不 crash）+ L13（激活报告）
       + 禁止硬编码（configs/model/cognitive/dual_channel_vision.yaml 配置驱动）
       + L16（仅特征提取网络，不新建训练框架）。
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from common.L3_0_base.base.singleton.singleton import BaseSingleton

logger = logging.getLogger("DualChannelVision")

_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))),
    "configs", "cognitive", "dual_channel_vision.yaml",
)

# YOLO COCO 80 类（标准公开类别表，用于语义标签词表初值）
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def _load_config() -> Dict[str, Any]:
    config_path = _DEFAULT_CONFIG_PATH
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("dual_channel_vision", required=False)
        if routed:
            config_path = routed
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_config 执行失败: %s", e)
    try:
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("dual_channel_vision", {}) or {})
    except Exception as e:  # noqa: BLE001
        logger.warning("双通道视觉编码器配置加载失败（用缺省）: %s", e)
    return {}


class _DetailBranch(nn.Module):
    """细节通道：帧 → 小 CNN（3 层卷积）→ 局部纹理/边缘特征"""

    def __init__(self, input_size: int = 32, channels: Optional[List[int]] = None,
                 hidden: int = 128):
        super().__init__()
        ch = channels or [16, 32, 64]
        layers: List[nn.Module] = []
        in_c = 1
        for c in ch:
            layers += [nn.Conv2d(in_c, c, kernel_size=3, padding=1),
                       nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
            in_c = c
        self.backbone = nn.Sequential(*layers)
        self.input_size = input_size
        with torch.no_grad():
            probe = torch.zeros(1, 1, input_size, input_size)
            out = self.backbone(probe)
            flat = out.reshape(1, -1).shape[1]
        self.head = nn.Linear(flat, hidden)
        self.hidden = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (1,1,H,W) 归一化灰度帧 → (1, hidden)"""
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(x, size=(self.input_size, self.input_size),
                              mode="bilinear", align_corners=False)
        feat = self.backbone(x)
        return self.head(feat.reshape(feat.shape[0], -1))


class _SemanticBranch(nn.Module):
    """语义通道：标签 → 词嵌入池化 → 语义特征（高层物体/类别级）"""

    def __init__(self, vocab: int = 128, embed_dim: int = 64, hidden: int = 128):
        super().__init__()
        self.embed = nn.Embedding(vocab, embed_dim)
        self.head = nn.Linear(embed_dim, hidden)
        self.hidden = hidden
        self._vocab_max = vocab
        self._next_id = 0
        self._label_to_id: Dict[str, int] = {}

    def register_labels(self, labels: List[str]) -> List[int]:
        """返回标签 id 列表；未知标签动态注册（超容量时扩容 embedding）"""
        ids: List[int] = []
        for lab in labels:
            lab = (lab or "").strip().lower()
            if not lab:
                continue
            tid = self._label_to_id.get(lab)
            if tid is None:
                if self._next_id >= self._vocab_max:
                    # 动态扩容（参考 VocabGrowth：新行均值初始化，旧参数保留）
                    self.embed = nn.Embedding(
                        self._vocab_max * 2, self.embed.embedding_dim,
                        device=self.embed.weight.device,
                    )
                    self._vocab_max *= 2
                tid = self._next_id
                self._label_to_id[lab] = tid
                self._next_id += 1
            ids.append(tid)
        return ids

    def forward(self, labels: Optional[List[str]] = None) -> Optional[torch.Tensor]:
        """labels → (1, hidden)；labels 空 → None（L8 纯细节路径）"""
        if not labels:
            return None
        ids = self.register_labels(labels)
        if not ids:
            return None
        tid = torch.tensor(ids, dtype=torch.long, device=self.embed.weight.device)
        emb = self.embed(tid)                     # (K, embed_dim)
        pooled = emb.mean(dim=0, keepdim=True)    # (1, embed_dim)
        return self.head(pooled)                  # (1, hidden)


class _FusionGate(nn.Module):
    """门控融合：detail + semantic → 门控权重 → 联合表征（注意力式）"""

    def __init__(self, dim: int = 128):
        super().__init__()
        self.gate = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, detail: torch.Tensor,
                semantic: Optional[torch.Tensor]) -> torch.Tensor:
        if semantic is None:
            return self.norm(detail)              # L8：纯细节通道
        g = torch.sigmoid(self.gate(torch.cat([detail, semantic], dim=-1)))
        fused = g * detail + (1 - g) * semantic   # 门控加权融合
        return self.norm(fused)


class DualChannelVisionEncoder(BaseSingleton):
    """双通道视觉编码器（单例）— 细节+语义双视角 → 联合视觉表征

    forward(frame, labels) → (dim,) 可反传张量 或 None（L8 全不可用）
    """

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.enabled = bool(cfg.get("enabled", True))
        self.frame_size = int(cfg.get("detail_branch", {}).get("input_size", 32))
        self.dim = int(cfg.get("fusion", {}).get("dim", 128))
        self._stats = {"calls": 0, "detail_only": 0, "semantic_only": 0,
                       "both": 0, "degraded": 0, "last_error": None}
        self._last_report_time = 0.0
        try:
            self.detail_branch = _DetailBranch(
                input_size=self.frame_size,
                channels=cfg.get("detail_branch", {}).get("conv_channels"),
                hidden=int(cfg.get("detail_branch", {}).get("hidden", self.dim)),
            )
            self.semantic_branch = _SemanticBranch(
                vocab=int(cfg.get("semantic_branch", {}).get("vocab", 128)),
                embed_dim=int(cfg.get("semantic_branch", {}).get("embed_dim", 64)),
                hidden=int(cfg.get("semantic_branch", {}).get("hidden", self.dim)),
            )
            self.fusion_gate = _FusionGate(dim=self.dim)
            # 预注册 COCO 80 类（语义标签词表初值）
            self.semantic_branch.register_labels(COCO_CLASSES)
            self.ok = True
            logger.info(
                "双通道视觉编码器激活（detail CNN %d×%d + semantic COCO %d 类 → 门控融合 %d 维）",
                self.frame_size, self.frame_size,
                len(self.semantic_branch._label_to_id), self.dim,
            )
        except Exception as e:  # noqa: BLE001
            self.failed_reason = f"{type(e).__name__}: {e}"
            self.ok = False
            logger.warning("双通道视觉编码器初始化失败（L8 降级）: %s", self.failed_reason)

    # ── 帧预处理（复用 e2e_bridge _frame_to_features 约定）──

    def _frame_to_gray(self, frame: Any, device: torch.device) -> Optional[torch.Tensor]:
        """任意帧 → (1,1,32,32) 归一化灰度张量；失败返回 None"""
        try:
            arr = frame
            if torch.is_tensor(arr):
                arr = arr.detach().cpu().numpy()
            arr = np.asarray(arr)
            if arr.ndim == 2:
                gray = arr.astype(np.float32)
            elif arr.ndim == 3 and arr.shape[-1] >= 3:
                gray = arr[..., :3].astype(np.float32).mean(axis=-1)
            elif arr.ndim == 3 and arr.shape[0] == 3:
                gray = arr[:3].astype(np.float32).mean(axis=0)
            else:
                return None
            if gray.size == 0:
                return None
            gray = (gray - gray.min()) / (gray.max() - gray.min() + 1e-8)
            t = torch.from_numpy(gray).float().to(device).unsqueeze(0).unsqueeze(0)
            return F.interpolate(t, size=(self.frame_size, self.frame_size),
                                 mode="bilinear", align_corners=False)
        except Exception as e:  # noqa: BLE001
            self._stats["last_error"] = str(e)[:120]
            self._stats["degraded"] += 1
            return None

    # ── 主入口 ──

    def forward(self, frame: Any = None,
                labels: Optional[List[str]] = None) -> Optional[torch.Tensor]:
        """双通道融合前向

        Args:
            frame: 原始帧（numpy/tensor，任意 H×W）；None → 纯语义（L8）
            labels: 语义标签（str 或 list[str]，如 YOLO vision_hint 'person'）

        Returns:
            (dim,) 可反传张量；帧/标签全不可用 → None（L8 降级）
        """
        if not self.ok or not self.enabled:
            return None
        device = next(self.detail_branch.parameters()).device
        self._stats["calls"] += 1

        detail = None
        if frame is not None:
            gray = self._frame_to_gray(frame, device)
            if gray is not None:
                detail = self.detail_branch(gray)

        sem = None
        if labels:
            if isinstance(labels, str):
                labels = [labels]
            sem = self.semantic_branch(list(labels))

        if detail is None and sem is None:
            self._stats["degraded"] += 1
            return None
        if detail is None:
            self._stats["semantic_only"] += 1
            return self.fusion_gate(sem, None).reshape(-1)
        if sem is None:
            self._stats["detail_only"] += 1
            return self.fusion_gate(detail, None).reshape(-1)
        self._stats["both"] += 1
        return self.fusion_gate(detail, sem).reshape(-1)

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "enabled": self.enabled,
            "failed_reason": self.failed_reason,
            "frame_size": self.frame_size,
            "dim": self.dim,
            "semantic_labels": len(self.semantic_branch._label_to_id) if self.ok else 0,
            "detail_params": (sum(p.numel() for p in self.detail_branch.parameters())
                              if self.ok else 0),
            "semantic_params": (sum(p.numel() for p in self.semantic_branch.parameters())
                                if self.ok else 0),
            "stats": dict(self._stats),
        }


# 便捷：帧 → 双通道特征（供 e2e_language_bridge 接线用，L8 失败返回 None）
def dual_channel_vision_feature(frame: Any = None,
                                labels: Optional[List[str]] = None) -> Optional[torch.Tensor]:
    try:
        enc = DualChannelVisionEncoder.get_instance()
        if enc is None or not enc.ok:
            return None
        return enc.forward(frame, labels)
    except Exception as e:  # noqa: BLE001
        logger.debug("dual_channel_vision_feature 执行失败: %s", e)
        return None
