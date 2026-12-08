# -*- coding: utf-8 -*-
"""补丁 P82 — 视频渲染器：文本 → 字形动画帧序列（视频模态配对源）

用户指令（2026-08-11）：补强视频理解生产接线 + 验证视频理解。

核心洞察（延续 P80/P81）：与 SAPI5（音频）/字体渲染（字形）同构——
**文本可以确定性渲染成"字形动画帧序列"**（逐字符渐进：第 k 帧显示前 k 字符，
模拟书写过程）。这给了"文字→视频"的确定性映射，视频→文字=反向理解。

本模块（VideoRenderer，BaseSingleton）：
  render_frames(text) → (N, 64) 帧序列（N=字符数；每帧 8×8 字形网格亮度）
  - 复用 GlyphRenderer 渲染逻辑（不重造）
  - 缓存（同一文本帧序列复用）；L8：字形渲染器不可用 → ok=False

硬约束：L12 零网络（本地渲染）/ L10 配对全自产 / 复用不重造。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import numpy as np

from common.L3_0_base.base.singleton.singleton import BaseSingleton

_logger = logging.getLogger("VideoRenderer")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    _logger.warning("video_renderer 执行失败: %s", e)
    yaml = None


# [P327] 模态对齐配置默认路径（已迁入 cognitive/ 子目录）
_DEFAULT_CONFIG_PATH = os.path.join(
    os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4))),
    "configs", "cognitive", "modality_align.yaml",
)
# P327: 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (
        get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("modality_align", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    _logger.debug("video_renderer 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        path = _CONFIG_PATH
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            video = ((data.get("modality_align") or {}).get("modalities")
                     or {}).get("video") or {}
            return video if isinstance(video, dict) else {}
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("视频渲染配置加载失败(用缺省): %s", e)
    return {}


class VideoRenderer(BaseSingleton):
    """文本 → 字形动画帧序列（逐字符渐进渲染 → 帧序列特征）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.max_frames = int(cfg.get("max_frames", 8))
        self._cache: Dict[str, np.ndarray] = {}
        self._stats: Dict[str, int] = {"render": 0, "hit": 0, "degraded": 0}
        try:
            from common.L4_0_engines.cognitive.glyph_renderer import GlyphRenderer
            self._glyph = GlyphRenderer.get_instance()
            if not self._glyph.ok:
                self.failed_reason = "字形渲染器不可用（字体/PIL 缺失）"
                _logger.warning("视频渲染器不可用: %s", self.failed_reason)
                return
            self.ok = True
            _logger.info("视频渲染器激活: 字形动画帧序列（复用 GlyphRenderer）")
        except Exception as e:  # noqa: BLE001 — L8 降级
            self.failed_reason = f"{type(e).__name__}: {e}"
            _logger.warning("视频渲染器不可用: %s", self.failed_reason)

    # ── 主接口：文本 → (N, 64) 字形动画帧序列 ──

    def render_frames(self, text: str) -> Optional[np.ndarray]:
        """文本 → 帧序列（N,64）；第 k 帧 = 前 k 字符的字形（书写渐进）。

        L8：未激活/空文本/任一帧渲染失败 → None。
        """
        if not self.ok or not text:
            return None
        key = str(text)[:self.max_frames]
        if not key:
            return None
        if key in self._cache:
            self._stats["hit"] += 1
            return self._cache[key]
        self._stats["render"] += 1
        try:
            frames = []
            for i in range(1, len(key) + 1):
                feat = self._glyph.render(key[:i])   # 逐字符前缀字形（缓存命中快）
                if feat is None:
                    return None
                frames.append(feat)
            arr = np.stack(frames, axis=0).astype(np.float32)  # (N,64)
            self._cache[key] = arr
            return arr
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._stats["degraded"] += 1
            _logger.debug("视频帧序列渲染失败: %s", str(e)[:80])
            return None

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "VideoRenderer (P82 字形动画帧序列)",
            "ok": self.ok,
            "active": self.ok,
            "max_frames": self.max_frames,
            "cache_size": len(self._cache),
            "stats": dict(self._stats),
            "detail": ("文本→字形动画帧序列→(N,64) 视频配对源"
                       if self.ok else f"不可用: {self.failed_reason}"),
        }


__all__ = ["VideoRenderer"]
