# -*- coding: utf-8 -*-
"""补丁 P81 — 字形渲染器：文本 → 字形图片 → 64 维字形特征（视觉模态配对源）

用户诉求（2026-08-11）：让全脑模型"生成文字图片/字形图片"，并做
视觉↔音频↔文字三模态反向对齐。

核心洞察：与 SAPI5 之于音频同构——**系统自有用中文字体渲染文本的能力**。
同一文本每次渲染同一字形（确定性）→ 天然"文字↔字形图片"配对真值，零第三方。

本模块（GlyphRenderer，BaseSingleton）：
  render(text) → (64,) 字形特征
    1) PIL + Windows 系统中文字体渲染文本 → (size,size) 灰度字形图
    2) 8×8 网格平均亮度降维 → 64 维（对齐感知编码器 PERCEPT_FEATURE_LIMIT=64，
       避免 ravel 截断丢失字形信息）
  L8：无 PIL/无中文字体 → ok=False（调用方降级，不 crash）。
  缓存：同一文本渲染一次后复用（与 SAPI5 缓存同构）。
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np

from common.L3_0_base.base.singleton.singleton import BaseSingleton

_logger = logging.getLogger("GlyphRenderer")

try:
    import yaml  # 配置驱动（L8：缺 yaml 用缺省）
except Exception as e:  # noqa: BLE001
    _logger.warning("glyph_renderer 执行失败: %s", e)
    yaml = None

_GRID = 8  # 8×8 网格 = 64 维特征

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
    _logger.debug("glyph_renderer 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    try:
        path = _CONFIG_PATH
        if os.path.exists(path) and yaml is not None:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            glyph = ((data.get("modality_align") or {}).get("modalities")
                     or {}).get("glyph") or {}
            return glyph if isinstance(glyph, dict) else {}
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("字形渲染配置加载失败(用缺省): %s", e)
    return {}


def _find_font(candidate: Optional[str] = None) -> Optional[str]:
    """查找系统中文字体（配置优先 → Windows 常见中文字体；L8：无 → None）"""
    cands: List[str] = []
    if candidate:
        cands.append(candidate)
    cands += [
        r"C:\Windows\Fonts\msyh.ttc",    # 微软雅黑
        r"C:\Windows\Fonts\msyh.ttf",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simsun.ttc",  # 宋体
        r"C:\Windows\Fonts\simhei.ttf",  # 黑体
        r"C:\Windows\Fonts\Deng.ttf",    # 等线
        r"C:\Windows\Fonts\Dengb.ttf",
    ]
    for p in cands:
        if p and os.path.exists(p):
            return p
    return None


class GlyphRenderer(BaseSingleton):
    """文本 → 字形特征（PIL+系统中文字体渲染 → 8×8 网格亮度 64 维）"""

    def _on_init(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config if config is not None else _load_config()
        self.ok = False
        self.failed_reason: Optional[str] = None
        self.size = int(cfg.get("size", 64))
        self.font_size = int(cfg.get("font_size", 40))
        self._cache: Dict[str, np.ndarray] = {}
        self._stats: Dict[str, int] = {"render": 0, "hit": 0, "degraded": 0}
        try:
            from PIL import Image, ImageDraw, ImageFont
            self._Image = Image
            self._ImageDraw = ImageDraw
            self._ImageFont = ImageFont
            self._font_path = _find_font(str(cfg.get("font")) if cfg.get("font") else None)
            if not self._font_path:
                self.failed_reason = "系统中文字体未找到"
                _logger.warning("字形渲染器不可用（无中文字体）")
                return
            self._font = ImageFont.truetype(self._font_path, self.font_size)
            self.ok = True
            _logger.info("字形渲染器激活: 字体=%s size=%d → %d 维特征",
                         os.path.basename(self._font_path), self.size, _GRID * _GRID)
        except Exception as e:  # noqa: BLE001 — L8 降级
            self.failed_reason = f"{type(e).__name__}: {e}"
            _logger.warning("字形渲染器不可用: %s", self.failed_reason)

    # ── 主接口：文本 → 64 维字形特征 ──

    def render(self, text: str) -> Optional[np.ndarray]:
        """文本 → (64,) 字形特征（0-1 亮度；缓存命中直接返回）。

        L8：未激活/空文本/渲染失败 → None（调用方降级跳过）。
        """
        if not self.ok or not text:
            return None
        key = str(text)[:40]
        if key in self._cache:
            self._stats["hit"] += 1
            return self._cache[key]
        self._stats["render"] += 1
        try:
            img = self._Image.new("L", (self.size, self.size), color=255)
            d = self._ImageDraw.Draw(img)
            font = self._font
            # 多字符自适应缩小字号，保证完整绘制
            bbox = d.textbbox((0, 0), key, font=font)
            tw = max(1, bbox[2] - bbox[0])
            th = max(1, bbox[3] - bbox[1])
            scale = min(1.0, (self.size * 0.9) / tw, (self.size * 0.9) / th)
            if scale < 1.0:
                font = self._ImageFont.truetype(
                    self._font_path, max(8, int(self.font_size * scale)))
                bbox = d.textbbox((0, 0), key, font=font)
                tw = max(1, bbox[2] - bbox[0])
                th = max(1, bbox[3] - bbox[1])
            x = (self.size - tw) // 2 - bbox[0]
            y = (self.size - th) // 2 - bbox[1]
            d.text((x, y), key, font=font, fill=0)
            arr = np.asarray(img, dtype=np.float32)  # (size,size) 灰度
            # 8×8 网格平均亮度 → 64 维（对齐感知编码器，防 ravel 截断丢字形）
            if self.size % _GRID == 0:
                cell = self.size // _GRID
                grid = arr.reshape(_GRID, cell, _GRID, cell).mean(axis=(1, 3))
            else:
                grid = np.zeros((_GRID, _GRID), dtype=np.float32)
                for i in range(_GRID):
                    for j in range(_GRID):
                        yi = slice(i * self.size // _GRID,
                                   (i + 1) * self.size // _GRID)
                        xj = slice(j * self.size // _GRID,
                                   (j + 1) * self.size // _GRID)
                        grid[i, j] = arr[yi, xj].mean()
            feat = (255.0 - grid.reshape(-1)) / 255.0  # 笔画亮、背景 0 → 反转
            self._cache[key] = feat.astype(np.float32)
            return self._cache[key]
        except Exception as e:  # noqa: BLE001 — L8 降级
            self._stats["degraded"] += 1
            _logger.debug("字形渲染失败: %s", str(e)[:80])
            return None

    # ── L13 激活报告 ──

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "GlyphRenderer (P81 字形渲染器)",
            "ok": self.ok,
            "active": self.ok,
            "font": os.path.basename(self._font_path) if self.ok else None,
            "size": self.size,
            "feature_dim": _GRID * _GRID,
            "cache_size": len(self._cache),
            "stats": dict(self._stats),
            "detail": ("文本→字形→64 维特征（视觉模态配对源）"
                       if self.ok else f"不可用: {self.failed_reason}"),
        }


__all__ = ["GlyphRenderer",]
