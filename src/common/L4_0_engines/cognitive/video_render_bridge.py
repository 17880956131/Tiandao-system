# -*- coding: utf-8 -*-
"""系统侧视频渲染桥（全脑视频双轨·出口 A，2026-08-22）

模型侧（魂）自持 VideoDecoder + VideoDirectorClosedLoop（出口 B，脑内预演→操控做片）；
系统侧（魄）渲染桥：全脑分镜场景 → 提示词/动作序列 → 外部视频/剪辑工具合成成品。

- 场景→提示词：结构化分镜场景（实体/关系/动作/镜头）翻译为自然语言提示词；scene.prompt 可覆盖
- provider：local_ffmpeg（本地 ffmpeg 从帧序列/动作序列合成视频）/ external_video_api（需 key）/ local_stub（降级）
- L8 降级：provider 不可用/未配置/无输入帧 → 返回 None + warning，调用方用结构化分镜文本兜底
- 配置驱动：configs/model/cognitive/video_render.yaml，默认关（enabled=false 零回归）
"""
from __future__ import annotations

import os
import time
import shutil
import subprocess
import logging
from typing import Any, Dict, List, Optional

from common.L3_0_base import BaseModule

logger = logging.getLogger("VideoRenderBridge")

try:
    import yaml
except Exception as e:  # pragma: no cover
    logger.warning("video_render_bridge 执行失败: %s", e)
    yaml = None


# 项目根目录（src/common/L4_0_engines/cognitive/video_render_bridge.py → 上溯 4 层到仓库根）
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))


def _resolve_out_dir(p: str) -> str:
    """输出目录相对路径一律锚定到项目根，避免 CWD 落在 src/ 时把渲染产物写进源码仓"""
    return p if os.path.isabs(p) else os.path.join(_PROJECT_ROOT, p)


# [P327] 默认路径锚定项目根 configs/cognitive（修复原上溯 5 层误指仓库父目录的缺陷）；
# 优先走配置路由，路由不可用时降级为默认路径（L8 自护，不崩）。
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "cognitive", "video_render.yaml")
try:
    from common.L3_0_base.config.config_router import (get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("video_render", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("video_render_bridge 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH


def _load_config() -> Dict[str, Any]:
    if yaml is None:
        return {}
    try:
        with open(_CONFIG_PATH, encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except Exception as e:
        logger.warning("_load_config 执行失败: %s", e)
        return {}


class VideoRenderBridge(BaseModule):
    """系统侧视频渲染桥——全脑分镜场景 → 提示词/动作 → 外部合成成品"""

    def __init__(self, name: str = "VideoRenderBridge", cfg: Optional[Dict[str, Any]] = None, **kwargs):
        super().__init__(name=name, **kwargs)
        self._config = cfg or _load_config().get("video_render", {})
        self.enabled = bool(self._config.get("enabled", False))
        self.provider = self._config.get("provider", "local_stub")
        self._stats: Dict[str, int] = {"render_attempts": 0, "render_ok": 0, "degraded": 0}

    # ── 场景→提示词 ──

    def scene_to_prompt(self, scene: Dict[str, Any]) -> str:
        """结构化分镜场景 → 提示词

        scene 示例:
          {"entities": ["男孩", "女孩"], "relations": [("男孩", "奔向", "女孩")],
           "attributes": {"mood": "重逢", "light": "黄昏"}, "shots": [
              {"start": 0, "end": 30, "camera": "pan", "effect": "glow"}]}
        """
        parts: List[str] = []
        attrs = scene.get("attributes") or {}
        for k, v in attrs.items():
            parts.append(f"{k}是{v}")
        rels = scene.get("relations") or []
        for r in rels:
            if len(r) == 3:
                parts.append(f"{r[0]} {r[1]} {r[2]}")
        shots = scene.get("shots") or []
        for s in shots:
            cam = s.get("camera") or ""
            eff = s.get("effect") or ""
            seg = f"镜头{s.get('start', 0)}-{s.get('end', 0)}"
            if cam:
                seg += f"（{cam}运镜）"
            if eff:
                seg += f"（{eff}特效）"
            parts.append(seg)
        entities = scene.get("entities") or []
        for e in entities:
            if e not in " ".join(parts):
                parts.append(e)
        return "，".join(parts) if parts else "无场景描述"

    # ── 主接口：场景 → 视频路径 ──

    def render(self, scene: Dict[str, Any],
               shot_frames: Optional[Any] = None) -> Optional[str]:
        """分镜场景（可选：帧序列）→ 视频文件路径；失败/未启用 → None（L8 降级）。

        Args:
            scene: 分镜场景（prompt/entities/relations/attributes/shots/action_sequence/fps）
            shot_frames: 模型侧预演帧序列（[T,H,W,3] 或 [T,3,H,W]）；None=仅靠动作序列/降级
        """
        self._stats["render_attempts"] += 1
        if not self.enabled:
            self._stats["degraded"] += 1
            logger.debug("VideoRenderBridge 未启用（enabled=false），降级返回 None")
            return None

        prompt = self.scene_to_prompt(scene)
        scene_prompt = (scene or {}).get("prompt")
        if scene_prompt:
            prompt = scene_prompt

        # 1) 有预演帧 → 本地 ffmpeg 合成成品
        if shot_frames is not None:
            path = self._call_local_ffmpeg(scene, shot_frames)
            if path:
                self._stats["render_ok"] += 1
                return path

        # 2) provider 为外部 API → 走预留接口
        if self.provider == "external_video_api":
            path = self._call_external_api(prompt)
            if path:
                self._stats["render_ok"] += 1
                return path

        # 3) 均不可用 → L8 降级
        self._stats["degraded"] += 1
        logger.warning("VideoRenderBridge 渲染降级（provider=%s 无可用帧/工具），返回 None", self.provider)
        return None

    # ── 本地 ffmpeg 合成 ──

    def _ffmpeg_cfg(self) -> Dict[str, Any]:
        return self._config.get("local_ffmpeg") or {}

    @staticmethod
    def _to_htw3(frames) -> Optional[Any]:
        try:
            import numpy as np
            if not isinstance(frames, np.ndarray):
                import torch
                frames = frames.detach().cpu().numpy()
            if frames.ndim == 4 and frames.shape[1] in (1, 3, 4):
                frames = np.transpose(frames, (0, 2, 3, 1))
            return frames
        except Exception as e:  # pragma: no cover
            logger.debug("帧序列转换失败: %s", str(e)[:80])
            return None

    def _call_local_ffmpeg(self, scene: Dict[str, Any],
                           shot_frames) -> Optional[str]:
        """帧序列 → 视频文件（ffmpeg rawvideo 管道真实合成）；未安装 ffmpeg/无帧 → None 降级。"""
        if shutil.which("ffmpeg") is None:
            logger.warning("未检测到 ffmpeg，local_ffmpeg 降级")
            return None
        cfg = self._ffmpeg_cfg()
        out_dir = _resolve_out_dir(cfg.get("output_dir") or self._config.get("output_dir") or "data/render")
        fps = int((scene or {}).get("fps", 12))
        try:
            import numpy as np
            frames = self._to_htw3(shot_frames)
            if frames is None or len(frames) == 0:
                return None
            frames = np.asarray(frames)
            # 归一化：float [0,1] → [0,255] uint8
            if frames.dtype != np.uint8:
                if frames.size and frames.max() <= 1.0:
                    frames = np.clip(frames * 255.0, 0, 255).astype(np.uint8)
                else:
                    frames = np.clip(frames, 0, 255).astype(np.uint8)
            # 通道处理：去 alpha / 单通道复刻为 RGB
            if frames.shape[3] == 4:
                frames = frames[..., :3]
            elif frames.shape[3] == 1:
                frames = np.repeat(frames[..., :1], 3, axis=3)
            T, H, W = frames.shape[0], frames.shape[1], frames.shape[2]
            if H <= 0 or W <= 0 or T == 0:
                return None
            os.makedirs(out_dir, exist_ok=True)
            video_path = os.path.join(out_dir, f"video_{int(time.time() * 1000)}.mp4")
            cmd = [
                "ffmpeg", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                video_path,
            ]
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            proc.stdin.write(frames.tobytes())
            proc.stdin.close()
            _, err = proc.communicate()
            if proc.returncode != 0 or not os.path.exists(video_path):
                logger.warning("ffmpeg 合成失败: %s", err.decode("utf-8", "ignore")[:200])
                return None
            logger.info("local_ffmpeg 合成成功: %s fps=%d %dx%d frames=%d",
                        video_path, fps, W, H, T)
            return video_path
        except Exception as e:  # pragma: no cover
            logger.warning("local_ffmpeg 合成失败: %s", e)
            return None

    # ── 外部视频 API（预留）──

    def _call_external_api(self, prompt: str) -> Optional[str]:
        cfg = self._config.get("external_video_api") or {}
        api_key = cfg.get("api_key") or ""
        base_url = cfg.get("base_url") or ""
        if not api_key or not base_url:
            logger.warning("external_video_api 未配置 api_key/base_url，降级")
            return None
        # 预留：HTTP 调用实现（API 端点约定后补）
        return None

    def get_call_stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "module": "VideoRenderBridge (出口A视频渲染桥)",
            "enabled": self.enabled,
            "provider": self.provider,
            "has_ffmpeg": bool(shutil.which("ffmpeg")),
            "stats": dict(self._stats),
        }


__all__ = ["VideoRenderBridge"]
