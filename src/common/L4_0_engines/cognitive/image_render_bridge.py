# -*- coding: utf-8 -*-
"""系统侧图像渲染桥（全脑生图双轨·出口 A，2026-08-21）

模型侧（魂）自持 ImageDecoder（出口 B，可训练进统一训练图）；
系统侧（魄）渲染桥：全脑场景 → 提示词 → 外部模型渲染。

- 场景→提示词：结构化场景（实体/关系/状态）翻译为自然语言提示词；scene.prompt 可覆盖（imagination 直接给英文提示更贴 CLIP）
- provider：local_sd15（本地 Stable Diffusion v1.5 文生图，data/models/stable-diffusion-v1-5）/ seedream_api（需 api_key）/ local_stub（降级）
- L8 降级：provider 不可用/未配置 model_path/key → 返回 None + warning，调用方用结构化场景文本兜底
- 配置驱动：configs/model/cognitive/image_render.yaml，默认关（enabled=false 零回归）
"""
from __future__ import annotations

import os
import time
import logging
from typing import Any, Dict, Optional

from common.L3_0_base import BaseModule
_logger = logging.getLogger(__name__)

try:
    from common.L2_0_tools.hardware.device_role import resolve_device_default
except Exception as e:  # pragma: no cover — L8
    _logger.warning("image_render_bridge 执行失败: %s", e)
    def resolve_device_default(explicit, role_path, default="cpu"):  # type: ignore
        return explicit if explicit is not None else default

logger = logging.getLogger("ImageRenderBridge")

try:
    import yaml
except Exception as e:  # pragma: no cover
    logger.warning("image_render_bridge 执行失败: %s", e)
    yaml = None


# 项目根目录（src/common/L4_0_engines/cognitive/image_render_bridge.py → 上溯 4 层到仓库根）
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4)))


def _resolve_out_dir(p: str) -> str:
    """输出目录相对路径一律锚定到项目根，避免 CWD 落在 src/ 时把渲染产物写进源码仓"""
    return p if os.path.isabs(p) else os.path.join(_PROJECT_ROOT, p)


# [P327] 默认路径锚定项目根 configs/cognitive（修复原相对路径误指 src/configs 的缺陷）；
# 优先走配置路由，路由不可用时降级为默认路径（L8 自护，不崩）。
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "cognitive", "image_render.yaml")
try:
    from common.L3_0_base.config.config_router import (get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("image_render", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("image_render_bridge 执行失败: %s", e)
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


class ImageRenderBridge(BaseModule):
    """系统侧图像渲染桥——全脑场景 → 提示词 → 外部渲染"""

    def __init__(self, name: str = "ImageRenderBridge", cfg: Optional[Dict[str, Any]] = None, **kwargs):
        super().__init__(name=name, **kwargs)
        self._config = cfg or _load_config().get("image_render", {})
        self.enabled = bool(self._config.get("enabled", False))
        self.provider = self._config.get("provider", "local_stub")
        self._stats: Dict[str, int] = {"render_attempts": 0, "render_ok": 0, "degraded": 0}
        # 本地文生图 provider（懒加载缓存）
        self._pipe = None
        self._pipe_loaded = False
        self._device = resolve_device_default(None, "inference.image_render")

    def scene_to_prompt(self, scene: Dict[str, Any]) -> str:
        """结构化场景 → 提示词

        scene 示例:
          {"entities": ["猫", "雨"], "relations": [("猫", "坐在", "窗台")],
           "attributes": {"cat": "忧郁", "weather": "雨天"}}
        """
        parts = []
        attrs = scene.get("attributes") or {}
        for k, v in attrs.items():
            parts.append(f"{k}是{v}")
        rels = scene.get("relations") or []
        for r in rels:
            if len(r) == 3:
                parts.append(f"{r[0]} {r[1]} {r[2]}")
        entities = scene.get("entities") or []
        for e in entities:
            if e not in " ".join(parts):
                parts.append(e)
        prompt = "，".join(parts) if parts else "无场景描述"
        return prompt

    def render(self, scene: Dict[str, Any]) -> Optional[str]:
        """场景 → 图像路径；失败/未启用 → None（L8 降级，调用方用场景文本兜底）"""
        self._stats["render_attempts"] += 1
        if not self.enabled:
            self._stats["degraded"] += 1
            logger.debug("ImageRenderBridge 未启用（enabled=false），降级返回 None")
            return None

        prompt = self.scene_to_prompt(scene)
        # imagination 可提供自然语言 prompt 覆盖场景转译（更贴合 CLIP 英文语义）
        scene_prompt = (scene or {}).get("prompt")
        if scene_prompt:
            prompt = scene_prompt
        if self.provider == "seedream_api":
            img_path = self._call_seedream_api(prompt)
            if img_path:
                self._stats["render_ok"] += 1
                return img_path
        if self.provider == "local_sd15":
            img_path = self._call_local_sd15(prompt)
            if img_path:
                self._stats["render_ok"] += 1
                return img_path
        # provider 不可用/失败 → L8 降级
        self._stats["degraded"] += 1
        logger.warning("ImageRenderBridge 渲染降级（provider=%s 不可用），返回 None", self.provider)
        return None

    def _call_seedream_api(self, prompt: str) -> Optional[str]:
        """Seedream OpenAPI 调用（需 api_key；未配置 → None 降级）"""
        cfg = self._config.get("seedream_api") or {}
        api_key = cfg.get("api_key") or ""
        base_url = cfg.get("base_url") or ""
        if not api_key or not base_url:
            logger.warning("seedream_api 未配置 api_key/base_url，降级")
            return None
        # 预留：HTTP 调用实现（API 端点约定后补）
        # requests.post(base_url, headers={"Authorization": f"Bearer {api_key}"}, json={...})
        return None

    def _local_sd15_cfg(self) -> Dict[str, Any]:
        return self._config.get("local_sd15") or {}

    @staticmethod
    def _pick_device() -> str:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
        return "cpu"

    def _get_pipe(self):
        """懒加载本地 SD v1.5 pipeline（缓存；失败后不再重试）"""
        if self._pipe is not None or self._pipe_loaded:
            return self._pipe
        self._pipe_loaded = True
        cfg = self._local_sd15_cfg()
        model_path = cfg.get("model_path") or ""
        if not model_path:
            logger.warning("local_sd15 未配置 model_path，降级")
            return None
        try:
            from diffusers import StableDiffusionPipeline
            import torch
            self._device = self._pick_device()
            kwargs = dict(variant="fp16", torch_dtype=torch.float16,
                          safety_checker=None, feature_extractor=None)
            pipe = StableDiffusionPipeline.from_pretrained(model_path, **kwargs)
            pipe = pipe.to(self._device)
            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()
            self._pipe = pipe
            return pipe
        except Exception as e:  # pragma: no cover
            logger.warning("local_sd15 pipeline 加载失败: %s", e)
            return None

    def _call_local_sd15(self, prompt: str) -> Optional[str]:
        """本地 SD v1.5 文生图：prompt → 图像文件（失败 → None 降级）"""
        pipe = self._get_pipe()
        if pipe is None:
            return None
        cfg = self._local_sd15_cfg()
        steps = int(cfg.get("steps", 20))
        size = int(cfg.get("image_size", 512))
        out_dir = _resolve_out_dir(cfg.get("output_dir") or self._config.get("output_dir") or "data/render")
        try:
            img = pipe(prompt, num_inference_steps=steps, height=size, width=size).images[0]
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"render_{int(time.time() * 1000)}.png")
            img.save(path)
            return path
        except Exception as e:  # pragma: no cover
            logger.warning("local_sd15 生成失败: %s", e)
            return None

    def get_call_stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "provider": self.provider,
            "stats": dict(self._stats),
        }


__all__ = ["ImageRenderBridge"]
