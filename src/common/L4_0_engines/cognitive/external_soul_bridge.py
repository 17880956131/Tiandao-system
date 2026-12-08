# -*- coding: utf-8 -*-
"""
外部魂桥 — P77 自研魂未跑通前的第三方模型替代（系统侧测试用）

背景（用户 2026-08-10）：魂（自研四头+认知矩阵语言模型）还没整出来/没跑通，
用第三方模型权重（阿里 Qwen via Ollama；本机另可装 DeepSeek）作为"魂"的
替代来驱动系统侧测试——语言生成质量不依赖自研模型，先测系统侧成熟度。

定位：
  - 仅当 configs/model/cognitive/external_soul.yaml `enabled: true` 时介入生成主路径
  - 复用 ollama_verify.ollama_generate（已有 HTTP 封装 + 模型回退链），不重造
  - L8：Ollama 不可用/异常/空文本 → 返回 None，调用方回退自研生成，不 crash
  - L12：仅本地 Ollama（localhost:11434），无额外网络流量

接线：e2e_language_bridge.generate_with_intent 开头（≤5 行），成功后走
tool_call_gateway（工具操作仍真实），返回 soul="external" 标记。
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Optional

import yaml

from common.L2_0_tools.ratelimit import RateLimit as _RateLimit  # 规则 J 提炼（2026-08-14）

logger = logging.getLogger("ExternalSoul")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "external_soul.yaml")
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _CONFIG_PATH = _get_cfg("external_soul", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("external_soul_bridge 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH

# 感知输入键 → 中文标注（外部魂提示词注入，保持系统侧感知到语言输出链路）
_PERCEPT_LABELS = {"vision": "视觉", "audio": "听觉", "touch": "触觉", "text": "文本"}


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("external_soul", {}) or {})
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("外部魂配置加载失败(用缺省): %s", str(e)[:80])
    return {}


_call_stats = {"calls": 0, "ok": 0, "fail": 0, "last_ms": 0.0}


# 视觉限流器（多模态模型较慢，独立限流；默认 2/min）
_vision_rate = _RateLimit(per_min=float(os.environ.get("TIANDAO_VISION_RATE_PER_MIN", "2")))


def get_call_stats() -> Dict[str, Any]:
    return dict(_call_stats)


# ── P100 感知转译：_hud 文本摘要 → 结构化中文感知报告 ──

# 感知文本摘要键 → 中文模态标签（顺序即报告行序）
# [P101] 增 body_hint（体态）/ self_hint（自我）——办公物理环境全感知
_PERCEPT_HUD_MAPPING = [("vision_hint", "视觉"), ("camera_hint", "摄像头"),
                        ("audio_hint", "听觉"), ("text_hint", "文字"),
                        ("video_hint", "视频"), ("body_hint", "体态"),
                        ("self_hint", "自我")]


def _build_perception_report(perception: Optional[Dict[str, Any]]) -> Optional[str]:
    """系统侧 HUD 文本摘要 → 结构化中文感知报告（P100）

    第三方纯文本模型无视觉/感知编码器，吃不了原始帧；系统侧自研感知管道
    （PerceptionHUD.translate：视觉场景标签/音频 STT/OCR/视频时序/摄像头理解）
    已把原始信号翻译为 _hud 文本——本函数聚合这些文本供第三方消费。
    无 _hud / 无文本 → None（调用方退化为键标注，零回归）。
    """
    try:
        hud = perception.get("_hud") if isinstance(perception, dict) else None
        if not isinstance(hud, dict):
            return None
        lines = []
        for key, label in _PERCEPT_HUD_MAPPING:
            v = hud.get(key)
            if isinstance(v, str) and v.strip():
                lines.append(f"[{label}] {v.strip()}")
        return "\n".join(lines) if lines else None
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("感知转译失败(降级键标注): %s", str(e)[:80])
        return None


# ── 多模态视觉辅助 ──

def _frame_to_jpeg_bytes(frame: Any) -> Optional[bytes]:
    """感知视觉帧(np.ndarray) → JPEG bytes（灰度/4ch 归一化；过大缩放）"""
    try:
        import numpy as np
        arr = np.asarray(frame)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
            return None
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            if arr.max() <= 1.0 and arr.min() >= 0:
                arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        # 缩放：宽 > 512 时等比缩小（控制模型输入成本）
        h, w = arr.shape[:2]
        if w > 512:
            nh = max(1, int(h * 512 / w))
            try:
                import cv2
                arr = cv2.resize(arr, (512, nh))
            except Exception as e:  # noqa: BLE001 — cv2 缺失跳过缩放
                logger.warning("_frame_to_jpeg_bytes 执行失败: %s", e)
        ok, buf = None, None
        try:
            import cv2
            ok, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        except Exception as e:  # noqa: BLE001 — cv2 缺失降级
            logger.debug("_frame_to_jpeg_bytes 执行失败: %s", e)
        if ok is not None and buf is not None:
            return buf.tobytes()
        return None
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_frame_to_jpeg_bytes 执行失败: %s", e)
        return None


def _extract_vision_base64(perception: Optional[Dict[str, Any]]) -> Optional[str]:
    """从 perception 提取真实视觉帧 → base64 JPEG（L8：无帧/失败 → None）"""
    if not isinstance(perception, dict):
        return None
    frame = perception.get("vision")
    if frame is None:
        return None
    try:
        import numpy as np
        if not isinstance(frame, np.ndarray):
            return None
        jpg = _frame_to_jpeg_bytes(frame)
        if not jpg:
            return None
        import base64
        return base64.b64encode(jpg).decode("ascii")
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_extract_vision_base64 执行失败: %s", e)
        return None


def _ollama_multimodal_generate(prompt: str, image_b64: str, model: str,
                                temperature: float, max_tokens: int) -> str:
    """Ollama 多模态生成（/api/generate images 参数）— 本地 HTTP，无外部流量"""
    import json
    import urllib.request
    from common.L2_0_tools.training.teaching.ollama_verify import OLLAMA_URL
    body = json.dumps({
        "model": model, "prompt": prompt, "images": [image_b64],
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }).encode()
    req = urllib.request.Request(OLLAMA_URL + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        result = json.loads(r.read())
    return str(result.get("response", "") or "").strip()


def maybe_external_generate(text: str,
                            perception: Optional[Dict[str, Any]] = None,
                            system_prompt: str = "") -> Optional[str]:
    """外部魂生成（配置驱动 + L8 降级 + 多模态视觉）

    Args:
        text: 用户/任务输入
        perception: think 输入（vision/audio/touch/text 帧）；含真实视觉帧且
            enable_vision=true 时优先走多模态视觉模型（llava/gemma4），否则
            注入感知标注文本提示
        system_prompt: 可选的系统人格提示

    Returns:
        生成文本；外部魂未启用/Ollama 不可用/失败 → None（调用方回退自研）
    """
    cfg = _load_config()
    if not bool(cfg.get("enabled", False)):
        return None
    text_model = str(cfg.get("text_model") or cfg.get("model") or "qwen3.5:latest")
    vision_model = str(cfg.get("vision_model") or "llava:latest")
    enable_vision = bool(cfg.get("enable_vision", True))
    perception_translate = bool(cfg.get("perception_translate", True))  # [P100]
    temperature = float(cfg.get("temperature", 0.3))
    max_tokens = int(cfg.get("max_tokens", 256))
    sys_p = str(cfg.get("system_prompt", "") or system_prompt or "")

    # 探测 Ollama（L8：不可达 → None，不抛错）
    try:
        from common.L2_0_tools.training.teaching.ollama_verify import check_ollama_alive
        if not check_ollama_alive():
            _call_stats["fail"] += 1
            logger.debug("外部魂: Ollama 不可达(跳过)")
            return None
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("maybe_external_generate 执行失败: %s", e)
        _call_stats["fail"] += 1
        return None

    # 拼提示：系统人格 + 感知上下文 + 用户输入
    prompt = (text or "").strip() or "你好"
    # [P100] 感知转译：优先注入系统侧 _hud 文本摘要（第三方纯文本模型可消费）；
    # 无报告（或关闭）→ 退化键标注（旧行为，零回归）
    percept_block = None
    if perception_translate:
        percept_block = _build_perception_report(perception)
    if percept_block:
        prompt = f"[当前感知]\n{percept_block}\n{prompt}"
    else:
        labels = []
        if isinstance(perception, dict):
            for k, label in _PERCEPT_LABELS.items():
                if perception.get(k) is not None:
                    labels.append(label)
        if labels:
            prompt = f"[当前感知到 {', '.join(labels)} 信号]\n{prompt}"
    if sys_p:
        prompt = f"{sys_p}\n{prompt}"

    _call_stats["calls"] += 1
    t0 = time.time()

    # 多模态视觉路径（感知含真实帧 + 启用 + 限流放行）
    img_b64 = _extract_vision_base64(perception)
    if img_b64 is not None and enable_vision and _vision_rate.allow():
        try:
            resp = _ollama_multimodal_generate(
                prompt, img_b64, vision_model, temperature, max_tokens)
            _call_stats["last_ms"] = round((time.time() - t0) * 1000, 1)
            if resp:
                _call_stats["ok"] += 1
                return resp
        except Exception as e:  # noqa: BLE001 — L8 回退文本路径
            logger.warning("外部魂多模态失败(回退文本): %s", str(e)[:100])

    # 文本路径
    try:
        from common.L2_0_tools.training.teaching.ollama_verify import ollama_generate
        resp = ollama_generate(prompt, model=text_model,
                               temperature=temperature, max_tokens=max_tokens)
        _call_stats["last_ms"] = round((time.time() - t0) * 1000, 1)
        if resp and resp.strip():
            _call_stats["ok"] += 1
            return resp.strip()
        _call_stats["fail"] += 1
        return None
    except Exception as e:  # noqa: BLE001 — L8
        _call_stats["fail"] += 1
        logger.warning("外部魂生成失败(降级自研): %s", str(e)[:100])
        return None


def get_activation_report() -> Dict[str, Any]:
    cfg = _load_config()
    return {
        "module": "ExternalSoul (P77/P78 第三方模型替代魂 + 多模态视觉)",
        "enabled": bool(cfg.get("enabled", False)),
        "text_model": cfg.get("text_model") or cfg.get("model", "qwen3.5:latest"),
        "vision_model": cfg.get("vision_model", "llava:latest"),
        "enable_vision": bool(cfg.get("enable_vision", True)),
        "perception_translate": bool(cfg.get("perception_translate", True)),  # [P100]
        "call_stats": dict(_call_stats),
    }


__all__ = ["maybe_external_generate", "get_call_stats", "get_activation_report"]
