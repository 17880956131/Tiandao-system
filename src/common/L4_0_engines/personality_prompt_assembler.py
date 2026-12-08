# -*- coding: utf-8 -*-
"""性格→动态 system_prompt 拼装器（P836）

定位：
    纯函数工具模块——把"性格五维向量 + 当前情绪标签"拼到现有静态
    system_prompt 后面，作为语气层的动态调制。

链路（P834 设计落地）：
    personality.yaml(5维)
      ──→ LlamaCppEngine.standard_language_inference() 调用本模块
      ──→ 拼装后的 system_prompt 传给 worker 子进程
      ──→ Qwen2.5-0.5B GGUF 生成文本（语气随性格/情绪变）

硬约束（零回归）：
    1. personality.enabled=false（默认）时，assemble() 原样返回 base_prompt，
       不追加任何语句——生产路径完全不变。
    2. 五维值是配置值（不是训练出来的），本模块不做任何参数学习/优化。
    3. 不微调 GGUF 权重，不碰训练引擎，不创建独立训练器/独立验证脚本。
    4. 情绪源（emotion_label）由调用方传入；不传则不追加情绪语句。
       默认生产路径（dashboard_helpers._p831_llama_think）不传 emotion_label，
       即情绪调制默认关闭（由 personality.emotion_modulation 开关二次门控）。

诚实边界（P836）：
    - 本模块只负责"拼 prompt"，不等于生产性格已生效——boot 后且
      personality.enabled=true 时才真正改变生成文本。
    - 五维是配置标定值，后续可接模因优化进化五维。
"""
from __future__ import annotations

from typing import Any, Dict, Optional
import logging
_logger = logging.getLogger(__name__)


# ── 维度→调制语句表（超过阈值才追加）──
# 每张语句都是一句简短中文，避免 n_ctx=1024 被 prompt 挤占。
_DIM_PROMPT: Dict[str, str] = {
    "curiosity": "你对未知话题充满好奇，会主动追问和探索。",
    "rigor": "回答时给出依据，不确定时明确标注。",
    "warmth": "用温和、共情的语气，像朋友一样交流。",
    "verbosity_low": "用简短中文回答，直奔主题。",
    "risk_taking": "敢于尝试和猜测，不确定时也给出倾向性判断。",
}

# ── 情绪→语气语句表（emotion_modulation=true 时追加）──
# 对齐 EmotionModulator 的 7 类情绪标签（tts_emotion_types.Emotion）。
_EMOTION_PROMPT: Dict[str, str] = {
    "happy": "你现在心情不错，可以轻松一些。",
    "sad": "你现在有些低落，回答可以沉静一些。",
    "angry": "你现在有点急切，回答直接有力。",
    "surprised": "你现在有些意外，回答可以带一点新鲜发现感。",
    "curious": "你现在对当前话题很感兴趣，可以展开聊一聊。",
    "fatigued": "你现在有些疲惫，回答可以简短一些。",
    "neutral": "",
}


def _get_dim(cfg: Dict[str, Any], key: str) -> float:
    """从 personality.cfg 安全读取五维值，缺失/越界时降级到 0.0。"""
    dims = (cfg.get("dimensions") or {})
    try:
        v = float(dims.get(key, 0.0))
    except (TypeError, ValueError) as e:
        _logger.warning("_get_dim 执行失败: %s", e)
        return 0.0
    # 裁剪到 [0, 1]，防止配置越界导致 prompt 异常触发
    return max(0.0, min(1.0, v))


def _get_threshold(cfg: Dict[str, Any], key: str, default: float) -> float:
    ths = (cfg.get("thresholds") or {})
    try:
        v = float(ths.get(key, default))
    except (TypeError, ValueError) as e:
        _logger.warning("_get_threshold 执行失败: %s", e)
        return default
    return max(0.0, min(1.0, v))


def assemble_system_prompt(base_prompt: str,
                           personality_cfg: Optional[Dict[str, Any]] = None,
                           emotion_label: Optional[str] = None) -> str:
    """把性格五维 + 情绪标签拼到 base_prompt 后面。

    Args:
        base_prompt: 原静态 system_prompt（standard_inference.yaml 的 system_prompt）。
        personality_cfg: personality.yaml 加载后的 dict（含 enabled/dimensions/thresholds/
                         emotion_modulation）。为 None 或缺 enabled=true 时，原样返回 base_prompt。
        emotion_label: 当前情绪标签字符串（"happy"/"sad"/...），来自调用方读数。
                       仅当 personality_cfg.emotion_modulation=true 时才追加情绪语句。

    Returns:
        拼装后的 system_prompt。kill switch off / 配置缺失 / 异常 → 原样返回 base_prompt。
    """
    base_prompt = base_prompt or ""
    # ── kill switch：默认关，零回归 ──
    if not personality_cfg:
        return base_prompt
    if not bool(personality_cfg.get("enabled", False)):
        return base_prompt

    try:
        dims = personality_cfg.get("dimensions") or {}
        if not dims:
            return base_prompt

        # 读取五维
        curiosity = _get_dim(personality_cfg, "curiosity")
        rigor = _get_dim(personality_cfg, "rigor")
        warmth = _get_dim(personality_cfg, "warmth")
        verbosity = _get_dim(personality_cfg, "verbosity")
        risk_taking = _get_dim(personality_cfg, "risk_taking")

        # 阈值
        t_curi = _get_threshold(personality_cfg, "curiosity_high", 0.6)
        t_rigor = _get_threshold(personality_cfg, "rigor_high", 0.6)
        t_warm = _get_threshold(personality_cfg, "warmth_high", 0.6)
        t_verb_low = _get_threshold(personality_cfg, "verbosity_low", 0.4)
        t_risk = _get_threshold(personality_cfg, "risk_taking_high", 0.6)

        pieces = []
        # 性格基底：保留原 base_prompt（身份锚点）
        if base_prompt:
            pieces.append(base_prompt.rstrip())

        # 维度调制语句（超过阈值才追加）
        if curiosity >= t_curi:
            pieces.append(_DIM_PROMPT["curiosity"])
        if rigor >= t_rigor:
            pieces.append(_DIM_PROMPT["rigor"])
        if warmth >= t_warm:
            pieces.append(_DIM_PROMPT["warmth"])
        # verbosity 低（<阈值）才追加"简短"——base_prompt 本身就是简短风，
        # 仅当配置显式把 verbosity 压到阈值以下时再强化一次。
        if verbosity < t_verb_low:
            pieces.append(_DIM_PROMPT["verbosity_low"])
        if risk_taking >= t_risk:
            pieces.append(_DIM_PROMPT["risk_taking"])

        # 情绪调制（二次门控：emotion_modulation 开关 + emotion_label 非空）
        if bool(personality_cfg.get("emotion_modulation", False)) and emotion_label:
            emo_line = _EMOTION_PROMPT.get(emotion_label)
            if emo_line:
                pieces.append(emo_line)

        # 用换行拼接，避免堆在一行；空语句跳过
        return "\n".join(p for p in pieces if p).strip()
    except Exception as e:
        _logger.debug("assemble_system_prompt 执行失败: %s", e)
        # 任何异常都降级为原 base_prompt，绝不让 prompt 拼装失败影响生成
        return base_prompt


def load_personality_config() -> Dict[str, Any]:
    """从 config_router 读取 personality.yaml；缺失/异常时返回空 dict（=kill switch off）。

    独立抽出便于测试和 LlamaCppEngine 复用。
    """
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        cfg = load_yaml_config("personality", required=False) or {}
        # 配置根键可能是 personality: {...} 顶层，也可能直接就是顶层字段
        if "personality" in cfg and isinstance(cfg["personality"], dict):
            return cfg["personality"]
        return cfg
    except Exception as e:
        _logger.warning("load_personality_config 执行失败: %s", e)
        return {}


__all__ = ["assemble_system_prompt", "load_personality_config"]
