# -*- coding: utf-8 -*-
"""
本地语音转写桥（LocalSTT）— P79 语音文字与语言区域对接

背景（用户 2026-08-10）：语音文字必须与语言区域真对接；原始音频波动已通过
脉冲进认知矩阵，但"人声 → 文字"此前靠 Google 在线 STT（speech_recognition
未装 → 模拟转写），语言区收不到真实文字语义。本模块用**本地** Ollama
whisper-small 转写（本地离线，L12 零外部流量）。

定位：
  - whisper_transcribe(audio, sample_rate) → 转写文本（L8：不可用/失败/空 → None）
  - whisper_available() → 探测 whisper 模型是否在本地 Ollama
  - 转写成功文本沉淀到 data/text/corpus_voice.txt（语音对话作为训练语料，
    realtime_training_data.yaml corpus_path 已挂载；L10 来源真实标注）
  - 限流：语音转写计算量大，独立限流（默认 2/min，L12）

接线：perception_hud._stt_text 优先走本模块（≤5 行），whisper 不可用时
不再走 Google 在线（L12），降级无 audio_hint（原始声学路径不受影响）。
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import time
import wave
from typing import Any, Dict, Optional

import numpy as np

from common.L1_0_definitions.brand import get_logger
from common.L2_0_tools.ratelimit import RateLimit as _RateLimit  # 规则 J 提炼（2026-08-14）

logger = get_logger("local_stt")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(_PROJECT_ROOT, "configs", "cognitive", "local_stt.yaml")
# [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
# 路由不可用时降级为默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import (get_config_path as _get_cfg)
    _CONFIG_PATH = _get_cfg("local_stt", required=False) or _DEFAULT_CONFIG_PATH
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("local_stt_bridge 执行失败: %s", e)
    _CONFIG_PATH = _DEFAULT_CONFIG_PATH
# 语音转写语料沉淀文件（挂载进 realtime_training_data corpus_path）
_TRANSCRIPT_PATH = os.path.join(_PROJECT_ROOT, "data", "text", "corpus_voice.txt")
_OLLAMA_URL = "http://localhost:11434"


def _load_config() -> Dict[str, Any]:
    try:
        import yaml
        if os.path.exists(_CONFIG_PATH):
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return (data.get("local_stt", {}) or {})
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("local_stt 配置加载失败(用缺省): %s", str(e)[:80])
    return {}


# 限流：配置驱动（configs/model/cognitive/local_stt.yaml rate_per_min，默认 2/min），
# 环境变量 TIANDAO_STT_RATE_PER_MIN 可覆盖（桌宠对话/自动表演需 ≥6/min，防 503）。
_rate = _RateLimit(per_min=float(os.environ.get(
    "TIANDAO_STT_RATE_PER_MIN",
    str(_load_config().get("rate_per_min", 2) or 2))))
_call_stats = {"calls": 0, "ok": 0, "fail": 0, "last_ms": 0.0}
_whisper_cache: Optional[bool] = None
# [2026-08-20 faster-whisper] 本地 faster-whisper 模型（Ollama whisper 已下架，改本地库）
_faster_model: Optional[Any] = None
_FASTER_MODEL_NAME = "small"
# [缺陷修复] Ollama whisper 模型列表探测缓存：None=未探测，list=已探测（可能为空）。
# 用于在调用 /api/generate 前门禁：Ollama 官方已下架 whisper，本机 /api/tags 无 whisper
# 模型时，直接跳过 HTTP 调用，消除反复 404 噪音（原实现每 2~3 分钟打一条 404 WARNING）。
_ollama_whisper_models_cache: Optional[list] = None
_ollama_no_whisper_logged: bool = False


def _faster_hf_home() -> str:
    """faster-whisper 模型缓存目录（项目内 data/models/hf，批量缓存 L12）"""
    return os.path.join(_PROJECT_ROOT, "data", "models", "hf")


def _faster_whisper_importable() -> bool:
    """检测 faster-whisper pip 包是否可 import（目录存在≠库可用，2026-08-24 实锤修正）"""
    try:
        from faster_whisper import WhisperModel  # noqa: F401
        return True
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("_faster_whisper_importable 执行失败: %s", e)
        return False


def _faster_whisper_available() -> bool:
    """检测 faster-whisper 可用：模型目录在盘 + pip 包可 import 双条件同时成立（L8 口径一致）"""
    if not _faster_whisper_importable():
        return False
    try:
        hub = os.path.join(_faster_hf_home(), "hub")
        if not os.path.isdir(hub):
            return False
        for name in os.listdir(hub):
            if name.startswith("models--Systran--faster-whisper"):
                return True
        return False
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("_faster_whisper_available 执行失败: %s", e)
        return False


def _faster_snapshot_path() -> Optional[str]:
    """定位 faster-whisper 本地快照目录（按 HF Hub 规范读 refs/main → snapshots/<hash>）。
    找不到返回 None，调用方走 L8 降级。
    """
    try:
        hub = os.path.join(_faster_hf_home(), "hub")
        if not os.path.isdir(hub):
            return None
        target_dir = None
        for name in os.listdir(hub):
            if not name.startswith("models--Systran--faster-whisper"):
                continue
            base = os.path.join(hub, name)
            # 优先读 refs/main 的 hash 指针
            ref_file = os.path.join(base, "refs", "main")
            snap_hash = None
            if os.path.isfile(ref_file):
                with open(ref_file, "r", encoding="utf-8") as f:
                    snap_hash = f.read().strip()
            if snap_hash:
                cand = os.path.join(base, "snapshots", snap_hash)
                if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "model.bin")):
                    target_dir = cand
                    break
            # 兜底：没指针就找 snapshots/ 下第一个有 model.bin 的子目录
            snaps = os.path.join(base, "snapshots")
            if os.path.isdir(snaps):
                for sub in os.listdir(snaps):
                    cand = os.path.join(snaps, sub)
                    if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "model.bin")):
                        target_dir = cand
                        break
                if target_dir:
                    break
        return target_dir
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_faster_snapshot_path 执行失败: %s", e)
        return None


def _get_faster_model() -> Optional[Any]:
    """faster-whisper 模型单例（懒加载；L8 失败 None）。
    优先用本地目录直连（HF_HUB_OFFLINE=1 零流量），找不到才回退到模型名（下载路径）。
    """
    global _faster_model
    if _faster_model is not None:
        return _faster_model
    try:
        os.environ.setdefault("HF_HOME", _faster_hf_home())
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE",
                              os.path.join(_faster_hf_home(), "hub"))
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        # 本地直连：强制离线模式，杜绝 Hub 联网超时（L12 零外部流量原则）
        os.environ["HF_HUB_OFFLINE"] = "1"
        from faster_whisper import WhisperModel
        local_path = _faster_snapshot_path()
        if local_path:
            # 传绝对目录路径，faster-whisper 直接从本地读 model.bin / tokenizer，零 Hub 查询
            _faster_model = WhisperModel(local_path, device="cpu", compute_type="int8")
        else:
            # 兜底：没本地就按名字（首次下载路径，一般不走到这里）
            _faster_model = WhisperModel(_FASTER_MODEL_NAME, device="cpu",
                                         compute_type="int8")
        return _faster_model
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("faster-whisper 模型加载失败: %s", str(e)[:160])
        return None


def _faster_transcribe(audio: Any, sample_rate: int) -> Optional[str]:
    """faster-whisper 本地转写（CPU int8；L8 失败 None）"""
    if not _faster_whisper_available():
        return None
    try:
        model = _get_faster_model()
        if model is None:
            return None
        arr = np.asarray(audio, dtype=np.float32).ravel()
        if arr.size == 0 or float(np.abs(arr).max()) < 0.001:
            return None
        cfg = _load_config()
        lang = str(cfg.get("language", "zh") or "zh")
        hot = str(cfg.get("hotwords", "") or "")
        prompt = str(cfg.get("prompt", "") or "")
        # initial_prompt：把项目词汇/指令词作为上下文，显著提升"小豆/讲个笑话/换皮肤"识别率
        ip = ",".join([p for p in (prompt, hot) if p]) or None
        segs, info = model.transcribe(
            arr, beam_size=1, language=lang, vad_filter=False,
            condition_on_previous_text=False, initial_prompt=ip)
        text = "".join(s.text for s in segs).strip()
        return text or None
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("faster-whisper 转写失败: %s", str(e)[:120])
        return None


def whisper_available() -> bool:
    """探测 whisper 是否可用：faster-whisper 本地优先，Ollama whisper 兜底"""
    global _whisper_cache
    if _whisper_cache is not None:
        return _whisper_cache
    # [2026-08-20] faster-whisper 本地模型优先（Ollama whisper 已从官方库下架）
    if _faster_whisper_available():
        _whisper_cache = True
        return True
    try:
        import urllib.request
        r = urllib.request.urlopen(f"{_OLLAMA_URL}/api/tags", timeout=3)
        data = json.loads(r.read())
        names = [m.get("name", "") for m in data.get("models", [])]
        _whisper_cache = any("whisper" in n.lower() for n in names)
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("whisper_available 执行失败: %s", e)
        _whisper_cache = False
    return _whisper_cache


def _audio_to_wav_bytes(audio: Any, sample_rate: int) -> Optional[bytes]:
    """音频帧(float32/16 等) → WAV bytes（mono 16k 16bit）"""
    try:
        arr = np.asarray(audio, dtype=np.float32).ravel()
        if arr.size == 0:
            return None
        peak = float(np.abs(arr).max()) if arr.size else 0.0
        if peak < 0.001:
            return None
        audio_i16 = np.clip(arr / max(peak, 1e-6) * 32767,
                            -32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(max(8000, int(sample_rate or 16000)))
            wf.writeframes(audio_i16.tobytes())
        return buf.getvalue()
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_audio_to_wav_bytes 执行失败: %s", e)
        return None


def _sediment_transcript(text: str) -> None:
    """转写文本沉淀为训练语料（去重 + 限长；L10 来源=语音转写）"""
    try:
        clean = " ".join(str(text).split())
        if not clean or len(clean) > 200:
            return
        if not os.path.exists(os.path.dirname(_TRANSCRIPT_PATH)):
            os.makedirs(os.path.dirname(_TRANSCRIPT_PATH), exist_ok=True)
        # 轻量去重：文件已含该句则跳过
        if os.path.exists(_TRANSCRIPT_PATH):
            with open(_TRANSCRIPT_PATH, "r", encoding="utf-8") as f:
                if clean in f.read():
                    return
        with open(_TRANSCRIPT_PATH, "a", encoding="utf-8") as f:
            f.write(clean + "\n")
    except Exception as e:  # noqa: BLE001 — 沉淀失败不影响转写
        logger.debug("语音转写语料沉淀跳过: %s", str(e)[:80])


def _ollama_whisper_models() -> list:
    """探测 Ollama /api/tags 中是否存在 whisper 类模型（一次性缓存）。

    返回 whisper 模型名列表（空列表=无 whisper 模型）。
    Ollama 服务不可达时返回空列表（L8 自护）。
    """
    global _ollama_whisper_models_cache
    if _ollama_whisper_models_cache is not None:
        return _ollama_whisper_models_cache
    try:
        import urllib.request
        r = urllib.request.urlopen(f"{_OLLAMA_URL}/api/tags", timeout=3)
        data = json.loads(r.read())
        names = [m.get("name", "") for m in data.get("models", [])]
        _ollama_whisper_models_cache = [n for n in names if "whisper" in n.lower()]
    except Exception as e:  # noqa: BLE001 — L8 服务不可达视为无 whisper 模型
        logger.warning("_ollama_whisper_models 执行失败: %s", e)
        _ollama_whisper_models_cache = []
    return _ollama_whisper_models_cache


def _ollama_transcribe(audio: Any, sample_rate: int = 16000) -> Optional[str]:
    """无门禁 Ollama whisper 计算段（历史降级路径，L8 失败 None）

    [缺陷修复] 调用前先探测 /api/tags 是否存在 whisper 模型。Ollama 官方已下架
    whisper，本机无 whisper 模型时直接返回 None，不再发 HTTP 请求（消除 404 噪音）。
    仅在 /api/tags 确有 whisper 模型时才尝试调用（历史兼容路径）。
    """
    global _ollama_no_whisper_logged
    if audio is None:
        return None
    whisper_models = _ollama_whisper_models()
    if not whisper_models:
        if not _ollama_no_whisper_logged:
            logger.info("Ollama 无 whisper 模型（/api/tags 名单为空），跳过 Ollama "
                        "whisper 降级路径；本地 faster-whisper 为唯一 whisper 后端")
            _ollama_no_whisper_logged = True
        return None
    cfg = _load_config()
    model = str(cfg.get("model", "whisper-small") or "whisper-small")
    # 配置中的模型名不在 Ollama 名单时，用名单中第一个 whisper 模型兜底
    if model not in whisper_models:
        model = whisper_models[0]
    prompt = str(cfg.get("prompt", "") or "")
    try:
        wav = _audio_to_wav_bytes(audio, sample_rate)
        if wav is None:
            return None
        import urllib.request
        body = json.dumps({
            "model": model,
            "audio": base64.b64encode(wav).decode("ascii"),
            "prompt": prompt,
            "stream": False,
        }).encode()
        req = urllib.request.Request(
            f"{_OLLAMA_URL}/api/generate", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            result = json.loads(r.read())
        text = str(result.get("response", "") or "").strip()
        return text or None
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("Ollama whisper 转写失败(降级无 audio_hint): %s", str(e)[:120])
        return None


def faster_transcribe(audio: Any, sample_rate: int = 16000) -> Optional[str]:
    """无门禁 faster-whisper 批量转写（公开给视频/批量等按需路径，
    不计限流/沉淀/统计，L8 失败 None）"""
    return _faster_transcribe(audio, sample_rate)


def _local_stt_core(audio: Any, sample_rate: int = 16000) -> Optional[str]:
    """无门禁统一计算链：自研 STT（优先）→ faster-whisper（兜底）→ Ollama whisper（历史降级）

    [2026-08-29 用户要求] 自研STT优先：从零训练、走XPU、接入统一计算图。
    faster-whisper仅作为自研STT不可用时的兜底。
    """
    t = _self_stt_core(audio, sample_rate)
    if t:
        return t
    t = _faster_transcribe(audio, sample_rate)
    if t:
        return t
    return _ollama_transcribe(audio, sample_rate)


def local_stt_transcribe(audio: Any, sample_rate: int = 16000) -> Optional[str]:
    """本地语音转写统一入口（唯一应对外出口）

    优先级链：自研 STT（优先，XPU 统一计算图）→ faster-whisper(本地兜底) → Ollama whisper(历史降级)。
    单点门禁（enabled + 可用性 + 限流）→ 无门禁计算链（见 _local_stt_core）→ 成功单点沉淀语料 + 统计。
    L8：不可用/失败/空 → None（调用方降级无 audio_hint，原始声学路径不受影响）。
    """
    cfg = _load_config()
    if not bool(cfg.get("enabled", True)):
        return None
    if not (whisper_available() or self_stt_available()):
        _call_stats["fail"] += 1
        return None
    if not _rate.allow():
        _call_stats["fail"] += 1
        return None
    t0 = time.time()
    _call_stats["calls"] += 1
    text = _local_stt_core(audio, sample_rate)
    _call_stats["last_ms"] = round((time.time() - t0) * 1000, 1)
    if not text:
        _call_stats["fail"] += 1
        return None
    _call_stats["ok"] += 1
    if bool(cfg.get("sediment", True)):
        _sediment_transcript(text)
    return text


def whisper_transcribe(audio: Any, sample_rate: int = 16000) -> Optional[str]:
    """本地 whisper 转写（保留兼容：仅走 whisper 链，不自研兜底）。

    优先级：faster-whisper(本地) → Ollama whisper(历史降级)；独立门禁 + 沉淀 + 统计。
    L8：不可用/失败/空 → None（调用方降级无 audio_hint）。
    """
    cfg = _load_config()
    if not bool(cfg.get("enabled", True)):
        return None
    if not whisper_available():
        _call_stats["fail"] += 1
        return None
    if not _rate.allow():
        _call_stats["fail"] += 1
        return None
    t0 = time.time()
    _call_stats["calls"] += 1
    text = (_faster_transcribe(audio, sample_rate)
            or _ollama_transcribe(audio, sample_rate))
    _call_stats["last_ms"] = round((time.time() - t0) * 1000, 1)
    if not text:
        _call_stats["fail"] += 1
        return None
    _call_stats["ok"] += 1
    if bool(cfg.get("sediment", True)):
        _sediment_transcript(text)
    return text


def get_call_stats() -> Dict[str, Any]:
    return dict(_call_stats)


# ── [P96] 自研 STT：音频 → E2E bridge 感知生成（P80 反向识别推理化，零第三方）──

_self_stt_cache: Dict[str, Any] = {}


def self_stt_available() -> bool:
    """自研 STT 可用性：E2E bridge + 感知编码器在岗（L8 异常 False）

    [修复] bridge 初始化中（get_instance 返回 None，见 e2e_language_bridge 初始化中
    守卫）→ 直接 False 不缓存，避免把"初始化中不可用"永久缓存为 False。
    """
    try:
        if "ok" not in _self_stt_cache:
            from common.L4_0_engines.cognitive.e2e_language_bridge import (
                E2ELanguageBridge)
            br = E2ELanguageBridge.get_instance()
            if br is None:  # bridge 初始化中（单例构造未完成）→ 不缓存，稍后重试
                return False
            _self_stt_cache["ok"] = bool(
                getattr(br, "_enabled", False)
                and getattr(br, "_percept_encoders", None)
                and "audio" in (getattr(br, "_percept_encoders", {}) or {}))
        return bool(_self_stt_cache.get("ok"))
    except Exception as e:  # noqa: BLE001 — L8
        logger.debug("self_stt_available 执行失败: %s", e)
        return False


def _self_stt_core(audio: Any, sample_rate: int = 16000) -> Optional[str]:
    """无门禁自研 STT 计算段：音频帧 → 感知语义（脉冲编码）→ 概念流解码器生成文字

    [P96] 与模型侧生成同构——condition 从"文本 prompt"换成"音频感知语义"，
    解码器输出即转写文字（P80 已训练 audio→text 反向识别，P82/P88 hit 全命中）。
    零第三方权重、零网络（L12），SAPI5 合成音为训练同分布、真实人声待验证。

    L8：bridge/编码器不可用/生成失败/空 → None（调用方降级无 audio_hint）。
    """
    if audio is None:
        return None
    if not self_stt_available():
        return None
    try:
        # 能量门禁：近静音/空帧不触发认知解码（避免伪文本入训，L8 如实 None）
        arr = np.asarray(audio, dtype=np.float32).ravel()
        if arr.size == 0 or float(np.abs(arr).max()) < 0.001:
            return None
        from common.L4_0_engines.cognitive.e2e_language_bridge import (
            E2ELanguageBridge)
        from common.L4_1_models.matrix.core import CognitiveMatrixCore
        bridge = E2ELanguageBridge.get_instance()
        core = CognitiveMatrixCore.get_instance()
        # [P1004 递归环修复] STT 自调用场景：perception 里带了 audio 键，
        # generate_with_intent:676 会无条件调 _hud_enhanced_semantic → translate
        # → _stt_text(perception["audio"]) → 又走 STT → 无限递归。
        # 加 _skip_hud=True 标记：告诉 HUD 翻译层"这次是 STT 自调用，跳过翻译"，
        # 因为音频已经在 STT 链路里了，不需要再被 HUD 翻译一次。
        # 标记只影响 STT 自调用路径，不影响 HUD 正常翻译（外部调用不传此标记）。
        # 防后人"清理死代码"：此标记是打断递归环的唯一手段，删除会导致
        # RecursionError 复发（py-spy 实证：7 边闭环）。
        r = bridge.generate_with_intent(
            core, "", max_len=24, temperature=0.5, min_len=2,
            perception={"audio": audio, "sample_rate": sample_rate, "_skip_hud": True})
        text = (r or {}).get("text", "") if r else ""
        text = " ".join(str(text).split()).strip()
        return text or None
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("自研 STT 转写失败(降级无 audio_hint): %s", str(e)[:120])
        return None


def self_stt_transcribe(audio: Any, sample_rate: int = 16000) -> Optional[str]:
    """自研语音转写（保留兼容：仅走自研链，独立门禁 + 沉淀 + 统计）。

    L8：bridge/编码器不可用/生成失败/空 → None（调用方降级无 audio_hint）。
    """
    cfg = _load_config()
    if not bool(cfg.get("enabled", True)):
        return None
    if not self_stt_available():
        _call_stats["fail"] += 1
        return None
    if not _rate.allow():
        _call_stats["fail"] += 1
        return None
    t0 = time.time()
    _call_stats["calls"] += 1
    text = _self_stt_core(audio, sample_rate)
    _call_stats["last_ms"] = round((time.time() - t0) * 1000, 1)
    if not text:
        _call_stats["fail"] += 1
        return None
    _call_stats["ok"] += 1
    # 转写文本沉淀为训练语料（语音对话入训，L10 来源=语音转写）
    try:
        if bool(_load_config().get("sediment", True)):
            _sediment_transcript(text)
    except Exception as e:  # noqa: BLE001 — 沉淀失败不影响转写
        logger.warning("self_stt_transcribe 执行失败: %s", e)
    return text


def get_activation_report() -> Dict[str, Any]:
    cfg = _load_config()
    return {
        "module": "LocalSTT (P79 语音文字与语言区域对接 + P96 自研 STT)",
        "enabled": bool(cfg.get("enabled", True)),
        "model": cfg.get("model", "whisper-small"),
        "available": whisper_available(),
        "self_stt": self_stt_available(),
        "rate_per_min": _rate.per_min,
        "sediment": bool(cfg.get("sediment", True)),
        "transcript_path": _TRANSCRIPT_PATH,
        "call_stats": dict(_call_stats),
    }


__all__ = ["local_stt_transcribe", "faster_transcribe", "whisper_transcribe",
           "whisper_available", "self_stt_transcribe", "self_stt_available",
           "get_activation_report"]
