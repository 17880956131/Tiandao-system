# -*- coding: utf-8 -*-
"""
天道聊天后端 — 语音路由 Blueprint
================================================
voice_routes: 语音 STT/TTS 相关 API 路由

提取自 chat.py（P168 长文件拆分，2026-09-19）
"""
import logging
import numpy as np
from flask import Blueprint, request, jsonify, Response

_logger = logging.getLogger(__name__)

voice_bp = Blueprint("voice_routes", __name__)

def _wav_bytes_from_float32(audio: "np.ndarray", sample_rate: int) -> bytes:
    """float32 波形 → wav 字节（16bit PCM 单声道）"""
    import io
    import struct
    import numpy as np
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + len(pcm) * 2))
    buf.write(b"WAVEfmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate,
                           sample_rate * 2, 2, 16))
    buf.write(b"data")
    buf.write(struct.pack("<I", len(pcm) * 2))
    buf.write(pcm.tobytes())
    return buf.getvalue()


@voice_bp.route("/api/voice/stt", methods=["POST"])
def api_voice_stt():
    """手机端语音接收：音频(wav) → 本地 faster-whisper → 文本"""
    try:
        f = request.files.get("audio")
        if f is None:
            return jsonify({"ok": False, "error": "audio file required"}), 400
        import io
        import wave
        import numpy as np
        raw = f.read()
        try:
            with wave.open(io.BytesIO(raw)) as wf:
                sr = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
                arr = (np.frombuffer(frames, dtype=np.int16).astype(np.float32)
                       / 32768.0)
        except Exception:
            return jsonify({"ok": False, "error": "audio must be wav(16bit)"}), 400
        from common.L4_0_engines.cognitive.local_stt_bridge import local_stt_transcribe
        text = local_stt_transcribe(arr, sample_rate=sr)
        if not text:
            return jsonify({"ok": False, "error": "stt unavailable"}), 503
        return jsonify({"ok": True, "text": text})
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/voice/stt 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "stt failed", "detail": str(e)[:120]}), 500


@voice_bp.route("/api/voice/tts", methods=["POST"])
def api_voice_tts():
    """手机端/桌宠语音播报：文本 → 本地 piper → 情感调制 → wav 字节下发

    2026-08-15 情感调制接入：Piper 合成波形后经 EmotionModulator.apply_to_audio
    （按认知状态推导情感→调制音量/语速/音高），让小豆"讲笑话"更生动。
    配置驱动 TIANDAO_TTS_EMOTION（默认开），关闭零回归（纯 Piper 原样）。
    [P1 音素级口型] `?viseme=1` → 返回 JSON {audio_b64, visemes:[{t,sy,sx}], emotion}；
    否则保持 audio/wav（向后兼容移动端/其它调用方）。
    """
    try:
        import os as _os
        data = request.get_json() or {}
        text = str(data.get("text", "")).strip()
        if not text:
            return jsonify({"ok": False, "error": "text required"}), 400
        want_viseme = request.args.get("viseme") == "1"
        from common.L4_0_engines.cognitive.third_party_tts import (
            piper_synthesize, piper_synthesize_visemes)
        if want_viseme:
            wav_arr, visemes = piper_synthesize_visemes(text)
        else:
            wav_arr = piper_synthesize(text)
            visemes = None
        if wav_arr is None or len(wav_arr) == 0:
            return jsonify({"ok": False, "error": "tts unavailable"}), 503
        audio_len = len(wav_arr)
        # ── [P1 音色] 自我音色身份基色叠加（配置驱动，L8 失败返回原样）──
        # 在情感调制之前：Piper 基础合成 → 自我音色签名 → 情感调制。音色由模型自身身份
        # （name/role/generation）确定性生成并随意识态演化，非复制人声/非暖声补丁。
        try:
            from common.L4_0_engines.cognitive.self_voice_identity import SelfVoiceIdentity
            wav_arr = SelfVoiceIdentity.get_instance().apply_timbre(wav_arr, 16000)
        except Exception as _e:  # noqa: BLE001 — L8
            logging.getLogger(__name__).debug("音色降级: %s", str(_e)[:80])
        # ── 情感调制（可关，零回归）──
        if _os.environ.get("TIANDAO_TTS_EMOTION", "1") != "0":
            try:
                from common.L4_1_models.tts.emotion_modulator import EmotionModulator
                import numpy as _np
                emod = EmotionModulator()
                profile = emod.derive_emotion()  # 从认知状态推导情感
                mod = emod.apply_to_audio(wav_arr, 16000, profile)
                wav_arr = _np.asarray(mod, dtype=wav_arr.dtype)
                _emotion = emod.current_emotion
            except Exception as _ee:  # noqa: BLE001 — 情感调制失败降级原样（L8）
                logging.getLogger(__name__).debug("情感调制降级: %s", str(_ee)[:80])
                _emotion = "neutral"
        else:
            _emotion = "neutral"
        # ── [P1 音色补强] 暖声去「干」后处理（复用 AcousticLoopback 暖声 DSP，L8 降级）──
        # 顺序：Piper → 音色签名 → 情感调制 → 暖声（去干：低音/高频柔化/谐波/颤音）。
        # 暖声不做情感调制（端点已做），仅走 vocal_warmth；不改变音频长度 → 不影响 viseme 缩放。
        try:
            from common.L4_0_engines.cognitive.acoustic_loopback import (
                AcousticLoopback, _load_emotion_warmth_config as _warmth_cfg)
            _wc = _warmth_cfg()
            if _wc.get("enabled", False) and _wc.get("vocal_warmth", True):
                wav_arr = AcousticLoopback._apply_vocal_warmth(wav_arr, 16000, _wc)
        except Exception as _w:  # noqa: BLE001 — L8
            logging.getLogger(__name__).debug("暖声降级: %s", str(_w)[:80])
        # 音色(音高偏移)+调制(语速)均改变音频长度 → 按比例缩放 viseme 时间，保持口型与播放同步
        if visemes:
            ratio = len(wav_arr) / float(audio_len or 1)
            for v in visemes:
                v["t"] = round(v["t"] * ratio, 4)
        if want_viseme:
            import base64 as _b64
            wav_bytes = _wav_bytes_from_float32(wav_arr, 16000)  # wav 容器（前端 decodeAudioData 直接可用）
            return jsonify({"ok": True, "emotion": _emotion, "sample_rate": 16000,
                            "audio_b64": _b64.b64encode(wav_bytes).decode("ascii"),
                            "visemes": visemes or []})
        resp = Response(_wav_bytes_from_float32(wav_arr, 16000), mimetype="audio/wav")
        resp.headers["X-TTS-Emotion"] = _emotion  # 前端可读情感标记
        return resp
    except Exception as e:  # noqa: BLE001 — L8
        logging.getLogger(__name__).warning("api/voice/tts 异常: %s", str(e)[:120])
        return jsonify({"ok": False, "error": "tts failed", "detail": str(e)[:120]}), 500

