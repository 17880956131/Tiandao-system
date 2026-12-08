#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""[P656] 感知面拓宽 worker：OCR + 非语音音频感知（独立进程，角色闸门 + op 分派）。

设计对齐 P608/P610/P625 的 xpu_inference_worker 模式：
- 由 ``sys.executable scripts/p656_perception_worker.py`` spawn（主进程解释器闸门=.venv）。
- 环境变量 ``TIANDAO_WORKER_ROLE`` 角色闸门：``ocr_perception`` / ``audio_perception``，
  非此二角色直接退出（防误当主进程跑）。
- stdio JSON-RPC（行协议复用 mcp_hub._rpc 已验证格式）：stdin 一行请求，stdout 一行响应。
- 原生库隔离红线：pytesseract / sounddevice 等**只在本 worker 进程内懒加载**；
  主进程 blocklist（P608 14 项）禁入保持，本脚本不被主进程 import。
- 麦克风独占红线（0xc0000374 崩溃史）：本 worker **绝不自行 open 物理麦克风**。
  音频 intake 经有界队列 ``_INTAKE_Q``（maxsize=128，满即 drop）消费 A 线(P655)采集流；
  A 线未落地前用受控 WAV 文件验证特征 op（本周期默认路径）。

op 集合：
  公共: {"op":"ping"}
  OCR 角色: {"op":"ocr","params":{"image_path":"..."}}
  音频角色: {"op":"features","params":{"audio_path":"..."}}
           {"op":"features_from_queue"}   # [预留] 消费 A 线队列（本周期不喂数据）

响应统一带 ok；感知 op 另带 gate_qualified / add_ok / buffer_stats / 原文或特征。
"""
from __future__ import annotations

import os
import sys
import time
import json
import queue as _queue

# ── worker 角色闸门：非本族角色直接退出（防误当主进程跑）──
_ROLE = os.environ.get("TIANDAO_WORKER_ROLE", "")
if _ROLE not in ("ocr_perception", "audio_perception"):
    sys.stderr.write("[P656-WORKER] 非感知 worker 角色(TIANDAO_WORKER_ROLE=%r)，退出\n" % _ROLE)
    sys.exit(2)

# 项目根 = scripts/ 的父目录；把 src 挂上 import 路径（worker 不经过 main.py early-gate）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

# [P656] 音频 intake 有界队列：A 线(P655)采集 worker 独占 open 麦克风后，
# 把原始帧(numpy float32 [-1,1], 单声道) put 进此队列；本 worker 消费算特征。
# maxsize=128 + 满即 drop（不阻塞采集方），与 P608 崩溃史红线一致——本 worker 不开麦。
_INTAKE_Q: "_queue.Queue" = _queue.Queue(maxsize=128)


import logging
_logger = logging.getLogger(__name__)
def _log(msg: str) -> None:
    """结构化行日志（走 stderr，不污染 stdout RPC 流）。"""
    try:
        sys.stderr.write("[P656-WORKER][%s] %s\n" % (_ROLE, msg))
        sys.stderr.flush()
    except Exception as e:
        _logger.debug("_log 操作失败: %s", e)


# ─────────────────────────── OCR 感知 ───────────────────────────

def _do_ocr(image_path: str) -> dict:
    """图像文字识别 → language 内容门(min_chars=5) → 合格 add 缓冲。

    原生库 pytesseract 只在本函数内懒加载（主进程 blocklist 禁入保持）。
    返回 {text, chars, gate_qualified, add_ok, reason}。
    """
    if not image_path or not os.path.exists(image_path):
        return {"ok": False, "error": "image_not_found: %s" % image_path}

    # 懒加载原生库（仅 worker 进程）
    import pytesseract  # noqa: WPS433 — worker 原生库隔离
    from PIL import Image  # noqa: WPS433

    img = Image.open(image_path)
    # chi_sim+eng：中英混合（受控测试图含中文）
    text = pytesseract.image_to_string(img, lang="chi_sim+eng")
    text = (text or "").strip()
    chars = len(text)

    # language 内容门（min_chars=5，走 config_router: content_data_gate.yaml）
    from common.L4_0_engines.training.whole_brain.content_data_gate import evaluate_language
    g = evaluate_language(text, chars)
    qualified = bool(g.get("qualified"))

    add_ok = False
    if qualified:
        # 与 STT(P625/P636) 一致走 language 通道：采样器期望 input_ids；
        # 真实识别文本留存于 lang_text（证据/可追溯）。input_ids 为 schema 对齐占位
        # （同 STT P647 既定模式：真实内容仅过内容门判定，样本张量对齐通道键）。
        import torch  # noqa: WPS433 — worker 内懒加载
        samp = {
            "input_ids": torch.randint(0, 1000, (64,), dtype=torch.long),
            "lang_text": text,
            "source": "ocr_worker",
        }
        from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
            get_shared_data_buffer,
        )
        add_ok = bool(get_shared_data_buffer().add(samp))

    return {"ok": True, "text": text, "chars": chars,
            "gate_qualified": qualified, "gate_reason": g.get("reason"),
            "add_ok": add_ok, "source_image": os.path.basename(image_path)}


# ─────────────────────────── 音频感知 ───────────────────────────

def _read_wav_float(audio_path: str):
    """读 16-bit 单声道 WAV → (samples float32 [-1,1], sr)。用 stdlib wave，不依赖 soundfile。"""
    import wave
    import numpy as np
    with wave.open(audio_path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return arr, sr


def _acoustic_features(samples, sr: int) -> dict:
    """非语音声学特征（不做语音识别）：能量/RMS、过零率、频谱质心、频谱平坦度。"""
    import numpy as np
    s = np.asarray(samples, dtype=np.float32)
    if s.size == 0:
        return {"rms": 0.0, "zcr": 0.0, "centroid": 0.0, "flatness": 0.0}
    rms = float(np.sqrt(np.mean(s * s)))
    zcr = float(np.mean(np.abs(np.diff(np.sign(s)))))
    # 频谱
    spec = np.abs(np.fft.rfft(s * np.hanning(len(s))))
    freqs = np.fft.rfftfreq(len(s), d=1.0 / sr)
    sum_spec = float(spec.sum())
    centroid = float((freqs * spec).sum() / sum_spec) if sum_spec > 1e-12 else 0.0
    log_spec = np.log(spec + 1e-12)
    flatness = float(np.exp(log_spec.mean()) / (spec.mean() + 1e-12)) if spec.mean() > 1e-12 else 0.0
    return {"rms": rms, "zcr": zcr, "centroid": centroid, "flatness": flatness}


def _do_features_from_array(samples, sr: int) -> dict:
    """特征计算 → audio 内容门(P616 落地) → 合格 add 缓冲(auditory 键)。"""
    feats = _acoustic_features(samples, sr)

    from common.L4_0_engines.training.whole_brain.content_data_gate import evaluate_audio
    g = evaluate_audio(feats)
    qualified = bool(g.get("qualified"))

    add_ok = False
    if qualified:
        import torch  # noqa: WPS433 — worker 内懒加载
        vec = [feats["rms"], feats["zcr"], feats["centroid"], feats["flatness"]]
        samp = {
            "auditory": torch.tensor(vec, dtype=torch.float32),  # 非语音声学特征向量
            "source": "audio_perception_worker",
        }
        from common.L4_0_engines.training.whole_brain.whole_brain_data_buffer import (
            get_shared_data_buffer,
        )
        add_ok = bool(get_shared_data_buffer().add(samp))

    return {"ok": True, "features": feats, "sr": sr,
            "gate_qualified": qualified, "gate_reason": g.get("reason"),
            "add_ok": add_ok}


def _do_features(audio_path: str) -> dict:
    if not audio_path or not os.path.exists(audio_path):
        return {"ok": False, "error": "audio_not_found: %s" % audio_path}
    samples, sr = _read_wav_float(audio_path)
    out = _do_features_from_array(samples, sr)
    out["source_audio"] = os.path.basename(audio_path)
    return out


def _do_features_from_queue() -> dict:
    """[预留] 消费 A 线(P655)采集流：从有界队列取一帧算特征。

    本周期 A 线未落地 → 队列无数据，返回 empty_queue（不 open 物理麦）。
    """
    try:
        frame = _INTAKE_Q.get_nowait()
    except _queue.Empty:
        return {"ok": True, "gate_qualified": False, "gate_reason": "empty_queue",
                "add_ok": False, "note": "A线(P655)采集流未落地，队列无帧"}
    return _do_features_from_array(frame, 16000)


# ─────────────────────────── RPC 主循环 ───────────────────────────

def main() -> int:
    _log("worker 启动 pid=%d role=%s cwd=%s" % (os.getpid(), _ROLE, _ROOT))
    _payload_limit = int(os.environ.get("TIANDAO_WORKER_PAYLOAD_LIMIT_KB", "512")) * 1024
    _log("RPC 循环就绪（行上限=%dB）；不开物理麦克风" % _payload_limit)

    for line in sys.stdin:
        line = (line or "").strip()
        if not line:
            continue
        if len(line.encode("utf-8")) > _payload_limit:
            sys.stdout.write(json.dumps(
                {"ok": False, "error": "[P656-payload-guard] 行超上限"}) + "\n")
            sys.stdout.flush()
            continue
        try:
            req = json.loads(line)
        except Exception:
            sys.stdout.write(json.dumps({"ok": False, "error": "bad json"}) + "\n")
            sys.stdout.flush()
            continue

        op = req.get("op", "")
        t0 = time.time()
        try:
            if op == "ping":
                resp = {"ok": True, "role": _ROLE, "intake_qsize": _INTAKE_Q.qsize(),
                        "mic_open": False}
            elif op == "ocr" and _ROLE == "ocr_perception":
                p = req.get("params") or {}
                resp = _do_ocr(p.get("image_path") or os.environ.get("TIANDAO_OCR_IMAGE", ""))
            elif op == "features" and _ROLE == "audio_perception":
                p = req.get("params") or {}
                resp = _do_features(p.get("audio_path") or os.environ.get("TIANDAO_AUDIO_FILE", ""))
            elif op == "features_from_queue" and _ROLE == "audio_perception":
                resp = _do_features_from_queue()
            else:
                resp = {"ok": False, "error": "unknown op for role: %s" % op}
        except Exception as e:  # noqa: BLE001
            resp = {"ok": False, "error": "%r" % e}

        resp["latency_ms"] = round((time.time() - t0) * 1000.0, 2)
        try:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        except Exception:
            break  # stdout 断 → 退出，主进程检测 EOF 重启

    _log("stdin EOF，worker 退出")
    return 0


if __name__ == "__main__":
    sys.exit(main())
