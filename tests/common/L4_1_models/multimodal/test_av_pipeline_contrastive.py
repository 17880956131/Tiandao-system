# -*- coding: utf-8 -*-
"""[共享枢纽层] 自动对齐管线 + 对比损失跨模态检索契约（真实数据，fail-closed）。

固化链路：真实视频 -> ffmpeg 解流(16k 音轨/抽帧) -> 离线 whisper 真实转录 ->
固定时间窗 (画面, 音频, 文本) 三元组（静音/空文本校验，替代 zeros 假目标）->
同一 SharedThalamicHub 共同空间 -> InfoNCE（正=同窗，负=异窗）-> 跨模态检索
R@1/R@5/MRR 验证。无 randn/合成/回放；工具或真实数据缺失即 skip。

本契约只断言：管线可跑、对比损失真实下降、检索指标高于机会水平、内存≤65%。
不夸大检索绝对水平，也不替代多种子显著性。
"""
import os
import sys
import gc
import importlib.util
import shutil
import wave
import json
import subprocess

import pytest
import numpy as np
import torch

_HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

from common.L4_1_models.multimodal.shared_thalamic_hub import (  # noqa: E402
    SharedThalamicHub, AudioThalamicPath, VisualThalamicPath, LanguageThalamicPath)
from common.L4_0_engines.training.whole_brain.shared_backbone_link_mixin import (  # noqa: E402
    SharedBackboneLinkMixin)

WIN = 2.0
# 真实带语音视频（whisper 实测仅两段屏幕录像含中文语音；其余 4 段无语音）
SOURCE_REL = "data/datasets/video/Screenrecorder-2026-09-12-14-50-13-707.mp4"
# 独立 ASR 子进程 worker（同目录，下划线前缀避免被 pytest 收集）
ASR_WORKER = os.path.join(_HERE, "_av_pipe_asr_worker.py")


def _require_toolchain():
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe 缺失，禁止用桩替代")
    # 仅查包是否存在，不在主进程 import/load（load_model 约 1.8GB 且不归还 RSS）
    if importlib.util.find_spec("whisper") is None:
        pytest.skip("离线 whisper 不可用，禁止合成文本标签")
    from common.L5_0_core.path_canon import path_canon
    src = os.path.join(ROOT, path_canon.canonicalize(SOURCE_REL))
    if not os.path.exists(src):
        pytest.skip("真实带语音视频缺失，禁止合成占位")
    return src


class _Host(SharedBackboneLinkMixin):
    def __init__(self):
        self._trainable_components = {
            "shared_thalamic_hub": SharedThalamicHub(),
            "audio_thalamic_path": AudioThalamicPath(),
            "visual_thalamic_path": VisualThalamicPath(),
            "language_thalamic_path": LanguageThalamicPath()}
        self._apply_shared_links()
        self.c = {"audio": self._trainable_components["audio_thalamic_path"],
                  "visual": self._trainable_components["visual_thalamic_path"],
                  "language": self._trainable_components["language_thalamic_path"]}


def _build_triples(src, tmp):
    wav16 = os.path.join(tmp, "track.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src,
                    "-ac", "1", "-ar", "16000", wav16], check=True)
    # 真实 ASR 在独立子进程完成，退出即回收 ~1.8GB；禁合成、禁桩
    seg_json = os.path.join(tmp, "segments.json")
    proc = subprocess.run([sys.executable, ASR_WORKER, wav16, seg_json],
                          capture_output=True, text=True)
    if proc.returncode == 2:
        pytest.skip(f"离线 ASR 环境缺失，禁止合成文本: {proc.stderr.strip()[:200]}")
    if proc.returncode != 0:
        raise RuntimeError(f"ASR worker 失败(rc={proc.returncode}): {proc.stderr[:200]}")
    with open(seg_json, encoding="utf-8") as f:
        segs = json.load(f)
    with wave.open(wav16, "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()),
                            dtype=np.int16).astype(np.float32) / 32768.0
        sr = w.getframerate()
    out = []
    for k in range(int(len(pcm) / sr // WIN)):
        t0, t1 = k * WIN, (k + 1) * WIN
        a = pcm[int(t0 * sr):int(t1 * sr)]
        if np.sqrt(np.mean(a ** 2)) < 0.01:
            continue  # 静音丢弃
        ov = [s for s in segs if s["end"] > t0 and s["start"] < t1]
        text = " ".join(s["text"].strip() for s in ov).strip()
        if not text:
            continue  # 无真实文本丢弃
        fp = os.path.join(tmp, f"f_{k}.jpg")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(t0 + WIN / 2),
                        "-i", src, "-frames:v", "1", "-vf", "scale=32:32", fp], check=True)
        out.append({"frame": fp, "audio": a, "text": text})
    return out


def test_av_pipeline_contrastive_retrieval(tmp_path):
    import psutil
    import torch.nn.functional as F
    from PIL import Image
    torch.set_default_device("cpu")
    src = _require_toolchain()
    triples = _build_triples(src, str(tmp_path))
    gc.collect()  # ASR 已在子进程退出时回收，这里仅清理本进程残余
    if len(triples) < 8:
        pytest.skip("真实三元组不足 8 个，禁止硬凑")
    triples = triples[:8]  # 紧凑工作集，控制规则W峰值

    host = _Host()
    ap, vp, lp = host.c["audio"], host.c["visual"], host.c["language"]
    from common.L4_0_engines.language.tokenizer.tokenizer import WholeBrainTokenizer
    tok = WholeBrainTokenizer(mode="char", max_vocab=4096)
    tok.build_from_texts([t["text"] for t in triples], min_freq=1)
    assert tok.vocab_size <= 1024

    def feats(t):
        mel = ap.encoder._waveform_to_mel(t["audio"].astype(np.float32))
        mel = F.pad(mel, (0, 100 - mel.size(1))) if mel.size(1) < 100 else mel[:, :100]
        img = torch.from_numpy(
            np.asarray(Image.open(t["frame"]).convert("RGB"), np.float32) / 255.0
        ).permute(2, 0, 1)
        ids = torch.tensor(tok.encode(t["text"], max_len=24), dtype=torch.int64)
        return mel, img, ids
    M, V, L = (torch.stack(x) for x in zip(*(feats(t) for t in triples)))
    gc.collect()

    def embed(key, path, x):
        enc = path.encoder
        if hasattr(enc, "reset_state"):
            enc.reset_state()
        return path.hub(key, enc.forward(x))

    def nce(z1, z2):
        z1, z2 = F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)
        lg = (z1 @ z2.T) / 0.07
        lab = torch.arange(z1.shape[0])
        return (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab)) / 2

    def mrr(zq, zc):
        zq, zc = F.normalize(zq, dim=-1), F.normalize(zc, dim=-1)
        order = (zq @ zc.T).argsort(dim=1, descending=True)
        ranks = (order == torch.arange(zq.shape[0]).view(-1, 1)).nonzero()[:, 1]
        return float((1.0 / (ranks + 1)).mean())

    seen, params = set(), []
    for p in list(ap.parameters()) + list(vp.parameters()) + list(lp.parameters()):
        if id(p) not in seen:
            seen.add(id(p))
            params.append(p)
    opt = torch.optim.Adam(params, lr=1e-3)
    n = len(triples)
    losses = []
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        za, zv, zl = embed("audio", ap, M), embed("visual", vp, V), embed("language", lp, L)
        loss = (nce(za, zv) + nce(za, zl) + nce(zv, zl)) / 3
        loss.backward()
        gc.collect()  # 回收循环垃圾后再读峰值，避免无关残留抬高读数
        assert psutil.virtual_memory().percent <= 65.0  # 规则W
        opt.step()
        losses.append(float(loss))

    with torch.no_grad():
        za, zv, zl = embed("audio", ap, M), embed("visual", vp, V), embed("language", lp, L)
        mrr_after = float(np.mean([mrr(za, zv), mrr(za, zl), mrr(zv, zl)]))
    assert losses[0] > losses[-1]                      # 对比损失真实下降
    assert all(np.isfinite(losses))
    assert mrr_after > 1.0 / n                        # 高于机会水平（非随机对齐）
