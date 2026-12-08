# -*- coding: utf-8 -*-
"""[共享枢纽层] 第七层『有效』裁决——A/B 对照可复现契约（真实数据，fail-closed）。

同任务/同数据/同步数/同超参/同初始权重，仅切换共享是否接通：
  A=三路径经同一 shared_core 联合（_apply_shared_links 注入）；
  B=各路径独立 hub（不注入），其余完全一致。
唯一带真实标签的任务指标=音频 6 类情感 held-out 准确率；视觉/语言在本装配中无
真实标签（确定性 zeros 目标），不臆造准确率。

本契约不预设 A 优于 B（无证据不得写死收益），只固化对照的**有效性与可复现性**：
  1) 两臂初始逐权重一致、baseline 准确率相等；
  2) 断开共享时，V/L 训练对音频严格无影响（B 迁移 == baseline，隔离硬证据）；
  3) 全程 finite、准确率合法，且不出现接线故障级的大幅发散（回归守卫）。
真实数据缺失即 skip（禁止 randn/合成/回放）。
"""
import os
import sys
import glob

import psutil
import pytest
import torch

_HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

from common.L4_1_models.multimodal.shared_thalamic_hub import (  # noqa: E402
    SharedThalamicHub, AudioThalamicPath, VisualThalamicPath, LanguageThalamicPath)
from common.L4_0_engines.training.whole_brain.shared_backbone_link_mixin import (  # noqa: E402
    SharedBackboneLinkMixin)

_ROUNDS, _SEEDS = 3, (2026, 7)
_AB, _VB, _LB, _OUT = 16, 8, 16, 8


def _load_real_or_skip():
    import numpy as np
    from PIL import Image
    from common.L4_1_models.sensory.variants.audio_models import AudioEncoder
    from common.L4_1_models.sensory.speech_emotion_dataset import (
        load_speech_emotion, seeded_split)
    aenc = AudioEncoder()
    try:
        mels, labels, _ = load_speech_emotion(aenc)
    except (FileNotFoundError, RuntimeError):
        pytest.skip("真实音频数据缺失，禁止合成占位")
    tr, te = seeded_split(mels.shape[0], seed=2026, test_ratio=0.2)

    from common.L5_0_core.path_canon import path_canon
    fdir = path_canon.canonicalize("data/datasets/video/Night_of_the_Living_Dead_1968/frames")
    tdir = path_canon.canonicalize("data/datasets/multimodal/vision/temp")
    files = sorted(glob.glob(os.path.join(ROOT, fdir, "*.jpg")))
    files += sorted(glob.glob(os.path.join(ROOT, tdir, "*.png")))
    files += sorted(glob.glob(os.path.join(ROOT, tdir, "*.jpg")))
    imgs = []
    for p in files:  # 真实不可解码文件跳过，不合成
        try:
            imgs.append(np.asarray(Image.open(p).convert("RGB").resize((32, 32)),
                                   np.float32) / 255.0)
        except Exception:
            continue
    if len(imgs) < _VB:
        pytest.skip("真实图像不足，禁止合成占位")
    imgs = np.stack(imgs)

    import json as _json
    jl = os.path.join(ROOT, path_canon.canonicalize("data/datasets/chinese_daily/train.jsonl"))
    if not os.path.exists(jl):
        pytest.skip("真实中文会话缺失，禁止合成占位")
    recs = [_json.loads(l) for l in open(jl, encoding="utf-8") if l.strip()]
    texts = [t for r in recs for t in (r.get("user", ""), r.get("assistant", "")) if t]
    from common.L4_0_engines.language.tokenizer.tokenizer import WholeBrainTokenizer
    tok = WholeBrainTokenizer(mode="char", max_vocab=4096)
    tok.build_from_texts(texts, min_freq=1)
    if tok.vocab_size > 1024:
        pytest.skip("字符词表超出适配器上界 1024，fail-closed")
    lang = np.array([tok.encode(t, max_len=24) for t in texts], np.int64)
    if float((lang == tok.unk_token_id).mean()) != 0.0:
        pytest.skip("真实语句存在 UNK，禁止硬凑")
    return mels, labels, tr, te, imgs, lang


class _Host(SharedBackboneLinkMixin):
    def __init__(self, shared):
        self._trainable_components = {
            "shared_thalamic_hub": SharedThalamicHub(),
            "audio_thalamic_path": AudioThalamicPath(),
            "visual_thalamic_path": VisualThalamicPath(),
            "language_thalamic_path": LanguageThalamicPath()}
        if shared:
            self._apply_shared_links()
        self.c = {"audio": self._trainable_components["audio_thalamic_path"],
                  "visual": self._trainable_components["visual_thalamic_path"],
                  "language": self._trainable_components["language_thalamic_path"]}


def _sync(dst, src):
    sd = dict(src.named_parameters())
    for q, p in dst.named_parameters():
        p.data.copy_(sd[q].data)


def _opt(comps):
    seen, params = set(), []
    for k in ("audio", "visual", "language"):
        for p in comps[k].parameters():
            if id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    return torch.optim.Adam(params, lr=1e-3)


def _step(comps, key, x, target=None):
    path = comps[key]
    enc = getattr(path, "encoder", None)
    if hasattr(enc, "reset_state"):
        enc.reset_state()
    batch = {"x": x}
    if target is not None:
        batch["target"] = target
    r = path.train_step(batch, 0)
    assert torch.isfinite(r.loss)
    r.loss.backward()
    assert psutil.virtual_memory().percent <= 65.0  # 规则W


def _img(imgs, off):
    import numpy as np
    sel = [(off + i) % len(imgs) for i in range(_VB)]
    return (torch.from_numpy(imgs[sel]).permute(0, 3, 1, 2).unsqueeze(-1)
            .repeat(1, 1, 1, 1, 4).contiguous())


def _lang(lang, off):
    sel = [(off + i) % len(lang) for i in range(_LB)]
    return torch.from_numpy(lang[sel])


def _eval(comps, mels, labels, te):
    ap = comps["audio"]
    correct = 0
    with torch.no_grad():
        for s in range(0, len(te), 64):
            idx = te[s:s + 64]
            logits = ap.forward(mels[idx])
            correct += int((logits.argmax(-1) == labels[idx]).sum())
    return correct / len(te)


def _target(labels, idx):
    t = torch.zeros(len(idx), _OUT)
    t[range(len(idx)), labels[idx].tolist()] = 1.0
    return t


def test_ab_arms_comparable_and_isolated_and_stable():
    torch.set_default_device("cpu")
    mels, labels, tr, te, imgs, lang = _load_real_or_skip()
    deltas = []
    for seed in _SEEDS:
        torch.manual_seed(seed)
        A = _Host(True).c
        torch.manual_seed(seed)
        B = _Host(False).c
        for k in ("audio", "visual", "language"):  # 同初始权重，仅连通性不同
            _sync(B[k], A[k])
        oa, ob = _opt(A), _opt(B)

        base_A, base_B = _eval(A, mels, labels, te), _eval(B, mels, labels, te)
        assert abs(base_A - base_B) < 1e-9  # 1) 初始必须一致

        # 阶段1：仅 V/L（无音频梯度）
        for r in range(_ROUNDS):
            oa.zero_grad(set_to_none=True); ob.zero_grad(set_to_none=True)
            xb, xl = _img(imgs, r * _VB), _lang(lang, r * _LB)
            _step(A, "visual", xb); _step(A, "language", xl)
            _step(B, "visual", xb); _step(B, "language", xl)
            oa.step(); ob.step()
        tr_A, tr_B = _eval(A, mels, labels, te), _eval(B, mels, labels, te)
        assert abs(tr_B - base_B) < 1e-12  # 2) 断开共享：V/L 对音频严格无影响

        # 阶段2：联合（音频+V/L 交错）
        g = torch.Generator().manual_seed(seed)
        for r in range(_ROUNDS):
            oa.zero_grad(set_to_none=True); ob.zero_grad(set_to_none=True)
            ai = tr[torch.randint(0, len(tr), (_AB,), generator=g)]
            xa, ta = mels[ai].contiguous(), _target(labels, ai)
            xb, xl = _img(imgs, r * _VB), _lang(lang, r * _LB)
            _step(A, "audio", xa, ta); _step(A, "visual", xb); _step(A, "language", xl)
            _step(B, "audio", xa, ta); _step(B, "visual", xb); _step(B, "language", xl)
            oa.step(); ob.step()
        jn_A, jn_B = _eval(A, mels, labels, te), _eval(B, mels, labels, te)
        assert 0.0 <= jn_A <= 1.0 and 0.0 <= jn_B <= 1.0
        assert abs(jn_A - jn_B) < 0.10  # 3) 无接线故障级大幅发散（回归守卫）
        deltas.append(jn_A - jn_B)

    # 观测口径如实暴露：本契约不主张收益，仅保证对照可复现
    assert all(torch.isfinite(torch.tensor(d)) for d in deltas)
