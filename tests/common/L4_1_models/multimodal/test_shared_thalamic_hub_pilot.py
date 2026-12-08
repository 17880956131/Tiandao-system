# -*- coding: utf-8 -*-
"""[共享枢纽层] 三模态（音频/视觉/语言）真实共享契约测试。

固化活性链：真实数据 -> 真实可微初级编码器 -> 同一共享枢纽实例（同一参数存储）
-> 单接口反传枢纽联动、对侧专属初级编码器隔离。fail-closed：真实数据缺失即
skip（禁止 randn/合成/回放），名义 vision_encoder 不可微桩禁止使用。

证据要点：
  1) 对象同一性：三路径 hub 与枢纽本体 is 相同，shared_core 参数同实例；
  2) 去重计数：朴素求和 - id 去重 = 枢纽整模块参数量（真实共享量，改造前为 0）；
  3) 音频/视觉/语言各一次真实 train_step：共享核心 6 个参数均收非零梯度并更新，
     对侧初级编码器与中继投影梯度为 None、值不变。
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
    SharedThalamicHub,
    AudioThalamicPath,
    VisualThalamicPath,
    LanguageThalamicPath,
)
from common.L4_0_engines.training.whole_brain.shared_backbone_link_mixin import (  # noqa: E402
    SharedBackboneLinkMixin,
)


def _load_real_data_or_skip():
    # 真实音频：真实波形 -> 定长 log-mel
    from common.L4_1_models.sensory.variants.audio_models import AudioEncoder
    from common.L4_1_models.sensory.speech_emotion_dataset import load_speech_emotion
    aenc = AudioEncoder(enable_ser=True)
    try:
        mels, _, _ = load_speech_emotion(aenc)
    except (FileNotFoundError, RuntimeError):
        pytest.skip("真实音频数据目录缺失，禁止合成占位")
    assert torch.isfinite(mels).all()
    # 真实视觉：真实影片帧
    frame_dir = os.path.join(ROOT, "data", "datasets", "video",
                             "Night_of_the_Living_Dead_1968", "frames")
    fpaths = sorted(glob.glob(os.path.join(frame_dir, "*.jpg")))
    if not fpaths:
        pytest.skip("真实视觉帧缺失，禁止合成占位")
    from PIL import Image
    import numpy as np
    frames = np.stack([
        np.asarray(Image.open(p).convert("RGB").resize((32, 32)), dtype=np.float32) / 255.0
        for p in fpaths[:4]
    ])
    return mels, frames


def _load_language_ids_or_skip():
    # 真实语言：真实中文语句 -> 字符级 tokenizer -> 真实 token ids（要求 0 UNK）
    import numpy as np
    text_dir = os.path.join(ROOT, "data", "datasets", "apple", "raw", "text")
    tpaths = sorted(glob.glob(os.path.join(text_dir, "*.txt")))
    if not tpaths:
        pytest.skip("真实语言语句缺失，禁止合成占位")
    texts = [open(p, encoding="utf-8").read().strip() for p in tpaths]
    from common.L4_0_engines.language.tokenizer.tokenizer import WholeBrainTokenizer
    tok = WholeBrainTokenizer(mode="char", max_vocab=4096)
    tok.build_from_texts(texts, min_freq=1)
    ids = np.array([tok.encode(t, max_len=24) for t in texts], dtype=np.int64)[:4]
    assert int(ids.max()) < tok.vocab_size
    assert float((ids == tok.unk_token_id).mean()) == 0.0  # 禁止退化为全 UNK
    return torch.from_numpy(ids)


class _HubHost(SharedBackboneLinkMixin):
    """轻量装配宿主：复用生产 _apply_shared_links 做真实 setattr 接线。"""

    def __init__(self):
        self._trainable_components = {
            "shared_thalamic_hub": SharedThalamicHub(),
            "audio_thalamic_path": AudioThalamicPath(),
            "visual_thalamic_path": VisualThalamicPath(),
            "language_thalamic_path": LanguageThalamicPath(),
        }


@pytest.fixture(scope="module")
def wired():
    torch.set_default_device("cpu")
    torch.manual_seed(2026)
    host = _HubHost()
    host._apply_shared_links()
    hub = host._trainable_components["shared_thalamic_hub"]
    ap = host._trainable_components["audio_thalamic_path"]
    vp = host._trainable_components["visual_thalamic_path"]
    lp = host._trainable_components["language_thalamic_path"]
    return hub, ap, vp, lp


def _dedup_params(modules):
    seen, out = set(), []
    for m in modules:
        for p in m.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def _zero_grads(path):
    for p in path.parameters():
        p.grad = None


def _snapshot(path):
    return {q: p.detach().clone() for q, p in path.named_parameters()}


def _drive_one_step(path, x):
    params = _dedup_params([path])
    opt = torch.optim.Adam(params, lr=1e-3)
    opt.zero_grad()
    result = path.train_step({"x": x}, 0)
    assert result.metrics["degraded"] == 0.0
    assert torch.isfinite(result.loss)
    result.loss.backward()
    opt.step()
    return opt


def test_hub_object_identity(wired):
    hub, ap, vp, lp = wired
    assert ap.hub is vp.hub is lp.hub is hub
    ap_core = dict(ap.named_parameters())["hub.shared_core.weight"]
    vp_core = dict(vp.named_parameters())["hub.shared_core.weight"]
    lp_core = dict(lp.named_parameters())["hub.shared_core.weight"]
    assert ap_core is vp_core is lp_core


def test_dedup_real_sharing_amount(wired):
    hub, ap, vp, lp = wired
    paths = [ap, vp, lp]
    naive = sum(p.numel() for m in paths for p in m.parameters())
    dedup = sum(p.numel() for p in _dedup_params(paths))
    hub_numel = sum(p.numel() for p in hub.parameters())
    # 枢纽被 N 条路径引用：朴素求和计 N 次、去重计 1 次，差值 = (N-1) × 枢纽
    assert naive - dedup == (len(paths) - 1) * hub_numel
    assert hub_numel > 0  # 唯一共享参数存储（改造前真实共享量为 0）
    assert hub.shared_param_numel() == 2176  # 跨模态共享核心


def test_audio_step_moves_hub_and_isolates_other_encoders(wired):
    hub, ap, vp, lp = wired
    mels, _ = _load_real_data_or_skip()
    x = mels[:4].contiguous()

    _zero_grads(ap); _zero_grads(vp); _zero_grads(lp)
    vis_before = _snapshot(vp); lang_before = _snapshot(lp)
    hub_before = _snapshot(ap)
    _drive_one_step(ap, x)

    # 共享核心：6 个参数全部收到非零梯度并更新
    shared_names = [q for q in hub_before if q.startswith("hub.shared_")]
    ap_params = dict(ap.named_parameters())
    assert len(shared_names) == 6
    for q in shared_names:
        g = ap_params[q].grad
        assert g is not None and torch.isfinite(g).all() and (g != 0).any()
        assert not torch.equal(ap_params[q].detach(), hub_before[q])

    # 视觉/语言专属初级编码器与各自中继（不含共享核心）：梯度为 None、值不变
    for other, before, relay in (
            (vp, vis_before, "hub.visual_in_proj"),
            (lp, lang_before, "hub.language_in_proj")):
        for q, p in other.named_parameters():
            if q.startswith("encoder.") or q.startswith(relay):
                assert p.grad is None
                assert torch.equal(p.detach(), before[q])


def test_visual_step_moves_hub_and_isolates_other_encoders(wired):
    hub, ap, vp, lp = wired
    _, frames = _load_real_data_or_skip()
    x = (torch.from_numpy(frames).permute(0, 3, 1, 2)
         .unsqueeze(-1).repeat(1, 1, 1, 1, 4).contiguous())

    _zero_grads(ap); _zero_grads(vp); _zero_grads(lp)
    aud_before = _snapshot(ap); lang_before = _snapshot(lp)
    hub_before = _snapshot(vp)
    _drive_one_step(vp, x)

    shared_names = [q for q in hub_before if q.startswith("hub.shared_")]
    vp_params = dict(vp.named_parameters())
    assert len(shared_names) == 6
    for q in shared_names:
        g = vp_params[q].grad
        assert g is not None and torch.isfinite(g).all() and (g != 0).any()
        assert not torch.equal(vp_params[q].detach(), hub_before[q])

    for other, before, relay in (
            (ap, aud_before, "hub.audio_in_proj"),
            (lp, lang_before, "hub.language_in_proj")):
        for q, p in other.named_parameters():
            if q.startswith("encoder.") or q.startswith(relay):
                assert p.grad is None
                assert torch.equal(p.detach(), before[q])


def test_language_step_moves_hub_and_isolates_other_encoders(wired):
    hub, ap, vp, lp = wired
    x = _load_language_ids_or_skip()

    _zero_grads(ap); _zero_grads(vp); _zero_grads(lp)
    aud_before = _snapshot(ap); vis_before = _snapshot(vp)
    hub_before = _snapshot(lp)
    _drive_one_step(lp, x)

    # 共享核心 6 个参数：非零梯度并更新；语言中继更新
    lp_params = dict(lp.named_parameters())
    shared_names = [q for q in hub_before if q.startswith("hub.shared_")]
    assert len(shared_names) == 6
    for q in shared_names:
        g = lp_params[q].grad
        assert g is not None and torch.isfinite(g).all() and (g != 0).any()
        assert not torch.equal(lp_params[q].detach(), hub_before[q])
    for q in ("hub.language_in_proj.weight", "hub.language_in_proj.bias"):
        assert lp_params[q].grad is not None and (lp_params[q].grad != 0).any()

    # 音频/视觉初级编码器与各自中继：梯度为 None、值不变
    for other, before, relay in (
            (ap, aud_before, "hub.audio_in_proj"),
            (vp, vis_before, "hub.visual_in_proj")):
        for q, p in other.named_parameters():
            if q.startswith("encoder.") or q.startswith(relay):
                assert p.grad is None
                assert torch.equal(p.detach(), before[q])


def test_memory_peak_within_rule_w(wired):
    assert psutil.virtual_memory().percent <= 65.0


# ═════════════════════════════════════════════════════════════════════════════
# 真实数据规模联动（替代玩具规模 4 条/5 句）：分批 + 多步真实 train_step。
# 仅验证"参数联动在真实数据规模下成立"，不表征模型能力/有效性。
# fail-closed：任一真实数据不足即 skip，禁止 randn/合成/回放/一次性全量载入。
# ═════════════════════════════════════════════════════════════════════════════
from common.L5_0_core.path_canon import path_canon  # noqa: E402

_AUDIO_B, _AUDIO_STEPS = 16, 4     # 64 真实 log-mel
_VIS_B, _VIS_STEPS = 8, 4          # 32 真实图像
_LANG_B, _LANG_STEPS = 16, 4       # 64 真实语句
_RELAYS = {"audio": "hub.audio_in_proj", "visual": "hub.visual_in_proj",
           "language": "hub.language_in_proj"}


def _private_items(path, relay):
    """该模态专属（不含共享核心、不含他模态中继）：encoder/head/本模态中继。"""
    return [(q, p) for q, p in path.named_parameters()
            if q.startswith(("encoder.", "output_head", relay))]


def _load_visual_array_or_skip(need):
    import numpy as np
    from PIL import Image
    movie = path_canon.canonicalize("data/datasets/video/Night_of_the_Living_Dead_1968/frames")
    multi = path_canon.canonicalize("data/datasets/multimodal/vision/temp")
    files = sorted(glob.glob(os.path.join(ROOT, movie, "*.jpg")))
    files += sorted(glob.glob(os.path.join(ROOT, multi, "*.png")))
    files += sorted(glob.glob(os.path.join(ROOT, multi, "*.jpg")))
    arrs = []
    for p in files:  # 真实不可解码文件跳过，不合成
        try:
            im = Image.open(p).convert("RGB").resize((32, 32))
            arrs.append(np.asarray(im, dtype=np.float32) / 255.0)
        except Exception:
            continue
    if len(arrs) < need:
        pytest.skip("真实图像不足 %d（实得 %d），禁止合成占位" % (need, len(arrs)))
    return np.stack(arrs)


def _load_language_array_or_skip(need):
    import json as _json
    import numpy as np
    rel = path_canon.canonicalize("data/datasets/chinese_daily/train.jsonl")
    jl = os.path.join(ROOT, rel)
    if not os.path.exists(jl):
        pytest.skip("真实中文会话数据缺失，禁止合成占位")
    records = [_json.loads(line) for line in open(jl, encoding="utf-8") if line.strip()]
    texts = [t for rec in records for t in (rec.get("user", ""), rec.get("assistant", "")) if t]
    from common.L4_0_engines.language.tokenizer.tokenizer import WholeBrainTokenizer
    tok = WholeBrainTokenizer(mode="char", max_vocab=4096)
    tok.build_from_texts(texts, min_freq=1)
    if tok.vocab_size > 1024:  # FourHeadIntentAdapter 默认 vocab_size=1024
        pytest.skip("字符词表 %d 超出枢纽适配器上界 1024，fail-closed" % tok.vocab_size)
    ids = np.array([tok.encode(t, max_len=24) for t in texts], dtype=np.int64)
    if float((ids == tok.unk_token_id).mean()) != 0.0:
        pytest.skip("真实语句存在 UNK，无法干净编码，禁止硬凑")
    if len(ids) < need:
        pytest.skip("真实语句不足 %d（实得 %d）" % (need, len(ids)))
    return ids


def _drive_multistep(active_tag, active, registry, batches):
    """单一持久优化器跨多步；每步校验共享核心 6/6 非零、对侧专属逐张量冻结。"""
    relay = _RELAYS[active_tag]
    # 对侧专属快照 + 活跃侧共享核心初始快照
    other_snap = {}
    for tag, path in registry.items():
        if tag == active_tag:
            continue
        other_snap[tag] = {q: p.detach().clone() for q, p in _private_items(path, _RELAYS[tag])}
    core_before = {q: p.detach().clone() for q, p in active.named_parameters()
                   if q.startswith("hub.shared_")}
    assert len(core_before) == 6

    seen, params = set(), []
    for p in active.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            params.append(p)
    opt = torch.optim.Adam(params, lr=1e-3)

    losses = []
    for s, x in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        enc = getattr(active, "encoder", None)
        if hasattr(enc, "reset_state"):
            enc.reset_state()  # SNN 跨步无状态化
        result = active.train_step({"x": x}, s)
        assert result.metrics["degraded"] == 0.0
        assert torch.isfinite(result.loss)
        result.loss.backward()
        assert psutil.virtual_memory().percent <= 65.0  # 规则W，每步硬断言

        pnow = dict(active.named_parameters())
        for q in core_before:  # 共享核心每步 6/6 收非零有限梯度
            g = pnow[q].grad
            assert g is not None and torch.isfinite(g).all() and (g != 0).any()
        opt.step()

        for tag, snap in other_snap.items():  # 对侧专属逐张量 bit-identical
            for q, p in _private_items(registry[tag], _RELAYS[tag]):
                assert torch.equal(p.detach(), snap[q]), f"{tag}:{q} 异常耦合"
        losses.append(float(result.loss))

    pnow = dict(active.named_parameters())  # 多步累积：共享核心 6 张量全部相对初始改变
    for q, before in core_before.items():
        assert not torch.equal(pnow[q].detach(), before)
    return losses


def test_audio_at_scale_multistep_linkage(wired):
    _, ap, vp, lp = wired
    mels = _load_real_data_or_skip()[0]
    batches = [mels[s * _AUDIO_B:(s + 1) * _AUDIO_B].contiguous() for s in range(_AUDIO_STEPS)]
    losses = _drive_multistep("audio", ap, {"audio": ap, "visual": vp, "language": lp}, batches)
    assert len(losses) == _AUDIO_STEPS


def test_visual_at_scale_multistep_linkage(wired):
    _, ap, vp, lp = wired
    arr = _load_visual_array_or_skip(_VIS_B * _VIS_STEPS)
    batches = []
    for s in range(_VIS_STEPS):
        chunk = arr[s * _VIS_B:(s + 1) * _VIS_B]
        batches.append(torch.from_numpy(chunk).permute(0, 3, 1, 2)
                       .unsqueeze(-1).repeat(1, 1, 1, 1, 4).contiguous())
    losses = _drive_multistep("visual", vp, {"audio": ap, "visual": vp, "language": lp}, batches)
    assert len(losses) == _VIS_STEPS


def test_language_at_scale_multistep_linkage(wired):
    _, ap, vp, lp = wired
    ids = _load_language_array_or_skip(_LANG_B * _LANG_STEPS)
    batches = [torch.from_numpy(ids[s * _LANG_B:(s + 1) * _LANG_B]) for s in range(_LANG_STEPS)]
    losses = _drive_multistep("language", lp, {"audio": ap, "visual": vp, "language": lp}, batches)
    assert len(losses) == _LANG_STEPS
