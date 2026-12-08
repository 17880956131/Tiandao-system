# -*- coding: utf-8 -*-
"""[#87 试点] speech_emotion_ser 真实数据端到端有效性契约测试。

固化 P1052 监督 SER 接线路径的可回归证据（活性链：真实数据 -> 标准
TrainableComponent -> 单优化器 -> loss 真降/acc 真升），fail-closed：
真实数据缺失/非有限/降级即失败，禁止 randn/合成/回放，禁止以"有输出"冒充有效。
数据目录被 .gitignore 忽略，无真实数据时本测试 skip（而非伪造通过）。
"""
import psutil
import pytest
import torch

from common.L4_1_models.sensory.variants.audio_models import AudioEncoder
from common.L4_1_models.sensory.speech_emotion_dataset import load_speech_emotion
from common.L4_1_models.sensory.speech_emotion_trainable import SpeechEmotionTrainable

CHANCE = 1.0 / 6.0
PER_CLASS = 28
EPOCHS = 6
BS = 32


def _load_or_skip():
    encoder = AudioEncoder(enable_ser=True)
    try:
        mels, labels, _ = load_speech_emotion(encoder)
    except (FileNotFoundError, RuntimeError):
        pytest.skip("真实 SER 数据目录缺失，禁止合成占位")
    assert torch.isfinite(mels).all()
    # 固定小子集（每类确定性抽样），控制测试时长；设备跟随默认（与数据源一致）
    keep = []
    for y in sorted(labels.unique().tolist()):
        idx = torch.nonzero(labels == y, as_tuple=False).squeeze(1)
        keep.append(idx[:PER_CLASS])
    sel = torch.cat(keep)
    return encoder, mels[sel], labels[sel]


def test_ser_pilot_real_training_effective():
    # capabilities 硬件检测会把默认设备设为 xpu（Arc 可用）；本试点固定 CPU，
    # 与 test_e2e_training 等既有测试一致，避免数据(cpu)与新建索引(xpu)设备错配
    torch.set_default_device("cpu")
    torch.manual_seed(2026)
    encoder, mels, labels = _load_or_skip()
    n = mels.size(0)
    g = torch.Generator(device=mels.device).manual_seed(2026)
    perm = torch.randperm(n, generator=g, device=mels.device)
    n_test = int(round(n * 0.2))
    test_idx, train_idx = perm[:n_test], perm[n_test:]

    component = SpeechEmotionTrainable(encoder)
    optimizer = torch.optim.Adam(component.parameters(), lr=1e-3)

    def one_epoch(idx):
        component.train()
        total = 0.0
        cnt = 0
        for i in range(0, len(idx), BS):
            b = idx[i:i + BS]
            r = component.train_step(
                {"mels": mels[b], "emotion_labels": labels[b]}, 0
            )
            assert r.metrics["degraded"] == 0.0, "训练出现降级，数据/装配异常"
            optimizer.zero_grad()
            r.loss.backward()
            optimizer.step()
            total += float(r.loss.detach()) * len(b)
            cnt += len(b)
        return total / cnt

    first = one_epoch(train_idx)
    for _ in range(EPOCHS - 1):
        last = one_epoch(train_idx)

    # 测试集精度（真实标签）
    component.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(test_idx), BS):
            b = test_idx[i:i + BS]
            r = component.train_step(
                {"mels": mels[b], "emotion_labels": labels[b]}, 0
            )
            assert r.metrics["degraded"] == 0.0
            correct += int((r.logits.argmax(-1) == labels[b]).sum())
    test_acc = correct / len(test_idx)

    assert first > last, f"训练 loss 未下降: {first:.4f} -> {last:.4f}"
    assert (first - last) / first >= 0.05, "loss 降幅不足，不构成有效证据"
    assert test_acc > CHANCE, f"测试精度 {test_acc:.4f} 未超过随机水平 {CHANCE:.4f}"
    assert psutil.virtual_memory().percent <= 65.0, "规则W 内存红线被突破"
