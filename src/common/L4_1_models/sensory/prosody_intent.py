# -*- coding: utf-8 -*-
# ⚠️ [P360] 训练孤岛警告：本文件包含独立训练循环（backward/optimizer.step）
# 所有训练必须通过 WholeBrainTrainingEngine 统一计算图
# 独立训练循环已废弃，应迁移为 TrainableComponent.train_step() 接口
# 详见：docs/validation/P145_独立模块与训练孤岛根治方案.md
"""[P117-P3] 韵律意图头 — 从语音韵律特征预测意图，与文本I头融合

设计原理（借鉴人脑听觉双流假说）：
  - 腹侧流（What通路）：文本内容 → 四头Transformer I头 → 文本意图分布
  - 背侧流（Where/How通路）：韵律特征 → 韵律意图头 → 韵律意图分布
  - 融合：文本意图 + 韵律意图 → 联合意图分布

核心洞察：同样的文字，不同韵律表达不同意图。
  "好的" + 升调 → 疑问/不确定
  "好的" + 降调 → 肯定/同意
  "好的" + 快速 → 急切/不耐烦
  "好的" + 慢速 → 犹豫/不情愿

韵律特征：
  - pitch contour：F0基频随时间变化（升调/降调/平调）
  - energy contour：能量随时间变化（强调/轻柔）
  - speaking rate：语速（快/慢/正常）
  - 韵律统计：均值/方差/范围/斜率/拐点

架构：
  音频波形 → 韵律特征提取(3×T) → 1D卷积(局部模式) → 全局池化 → Linear → 20类意图分布

融合：
  joint = α * text_intent + (1-α) * prosody_intent
  α可配置，默认0.6（文本为主，韵律为辅）

零第三方权重，纯自训练。
"""
from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

# [P1052-批5] 移除未使用的 AudioEncoder 导入（本文件 head 自建 conv、不依赖它），
# 砍掉冗余重导入链。

logger = logging.getLogger(__name__)

# 与四头Transformer I头一致的20类意图
DEFAULT_INTENT_CATEGORIES = [
    "query_weather", "query_time", "query_fact", "query_status",
    "device_control", "set_alarm", "create_reminder", "play_media",
    "send_message", "make_call", "navigate", "calculate",
    "translate", "summarize", "search_info", "greeting",
    "confirmation", "negation", "request_info", "unknown",
]


class ProsodyFeatureExtractor:
    """韵律特征提取器 — 从音频波形提取pitch/energy/rate时间序列

    模拟脑干听觉通路对韵律特征的并行提取。
    """

    def __init__(self, sample_rate: int = 16000, n_frames: int = 100):
        self.sample_rate = sample_rate
        self.n_frames = n_frames

    def extract_pitch_contour(self, waveform: np.ndarray) -> np.ndarray:
        """提取F0基频轮廓（时间序列）

        用自相关法逐帧估计F0，无语音帧填0。
        """
        frame_len = int(self.sample_rate * 0.04)  # 40ms
        hop = int(self.sample_rate * 0.02)        # 20ms
        if len(waveform) < frame_len:
            return np.zeros(self.n_frames, dtype=np.float32)

        pitches = []
        for i in range(0, len(waveform) - frame_len, hop):
            frame = waveform[i:i + frame_len].astype(np.float32)
            energy = np.sqrt(np.mean(frame ** 2))
            if energy < 0.01:
                pitches.append(0.0)
                continue
            frame = frame - frame.mean()
            corr = np.correlate(frame, frame, mode='full')[len(frame)-1:]
            min_lag = self.sample_rate // 400
            max_lag = self.sample_rate // 80
            if max_lag >= len(corr):
                max_lag = len(corr) - 1
            if min_lag >= max_lag:
                pitches.append(0.0)
                continue
            peak_idx = np.argmax(corr[min_lag:max_lag]) + min_lag
            if corr[peak_idx] > 0.3 * corr[0]:
                pitches.append(self.sample_rate / peak_idx)
            else:
                pitches.append(0.0)

        # 重采样到n_frames
        if len(pitches) == 0:
            return np.zeros(self.n_frames, dtype=np.float32)
        pitches = np.array(pitches, dtype=np.float32)
        indices = np.linspace(0, len(pitches) - 1, self.n_frames)
        return np.interp(indices, np.arange(len(pitches)), pitches).astype(np.float32)

    def extract_energy_contour(self, waveform: np.ndarray) -> np.ndarray:
        """提取能量轮廓（时间序列，RMS能量）"""
        frame_len = int(self.sample_rate * 0.04)
        hop = int(self.sample_rate * 0.02)
        if len(waveform) < frame_len:
            return np.zeros(self.n_frames, dtype=np.float32)

        energies = []
        for i in range(0, len(waveform) - frame_len, hop):
            frame = waveform[i:i + frame_len].astype(np.float32)
            energies.append(np.sqrt(np.mean(frame ** 2)))

        if len(energies) == 0:
            return np.zeros(self.n_frames, dtype=np.float32)
        energies = np.array(energies, dtype=np.float32)
        # 归一化
        max_e = energies.max() + 1e-8
        energies = energies / max_e
        indices = np.linspace(0, len(energies) - 1, self.n_frames)
        return np.interp(indices, np.arange(len(energies)), energies).astype(np.float32)

    def extract_rate_contour(self, waveform: np.ndarray) -> np.ndarray:
        """提取语速轮廓（基于过零率的时间序列）

        过零率高 → 语速快/辅音多；过零率低 → 语速慢/元音多。
        """
        frame_len = int(self.sample_rate * 0.04)
        hop = int(self.sample_rate * 0.02)
        if len(waveform) < frame_len:
            return np.zeros(self.n_frames, dtype=np.float32)

        rates = []
        for i in range(0, len(waveform) - frame_len, hop):
            frame = waveform[i:i + frame_len].astype(np.float32)
            # 过零率
            zcr = np.mean(np.abs(np.diff(np.sign(frame)))) / 2
            rates.append(zcr)

        if len(rates) == 0:
            return np.zeros(self.n_frames, dtype=np.float32)
        rates = np.array(rates, dtype=np.float32)
        max_r = rates.max() + 1e-8
        rates = rates / max_r
        indices = np.linspace(0, len(rates) - 1, self.n_frames)
        return np.interp(indices, np.arange(len(rates)), rates).astype(np.float32)

    def extract(self, waveform: np.ndarray) -> np.ndarray:
        """提取完整韵律特征

        Returns:
            (3, n_frames) float32数组：[pitch, energy, rate]
        """
        pitch = self.extract_pitch_contour(waveform)
        energy = self.extract_energy_contour(waveform)
        rate = self.extract_rate_contour(waveform)
        return np.stack([pitch, energy, rate], axis=0).astype(np.float32)

    def extract_stats(self, waveform: np.ndarray) -> np.ndarray:
        """提取韵律统计特征（全局，用于辅助）

        Returns:
            (12,) float32：每维的均值/方差/范围/斜率
        """
        features = self.extract(waveform)  # (3, T)
        stats = []
        for i in range(3):
            f = features[i]
            stats.extend([
                f.mean(),
                f.std(),
                f.max() - f.min(),
                np.polyfit(np.arange(len(f)), f, 1)[0] if len(f) > 1 else 0.0,
            ])
        return np.array(stats, dtype=np.float32)


class ProsodyIntentHead(nn.Module):
    """韵律意图头 — 从韵律特征序列预测意图分布

    架构：(3, T) → Conv1d(局部韵律模式) → 全局池化 → Linear → num_intents
    """

    def __init__(self, num_intents: int = 20, n_frames: int = 100,
                 hidden_dim: int = 64):
        super().__init__()
        self.num_intents = num_intents
        self.n_frames = n_frames

        # 1D卷积提取局部韵律模式（如升调、重音、停顿）
        self.conv_layers = nn.Sequential(
            nn.Conv1d(3, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pooling = nn.AdaptiveAvgPool1d(1)

        # 统计特征辅助
        self.stats_projection = nn.Sequential(
            nn.Linear(12, 32),
            nn.ReLU(),
        )

        # 意图分类头
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_intents),
        )

        self.feature_extractor = ProsodyFeatureExtractor(n_frames=n_frames)

    def forward(self, prosody_features: torch.Tensor,
                stats: Optional[torch.Tensor] = None) -> torch.Tensor:
        """前向传播

        Args:
            prosody_features: (B, 3, T) 韵律特征序列
            stats: (B, 12) 韵律统计特征（可选）

        Returns:
            (B, num_intents) 意图分布logits
        """
        x = self.conv_layers(prosody_features)  # (B, hidden, T)
        x = self.pooling(x).squeeze(-1)         # (B, hidden)

        if stats is not None:
            s = self.stats_projection(stats)     # (B, 32)
            x = torch.cat([x, s], dim=-1)        # (B, hidden+32)
        else:
            x = torch.cat([x, torch.zeros(x.size(0), 32, device=x.device)], dim=-1)

        return self.classifier(x)                # (B, num_intents)

    def predict(self, waveform: np.ndarray) -> Dict[str, Any]:
        """从波形预测意图（推理接口）

        Returns:
            {'intent': str, 'intent_probs': dict, 'intent_id': int}
        """
        features = self.feature_extractor.extract(waveform)  # (3, T)
        stats = self.feature_extractor.extract_stats(waveform)  # (12,)

        feat_tensor = torch.from_numpy(features).unsqueeze(0).float()
        stats_tensor = torch.from_numpy(stats).unsqueeze(0).float()

        self.eval()
        with torch.no_grad():
            logits = self.forward(feat_tensor, stats_tensor)
            probs = F.softmax(logits, dim=-1)[0].numpy()

        intent_id = int(np.argmax(probs))
        categories = DEFAULT_INTENT_CATEGORIES[:self.num_intents]
        return {
            'intent': categories[intent_id],
            'intent_id': intent_id,
            'intent_probs': {categories[i]: float(probs[i]) for i in range(len(categories))},
            'top3': [(categories[i], float(probs[i])) for i in np.argsort(-probs)[:3]],
        }


class TextProsodyIntentFusion:
    """文本意图与韵律意图融合

    双流假说的工程实现：
      - 文本意图（腹侧流）：四头Transformer I头输出
      - 韵律意图（背侧流）：ProsodyIntentHead输出
      - 融合：加权平均 / 门控融合 / 置信度加权

    融合策略：
      1. weighted: joint = α * text + (1-α) * prosody
      2. confidence: 按各自最大概率加权
      3. gated: 学习门控权重（需训练）
    """

    def __init__(self, alpha: float = 0.6, strategy: str = "weighted",
                 num_intents: int = 20):
        self.alpha = alpha
        self.strategy = strategy
        self.num_intents = num_intents
        self.categories = DEFAULT_INTENT_CATEGORIES[:num_intents]

    def fuse(self, text_intent: np.ndarray,
             prosody_intent: np.ndarray) -> Dict[str, Any]:
        """融合文本意图和韵律意图

        Args:
            text_intent: (num_intents,) 文本意图分布
            prosody_intent: (num_intents,) 韵律意图分布

        Returns:
            {'joint': np.ndarray, 'intent': str, 'text_intent': str,
             'prosody_intent': str, 'agreement': float}
        """
        text_intent = np.asarray(text_intent, dtype=np.float32).flatten()
        prosody_intent = np.asarray(prosody_intent, dtype=np.float32).flatten()

        # 确保长度一致
        n = min(len(text_intent), len(prosody_intent), self.num_intents)
        text_intent = text_intent[:n]
        prosody_intent = prosody_intent[:n]

        if self.strategy == "weighted":
            joint = self.alpha * text_intent + (1 - self.alpha) * prosody_intent
        elif self.strategy == "confidence":
            text_conf = text_intent.max()
            prosody_conf = prosody_intent.max()
            total = text_conf + prosody_conf + 1e-8
            w_text = text_conf / total
            w_prosody = prosody_conf / total
            joint = w_text * text_intent + w_prosody * prosody_intent
        else:  # weighted default
            joint = self.alpha * text_intent + (1 - self.alpha) * prosody_intent

        # 归一化
        joint = joint / (joint.sum() + 1e-8)

        text_id = int(np.argmax(text_intent))
        prosody_id = int(np.argmax(prosody_intent))
        joint_id = int(np.argmax(joint))

        # 一致性：文本和韵律是否预测同一意图
        agreement = float(text_intent[prosody_id]) if prosody_id < len(text_intent) else 0.0

        return {
            'joint': joint,
            'intent': self.categories[joint_id] if joint_id < len(self.categories) else f"intent_{joint_id}",
            'intent_id': joint_id,
            'text_intent': self.categories[text_id] if text_id < len(self.categories) else f"intent_{text_id}",
            'prosody_intent': self.categories[prosody_id] if prosody_id < len(self.categories) else f"intent_{prosody_id}",
            'agreement': agreement,
            'text_probs': text_intent,
            'prosody_probs': prosody_intent,
        }


# ══════════════════════════════════════════════════════════════
# 自训练脚本
# ══════════════════════════════════════════════════════════════

def _sapi_synthesize(text: str, rate: int = 0, output_path: str = None) -> Optional[str]:
    """TTS合成wav（[P398] 委托 OSAL，跨平台）"""
    if output_path is None:
        output_path = tempfile.mktemp(suffix=".wav")
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    try:
        from common.L3_0_base.os_abstraction import get_os_adapter
        ok = get_os_adapter().text_to_speech(text, output_path, rate=rate)
        if ok and os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
            return output_path
    except Exception as e:
        logger.warning("_sapi_synthesize 执行失败: %s", e)
    return None


def _load_wav(path: str, target_sr: int = 16000) -> Optional[np.ndarray]:
    """加载wav"""
    try:
        import wave
        with wave.open(path, 'rb') as wf:
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
            sr = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
        if sampwidth == 2:
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        if sr != target_sr:
            ratio = target_sr / sr
            new_len = int(len(data) * ratio)
            indices = np.linspace(0, len(data) - 1, new_len)
            data = np.interp(indices, np.arange(len(data)), data)
        return data.astype(np.float32)
    except Exception as e:
        logger.warning("_load_wav 执行失败: %s", e)
        return None


def generate_prosody_intent_corpus(
    cache_dir: str = "data/prosody_intent/corpus",
) -> List[Dict[str, Any]]:
    """生成韵律意图语料

    设计：不同意图用不同的韵律模式表达。
    意图→韵律映射：
      - query_* (疑问)：升调，句末pitch上升，rate中等
      - confirmation (肯定)：降调，pitch下降，rate正常
      - negation (否定)：降调，energy高，rate偏慢
      - greeting (问候)：平调，energy中等，rate正常
      - request_info (请求)：升调，rate偏快
      - device_control (指令)：降调，energy高，rate偏快
      - unknown：平调，rate随机
    """
    os.makedirs(cache_dir, exist_ok=True)

    # 意图→韵律参数映射（rate, pitch_mode, energy_level）
    intent_prosody = {
        "query_weather":   {"rate": 0,  "pitch_mode": "rising",  "energy": "medium"},
        "query_time":      {"rate": 1,  "pitch_mode": "rising",  "energy": "medium"},
        "query_fact":      {"rate": 0,  "pitch_mode": "rising",  "energy": "medium"},
        "query_status":    {"rate": 0,  "pitch_mode": "rising",  "energy": "medium"},
        "device_control":  {"rate": 2,  "pitch_mode": "falling", "energy": "high"},
        "set_alarm":       {"rate": 1,  "pitch_mode": "falling", "energy": "high"},
        "create_reminder": {"rate": 1,  "pitch_mode": "falling", "energy": "high"},
        "play_media":      {"rate": 2,  "pitch_mode": "falling", "energy": "high"},
        "send_message":    {"rate": 1,  "pitch_mode": "falling", "energy": "medium"},
        "make_call":       {"rate": 1,  "pitch_mode": "falling", "energy": "medium"},
        "navigate":        {"rate": 2,  "pitch_mode": "falling", "energy": "high"},
        "calculate":       {"rate": 0,  "pitch_mode": "flat",    "energy": "medium"},
        "translate":       {"rate": 0,  "pitch_mode": "flat",    "energy": "medium"},
        "summarize":       {"rate": -1, "pitch_mode": "flat",    "energy": "medium"},
        "search_info":     {"rate": 1,  "pitch_mode": "rising",  "energy": "medium"},
        "greeting":        {"rate": 0,  "pitch_mode": "flat",    "energy": "medium"},
        "confirmation":    {"rate": 0,  "pitch_mode": "falling", "energy": "medium"},
        "negation":        {"rate": -1, "pitch_mode": "falling", "energy": "high"},
        "request_info":    {"rate": 1,  "pitch_mode": "rising",  "energy": "medium"},
        "unknown":         {"rate": 0,  "pitch_mode": "flat",    "energy": "low"},
    }

    # 每个意图的示例句子
    intent_sentences = {
        "query_weather":   ["今天天气怎么样", "明天会下雨吗", "外面温度多少"],
        "query_time":      ["现在几点了", "今天星期几", "什么时候开会"],
        "query_fact":      ["地球有多大", "谁发明了电灯", "长城在哪里"],
        "query_status":    ["电脑还在运行吗", "文件下载完了吗", "系统状态如何"],
        "device_control":  ["打开窗户", "关掉灯光", "把空调调到26度"],
        "set_alarm":       ["明天早上7点叫我", "设置一个闹钟", "半小时后提醒我"],
        "create_reminder": ["记得买牛奶", "提醒我明天交报告", "记下这个电话号码"],
        "play_media":      ["放一首歌", "播放新闻", "来点音乐"],
        "send_message":    ["给张三发消息", "告诉他我晚点到", "发条微信给妈妈"],
        "make_call":       ["打个电话给李四", "呼叫王五", "接通客服"],
        "navigate":        ["导航到公司", "怎么去火车站", "最近的加油站在哪"],
        "calculate":       ["123加456等于多少", "算一下面积", "这个月花了多少钱"],
        "translate":       ["这句话用英语怎么说", "翻译成中文", "日文怎么讲"],
        "summarize":       ["总结一下这篇文章", "这段话什么意思", "概括一下重点"],
        "search_info":     ["查一下AI最新进展", "搜索附近的餐厅", "找一下相关资料"],
        "greeting":        ["你好", "早上好", "好久不见"],
        "confirmation":    ["好的没问题", "确认一下", "就这么定了"],
        "negation":        ["不是这样的", "我不同意", "别这么做"],
        "request_info":    ["请告诉我详情", "能解释一下吗", "我想了解更多"],
        "unknown":         ["嗯这个嘛", "让我想想", "不太确定"],
    }

    dataset = []
    print("=== 生成韵律意图语料 ===")

    for intent_idx, (intent, prosody) in enumerate(intent_prosody.items()):
        sentences = intent_sentences.get(intent, ["你好"])
        for sent_idx, sentence in enumerate(sentences):
            cache_file = os.path.join(cache_dir, f"{intent}_{sent_idx}.wav")

            if os.path.exists(cache_file) and os.path.getsize(cache_file) > 1000:
                waveform = _load_wav(cache_file)
            else:
                wav_path = _sapi_synthesize(
                    sentence, rate=prosody["rate"], output_path=cache_file
                )
                if wav_path is None:
                    continue
                waveform = _load_wav(wav_path)

            if waveform is None or len(waveform) < 1000:
                continue

            max_val = np.abs(waveform).max()
            if max_val > 0:
                waveform = waveform / max_val

            dataset.append({
                'waveform': waveform,
                'intent_id': intent_idx,
                'intent_name': intent,
                'text': sentence,
                'prosody_config': prosody,
            })

    print(f"语料生成完成: {len(dataset)} 条")
    intent_counts = {}
    for d in dataset:
        intent_counts[d['intent_name']] = intent_counts.get(d['intent_name'], 0) + 1
    print(f"意图分布: {len(intent_counts)} 类")
    return dataset


def train_prosody_intent(*args, **kwargs):
    """[P1052-批5] 已废弃：TTS 合成语料 + 自带优化器/backward/torch.save 的训练孤岛。

    合成 TTS 语料不构成真实能力证据，且本函数违反统一计算图与唯一保存入口约束。
    真实数据自监督闭环见：
      prosody_intent_reconstruction.ProsodyIntentReconstructionTrainable
    保存唯一走 weight_save_contract（.nshard + registry）。
    """
    import warnings as _w
    _w.warn(
        "train_prosody_intent 已废弃（TTS 孤岛 + torch.save）；真实闭环走 "
        "prosody_intent_reconstruction，保存走 weight_save_contract",
        DeprecationWarning, stacklevel=2,
    )
    raise RuntimeError(
        "train_prosody_intent 已停用；请改用 ProsodyIntentReconstructionTrainable"
    )


if __name__ == "__main__":
    print("=" * 60)
    print("[P117-P3] 韵律意图头自训练")
    print("=" * 60)

    dataset = generate_prosody_intent_corpus()

    if len(dataset) < 10:
        print("语料太少，无法训练")
        sys.exit(1)

    model = train_prosody_intent(
        dataset,
        epochs=50,
        batch_size=8,
        lr=1e-3,
        save_path="data/prosody_intent/prosody_intent_head.pt"
    )

    # 快速验证融合
    print("\n=== 融合验证 ===")
    fusion = TextProsodyIntentFusion(alpha=0.6, strategy="weighted")

    # 模拟文本意图和韵律意图
    text_intent = np.zeros(20, dtype=np.float32)
    text_intent[15] = 0.7  # greeting
    text_intent[16] = 0.2  # confirmation
    text_intent = text_intent / text_intent.sum()

    prosody_intent = np.zeros(20, dtype=np.float32)
    prosody_intent[16] = 0.6  # confirmation
    prosody_intent[15] = 0.3  # greeting
    prosody_intent = prosody_intent / prosody_intent.sum()

    result = fusion.fuse(text_intent, prosody_intent)
    print(f"  文本意图: {result['text_intent']}")
    print(f"  韵律意图: {result['prosody_intent']}")
    print(f"  融合意图: {result['intent']}")
    print(f"  一致性: {result['agreement']:.2%}")

    print("\n完成!")
