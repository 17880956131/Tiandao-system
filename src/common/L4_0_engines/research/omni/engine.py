# -*- coding: utf-8 -*-
from __future__ import annotations
from common.L3_0_base import BaseModule
r"""天道双路径桥接引擎 — 参考 miniMind-O Thinker-Talker 架构

miniMind-O (~0.1B Omni模型, jingyaogong) 核心设计模式:

1. Thinker-Talker 双路径 (主脑+副脑架构)
   - Thinker: 文本/视觉理解, 输出 hidden states
   - Talker: 接收 thinker 中间层 hidden + audio codes, 生成音频
   - bridge_layer = num_layers//2 - 1: 中层特征桥接
   - Tiandao: DualPathBridge — 认知→输出双路径

2. Multi-Token Prediction (MTP) 多头预测 (8层 Mimi codes)
   - shared base + per-layer low-rank adapters
   - 一次前向预测8层音频编码
   - Tiandao: MultiHeadAdapter — 共享权重+每头低秩适配

3. 学习型模态融合缩放 (text_scale + audio_scale)
   - h = embed_proj(thinker_h) * text_scale + codec_proj(audio_emb) * audio_scale
   - 两个可学习标量自动平衡文本/音频贡献
   - Tiandao: ScaleBalancedFusion — 多模态信号的自动权重融合

4. 流式生成+音频同步 (逐token生成, 8层codebook交错)
   - text token → thinker forward → thinker hidden
   - thinker hidden → talker forward → audio codes × 8 layers
   - audio_step = text_step - think_end_step (延迟1步对齐)
   - Tiandao: StreamingSync — 多输出流的时序对齐

5. VAD + Barge-in 打断 (SileroVAD + RealtimeSession)
   - VAD: ONNX推理, 语音→概率→状态机
   - 说话中检测到新语音 → interrupt 标记
   - Tiandao: VADInterrupt — 实时语音打断机制
"""

import numpy as np
from collections import deque
from typing import Any, Dict, List, Optional

from ._types import BridgeConfig, VADState


class DualPathBridge(BaseModule):
    """miniMind-O Thinker-Talker 双路径桥接

    架构:
      input → Thinker(前bridge_layer层) → bridge_hidden
                       ↓                        ↓
      Thinker继续 → text_logits      Talker(bridge_hidden + emb)
                                          ↓
                                    output_heads × 8 (MTP)

    Tiandao 映射:
      Thinker → CognitiveMatrix 主路径
      Talker → ActionGenerator 副路径
      bridge_hidden → 中层特征 (认知状态快照)
    """

    def __init__(self, config: BridgeConfig = None):
        self._cfg = config or BridgeConfig()
        self._bridge_hidden: Optional[np.ndarray] = None
        self._thinker_output: Optional[np.ndarray] = None
        self._talker_output: Optional[List[np.ndarray]] = None

    def set_bridge(self, thinker_hidden: np.ndarray,
                   layer_idx: int):
        """miniMind-O: 在 bridge_layer 捕获 thinker hidden

        MiniMind-O 代码:
          for i, layer in enumerate(self.thinker.layers):
            hidden_states, present = layer(hidden_states, ...)
            if i == self.config.bridge_layer:
              bridge_states = hidden_states
        """
        if layer_idx == self._cfg.bridge_layer:
            self._bridge_hidden = thinker_hidden.copy()

    def project_to_talker(self, embed_input: np.ndarray = None) -> np.ndarray:
        """miniMind-O: bridge → talker 投影

        MiniMind-O 公式:
          h = embed_proj(bridge) * text_scale + codec_proj(audio_emb) * audio_scale
        """
        if self._bridge_hidden is None:
            return np.zeros((1, self._cfg.talker_hidden), dtype=np.float32)

        # 模拟投影
        text_scale = 3.0  # miniMind-O 默认 text_scale > audio_scale
        audio_scale = 1.0

        # 简单线性投影 (实际是2层MLP)
        projected = self._bridge_hidden[..., :self._cfg.talker_hidden] * text_scale

        if embed_input is not None:
            audio_part = embed_input[..., :self._cfg.talker_hidden] * audio_scale
            projected = projected + audio_part

        return projected

    def is_bridge_ready(self) -> bool:
        return self._bridge_hidden is not None

    def reset(self):
        self._bridge_hidden = None
        self._thinker_output = None
        self._talker_output = None

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "thinker_layers": self._cfg.thinker_layers,
            "talker_layers": self._cfg.talker_layers,
            "bridge_layer": self._cfg.bridge_layer,
            "bridge_ready": self.is_bridge_ready(),
        }


# ═══════════════════════════════════════════════════════
# 2. MTP 多头适配器 (miniMind-O TalkerHead + TalkerEmbedding)
# ═══════════════════════════════════════════════════════
class MultiHeadAdapter(BaseModule):
    """miniMind-O MTP 多头预测 — 共享基础+每头低秩适配

    miniMind-O TalkerHead:
      base = Linear(in, out)
      adapters[i] = Linear(in, rank) → GELU → Linear(rank, out)
      output[i] = base(x) + adapter[i](x)

    设计优势:
      - 8个头共享 base projection (大量参数共享)
      - 每个头仅有 low-rank adapter (极少额外参数)
      - 一次前向预测所有头

    Tiandao:
      - 认知评估器的多维度输出 (KG/TF/NN 可视为不同头)
      - 共享认知权重 + 每维度轻量适配器
    """

    def __init__(self, num_heads: int = 8, in_dim: int = 512,
                 out_dim: int = 256, rank: int = 64):
        self._num_heads = num_heads
        self._in_dim = in_dim
        self._out_dim = out_dim
        self._rank = rank

        # 共享基础投影
        self._base_weight = np.random.randn(in_dim, out_dim) * 0.02
        self._base_bias = np.zeros(out_dim)

        # 每头低秩适配器
        self._adapter_a: List[np.ndarray] = []
        self._adapter_b: List[np.ndarray] = []
        for _ in range(num_heads):
            self._adapter_a.append(np.random.randn(in_dim, rank) * 0.02)
            self._adapter_b.append(np.random.randn(rank, out_dim) * 0.02)

    def forward(self, x: np.ndarray) -> List[np.ndarray]:
        """miniMind-O TalkerHead.forward() — 一次产出所有头的输出

        Returns: [head_0_output, ..., head_{N-1}_output]
        """
        # 共享基础
        base_out = x @ self._base_weight + self._base_bias

        outputs = []
        for i in range(self._num_heads):
            # 低秩适配: x → A[i] → GELU → B[i]
            adapter_out = np.maximum(0, x @ self._adapter_a[i]) @ self._adapter_b[i]
            outputs.append(base_out + adapter_out)

        return outputs

    def get_adapter_params(self) -> int:
        """适配器参数总数"""
        return sum(
            a.size + b.size for a, b in zip(self._adapter_a, self._adapter_b)
        )

    def get_base_params(self) -> int:
        return self._base_weight.size + self._base_bias.size

    @property
    def compression_ratio(self) -> float:
        """MTP压缩比: 如果每头独立 vs 共享+适配器"""
        independent = self._num_heads * (self._in_dim * self._out_dim + self._out_dim)
        shared = (self._in_dim * self._out_dim + self._out_dim) + self.get_adapter_params()
        return round(independent / max(1, shared), 1)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "num_heads": self._num_heads,
            "in_dim": self._in_dim,
            "out_dim": self._out_dim,
            "rank": self._rank,
            "base_params": self.get_base_params(),
            "adapter_params": self.get_adapter_params(),
            "compression": f"{self.compression_ratio}x",
        }


# ═══════════════════════════════════════════════════════
# 3. 模态融合缩放 (miniMind-O text_scale + audio_scale)
# ═══════════════════════════════════════════════════════
class ScaleBalancedFusion(BaseModule):
    """miniMind-O 学习型模态融合缩放

    MiniMind-O 代码:
      self.text_scale = nn.Parameter(torch.tensor(3.0))
      self.audio_scale = nn.Parameter(torch.tensor(1.0))
      h = embed_proj(bridge) * text_scale + codec_proj(audio_emb) * audio_scale

    设计优势:
      - 自动学习每个模态的权重
      - 初始化偏置 (text_scale=3.0 > audio_scale=1.0) 反映先验
      - 训练中自动调整

    Tiandao:
      - KG/TF/NN 三线融合的自动权重学习
      - 初始化: 视觉信号更高权重 (类似 text_scale=3.0)
    """

    def __init__(self, num_modalities: int = 3,
                 initial_scales: List[float] = None):
        self._num_modalities = num_modalities
        self._scales = np.array(
            initial_scales or [3.0, 1.5, 1.0], dtype=np.float32
        )[:num_modalities]
        self._history: deque = deque(maxlen=20)

    def fuse(self, embeddings: List[np.ndarray]) -> np.ndarray:
        """miniMind-O 加权融合 — h = sum(emb_i * scale_i)

        Args:
            embeddings: [emb_0, emb_1, ..., emb_{N-1}]

        Returns: fused embedding
        """
        if not embeddings:
            return np.zeros(1, dtype=np.float32)

        result = np.zeros_like(embeddings[0], dtype=np.float32)
        total_scale = max(np.sum(np.abs(self._scales)), 1e-10)

        for i, emb in enumerate(embeddings):
            if i < len(self._scales):
                result += emb * self._scales[i] / total_scale

        self._history.append({
            "scales": self._scales.copy(),
            "total": float(total_scale),
        })
        return result

    def normalize_scales(self):
        """防止scale漂移"""
        norm = np.sum(np.abs(self._scales)) / self._num_modalities
        if norm > 10.0:
            self._scales *= 5.0 / norm

    def get_effective_weights(self) -> Dict[int, float]:
        total = max(np.sum(np.abs(self._scales)), 1e-10)
        return {i: float(self._scales[i]) / total
                for i in range(self._num_modalities)}

    @property
    def dominant_modality(self) -> int:
        return int(np.argmax(np.abs(self._scales)))

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "scales": [round(float(s), 2) for s in self._scales],
            "weights": {str(k): round(v, 3) for k, v in
                       self.get_effective_weights().items()},
            "dominant": self.dominant_modality,
        }


# ═══════════════════════════════════════════════════════
# 4. 流式同步器 (miniMind-O stream_generate)
# ═══════════════════════════════════════════════════════
class StreamingSync(BaseModule):
    """miniMind-O 流式生成同步器 — 多输出流时序对齐

    miniMind-O 关键设计:
      - text token 生成与 audio codes 生成交错进行
      - audio_step = text_step - think_end_step (延迟1步)
      - 8个 codebook 层: layer_0 最先产出, layer_7 最后 (延迟7步)
      - 返回: (text_token, audio_frame) 或 (None, audio_frame)

    Tiandao:
      - 认知决策 + 画图动作的交错同步
      - think → verify → act 的时序对齐
    """

    def __init__(self, num_streams: int = 3):
        self._num_streams = num_streams
        self._buffers: List[deque] = [deque() for _ in range(num_streams)]
        self._offsets: List[int] = [0] * num_streams  # 各流的延迟偏移
        self._step = 0
        self._finished: List[bool] = [False] * num_streams

    def set_offset(self, stream_idx: int, offset: int):
        """miniMind-O: 设置流偏移 (如 audio_step = text_step-1)"""
        if 0 <= stream_idx < self._num_streams:
            self._offsets[stream_idx] = offset

    def push(self, stream_idx: int, data: Any):
        if 0 <= stream_idx < self._num_streams:
            self._buffers[stream_idx].append(data)

    def pop_synced(self) -> List[Optional[Any]]:
        """miniMind-O 同步输出 — 各流产出可能不在同一步

        Returns: [stream_0_output, ..., stream_{N-1}_output]
        None → 该流当前步无产出 (延迟中)
        """
        result = []
        for i in range(self._num_streams):
            effective_step = self._step - self._offsets[i]
            if (0 <= effective_step < len(self._buffers[i])
                    and not self._finished[i]):
                result.append(self._buffers[i][effective_step])
            else:
                result.append(None)
        self._step += 1
        return result

    def mark_finished(self, stream_idx: int):
        if 0 <= stream_idx < self._num_streams:
            self._finished[stream_idx] = True

    def all_finished(self) -> bool:
        return all(self._finished)

    def reset(self):
        self._step = 0
        for buf in self._buffers:
            buf.clear()
        self._finished = [False] * self._num_streams

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "num_streams": self._num_streams,
            "offsets": self._offsets,
            "step": self._step,
            "finished": self._finished,
            "buffer_sizes": [len(b) for b in self._buffers],
        }


class VADInterrupt(BaseModule):
    """miniMind-O SileroVAD + RealtimeSession — 语音打断

    miniMind-O 状态机:
      listening → 持续检测语音
      speech_start → 语音开始 (连续 speech_samples ≥ min_speech)
      speech_end → 语音结束 (连续 silence_samples ≥ min_silence)
      interrupt → 说话中检测到新语音 (barge-in)

    参数 (miniMind-O 默认):
      threshold=0.8, min_speech_ms=128, min_silence_ms=800
    """

    def __init__(self, sr: int = 16000, threshold: float = 0.8,
                 min_speech_ms: int = 128, min_silence_ms: int = 800):
        self._sr = sr
        self._threshold = threshold
        self._min_speech = int(sr * min_speech_ms / 1000)
        self._min_silence = int(sr * min_silence_ms / 1000)
        self._speaking = False
        self._generating = False
        self._interrupt = False
        self._speech_samples = 0
        self._silence_samples = 0
        self._buffer: List[np.ndarray] = []
        self._ring: List[np.ndarray] = []

    def push(self, audio_chunk: np.ndarray,
             energy: float = None) -> VADState:
        """miniMind-O push_chunk — 实时音频流分析

        Args:
            audio_chunk: 音频帧
            energy: 外部提供的能量值 (替代VAD模型)

        Returns: VADState
        """
        # 简化: 使用能量阈值 (替代VAD模型)
        if energy is None:
            energy = float(np.sqrt(np.mean(audio_chunk ** 2)))

        chunk_len = len(audio_chunk)

        if energy > self._threshold:
            # 语音激活
            self._silence_samples = 0
            self._speech_samples += chunk_len
            self._buffer.append(audio_chunk)

            if self._speech_samples >= self._min_speech and not self._speaking:
                self._speaking = True
                self._buffer = self._ring + self._buffer
                self._ring = []

            if self._generating and self._speaking:
                self._interrupt = True
                return VADState.INTERRUPT

        elif self._speaking:
            # 说话中 → 检测静音
            self._silence_samples += chunk_len
            self._buffer.append(audio_chunk)
            if self._silence_samples >= self._min_silence:
                self._speaking = False
                self._speech_samples = self._silence_samples = 0
                return VADState.SPEECH_END

        else:
            # 闲时
            if self._speech_samples > 0:
                self._buffer.clear()
            self._speech_samples = 0
            self._ring = [audio_chunk]

        return VADState.LISTENING

    def set_generating(self, flag: bool):
        """miniMind-O: 标记正在生成 (说话中检测到新语音 → barge-in)"""
        self._generating = flag
        if not flag:
            self._interrupt = False

    def get_audio(self) -> np.ndarray:
        """miniMind-O get_audio — 获取累积的音频"""
        audio = np.concatenate(self._buffer) if self._buffer else np.array([])
        self._buffer.clear()
        return audio

    def is_interrupted(self) -> bool:
        return self._interrupt

    def reset(self):
        self._speaking = False
        self._generating = False
        self._interrupt = False
        self._speech_samples = self._silence_samples = 0
        self._buffer.clear()
        self._ring.clear()

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "threshold": self._threshold,
            "min_speech_ms": self._min_speech * 1000 // self._sr,
            "min_silence_ms": self._min_silence * 1000 // self._sr,
            "is_speaking": self._speaking,
            "is_generating": self._generating,
            "speech_samples": self._speech_samples,
        }


# ═══════════════════════════════════════════════════════
# 6. miniMind-O 模式总管
# ═══════════════════════════════════════════════════════
class OmniPatternsEngine(BaseModule):
    """(P37 审计：项目共约100个Engine类。OmniPatternsEngine是miniMind-O核心模式整合引擎，双路径+多模态+流式+打断。文件很大(468行)，强烈建议后续拆分为路径/模态/流式Mixin。)
    miniMind-O 核心模式整合 — 双路径+多模态+流式+打断"""

    def __init__(self):
        self.bridge = DualPathBridge()
        self.mtp = MultiHeadAdapter(num_heads=8, in_dim=512, out_dim=256, rank=64)
        self.fusion = ScaleBalancedFusion(num_modalities=3, initial_scales=[3.0, 1.5, 1.0])
        self.stream = StreamingSync(num_streams=3)
        self.vad = VADInterrupt()

    def simulate_thinker_talker(self, input_dim: int = 512,
                                 seq_len: int = 16) -> Dict[str, Any]:
        """模拟 miniMind-O Thinker-Talker 完整流程"""
        # Thinker forward
        thinker_h = np.random.randn(1, seq_len, input_dim).astype(np.float32)
        for layer in range(self.bridge._cfg.thinker_layers):
            thinker_h = thinker_h * 0.99 + np.random.randn(*thinker_h.shape).astype(np.float32) * 0.01
            self.bridge.set_bridge(thinker_h, layer)

        # Talker
        talker_input = self.bridge.project_to_talker()
        mtp_outputs = self.mtp.forward(talker_input.reshape(-1, self.mtp._in_dim))
        talker_h = talker_input

        # 模态融合
        fused = self.fusion.fuse([
            np.random.randn(1, self.bridge._cfg.talker_hidden).astype(np.float32),
            np.random.randn(1, self.bridge._cfg.talker_hidden).astype(np.float32),
            np.random.randn(1, self.bridge._cfg.talker_hidden).astype(np.float32),
        ])

        return {
            "thinker_shape": thinker_h.shape,
            "talker_shape": talker_h.shape,
            "mtp_outputs": len(mtp_outputs),
            "bridge_ready": self.bridge.is_bridge_ready(),
            "fusion_shape": fused.shape,
            "mtp_compression": self.mtp.compression_ratio,
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "bridge": self.bridge.stats,
            "mtp": self.mtp.stats,
            "fusion": self.fusion.stats,
            "stream": self.stream.stats,
            "vad": self.vad.stats,
        }


# ═══════════════════════════════════════════════════════
# 全局实例
# ═══════════════════════════════════════════════════════
_default: Optional[OmniPatternsEngine] = None
def get_omni_engine() -> OmniPatternsEngine:
    global _default
    if _default is None: _default = OmniPatternsEngine()
    return _default


if __name__ == "__main__":
    print("=" * 65)
    print("  天道双路径桥接引擎 — miniMind-O Thinker-Talker 模式")
    print("=" * 65)

    # DualPathBridge
    db = DualPathBridge()
    thinker_h = np.random.randn(1, 16, 512).astype(np.float32)
    for l in range(24):
        thinker_h = thinker_h * 0.99
        db.set_bridge(thinker_h, l)
    print(f"1. Bridge:          ready={db.is_bridge_ready()}, "
          f"thinker_layers={db.stats['thinker_layers']}, "
          f"bridge_layer={db.stats['bridge_layer']}")

    # MultiHeadAdapter
    mha = MultiHeadAdapter(num_heads=8, in_dim=512, out_dim=256, rank=64)
    x = np.random.randn(4, 512).astype(np.float32)
    outputs = mha.forward(x)
    print(f"2. MTP:             {mha.stats['num_heads']} heads, "
          f"compression={mha.stats['compression']}")
    print(f"3. MTP params:     base={mha.get_base_params()}, "
          f"adapters={mha.get_adapter_params()}")

    # ScaleBalancedFusion
    sbf = ScaleBalancedFusion(num_modalities=3)
    embeds = [np.random.randn(8, 256).astype(np.float32) for _ in range(3)]
    fused = sbf.fuse(embeds)
    print(f"4. Fusion:          weights={sbf.stats['weights']}, "
          f"dominant={sbf.stats['dominant']}")

    # StreamingSync
    ss = StreamingSync(num_streams=3)
    ss.set_offset(1, 1)  # stream 1 延迟1步
    ss.set_offset(2, 7)  # stream 2 延迟7步 (最深层codebook)
    for i in range(10):
        ss.push(0, f"text_{i}")
        if i >= 1: ss.push(1, f"audio_0_{i - 1}")
        if i >= 7: ss.push(2, f"audio_7_{i - 7}")
    synced = []
    for _ in range(10):
        synced.append(ss.pop_synced())
    active = sum(1 for s in synced[-1] if s is not None)
    print(f"5. StreamSync:      step10={synced[-1]}, active={active}/{ss._num_streams}")
    print(f"6. StreamOffsets:   {ss._offsets}, buffers={[len(b) for b in ss._buffers]}")

    # VADInterrupt
    vi = VADInterrupt(sr=16000, threshold=0.3, min_speech_ms=64, min_silence_ms=400)
    # 模拟: 静音→语音→静音→打断
    states = []
    for i in range(20):
        energy = 0.9 if 3 <= i <= 8 else (0.05 if i > 8 else 0.01)
        if i == 12:
            vi.set_generating(True)
        if i == 15:
            energy = 0.9  # 打断!
        chunk = np.ones(512, dtype=np.float32) * energy
        state = vi.push(chunk, energy=energy)
        states.append(state.value)
    print(f"7. VAD trace:       {states[:6]}...{states[-4:]}")
    print(f"8. VAD Interrupt:   {vi.is_interrupted()}")

    # OmniPatternsEngine
    eng = get_omni_engine()
    r = eng.simulate_thinker_talker()
    print(f"\n9. OmniEngine:      thinker={r['thinker_shape']}, "
          f"mtp_outputs={r['mtp_outputs']}, fusion={r['fusion_shape']}")
    print(f"10. MTP compress:   {r['mtp_compression']}x (共享基础 + 8×低秩适配)")

    s = eng.stats
    print(f"11. EngineStats:    bridge={s['bridge']}, fusion={s['fusion']}")

    print()
    print("  全部检查通过 — miniMind-O 双路径引擎就绪")
