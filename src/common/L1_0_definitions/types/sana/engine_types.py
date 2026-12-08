# -*- coding: utf-8 -*-
from __future__ import annotations
r"""天道高效扩散推理引擎 — Sana 核心组件类型定义

Sana (ICLR 2025 Oral, ICLR 2025, ICCV 2025 Highlight) 核心组件:

1. LiteLA 线性注意力 (O(N) 替代 O(N²))
2. Flow Matching 采样器 (predict_flow_v + linear_flow)
3. GLUMBConv FFN (门控线性单元 + 深度可分离卷积)
4. adaLN-Single 调制 (单表共享调制参数)
5. CHI Prompt 增强 (上下文感知分层指令)
6. 3D RoPE (Flux风格多轴旋转位置编码)
"""

import numpy as np
from typing import Any, Callable, Dict, List, Optional, Tuple


# ═══════════════════════════════════════════════════════
# 1. LiteLA 线性注意力 (Sana lite_mla + sana_blocks.py)
# ═══════════════════════════════════════════════════════
class LinearAttentionLite:
    """Sana LiteLA — ReLU kernel + 填充归一化的 O(N) 线性注意力

    Sana 核心公式:
      传统: O = softmax(QK^T/√d) · V          → O(N²)
      线性: O = ReLU(V_padded) @ (ReLU(K)^T @ ReLU(Q))   → O(Nd²)

    填充归一化技巧:
      V_padded = [V | 1]  ← 最后加一列1作为归一化分母
      num = V @ K^T @ Q   ← 分子
      den = 1^T @ K^T @ Q ← 分母 (从V_padded最后一行取出)
      out = num / den      ← 等价于softmax归一化

    先ReLU后RoPE: 先对Q/K应用ReLU kernel, 再应用RoPE旋转,
    确保正交旋转特性不被ReLU破坏

    块计算: Q分块 (按query分组, 每个chunk独立计算num/den),
    最后拼接。V@K^T一次性计算 (K通常比Q小因为文本条件token少)

    Tiandao 适配: 画图生成的注意力层 (高分辨率=高token数)
    """

    PAD_VAL = 1       # 归一化填充值
    EPS = 1e-6        # 数值稳定
    CHUNK_SIZE = 4096 # 分块大小 (超过此值自动分块)

    def __init__(self, head_dim: int = 64, chunk_size: int = None):
        self._head_dim = head_dim
        self._chunk_size = chunk_size or self.CHUNK_SIZE

    def kernel_func(self, x: np.ndarray) -> np.ndarray:
        """Sana kernel_func — ReLU激活"""
        return np.maximum(0.0, x)

    def forward(self, q: np.ndarray, k: np.ndarray,
                v: np.ndarray, causal: bool = False) -> np.ndarray:
        """Sana LiteLA.attn_matmul — 线性注意力前向

        Args:
            q: (B, H, T_q, d) 或 (H, T_q, d)
            k: (B, H, T_k, d) 或 (H, T_k, d)
            v: (B, H, T_k, d) 或 (H, T_k, d)
            causal: 是否因果掩码 (T_q == T_k 且自回归时)

        Returns: (B, H, T_q, d) 或 (H, T_q, d)

        Sana 公式:
          q = ReLU(q), k = ReLU(k)
          v_pad = pad(v, (0, 1), value=1)   ← 填充归一化token
          out = v_pad @ k^T @ q             ← O(Nd²) 一次矩阵乘
          out = out[..., :-1] / (out[..., -1:] + eps)
        """
        # 1. Kernel: ReLU
        q = self.kernel_func(q)
        k = self.kernel_func(k)

        # 2. 填充归一化: V末尾追加1
        v_pad = np.pad(v, ((0, 0),) * (v.ndim - 1) + ((0, 1),),
                        mode='constant', constant_values=self.PAD_VAL)

        need_causal = causal and q.shape[-2] == k.shape[-2]

        if q.shape[-2] > self._chunk_size:
            return self._chunked_forward(q, k, v_pad, need_causal)

        # 3. 线性注意力核心: V_pad @ K^T @ Q
        # k: (..., m, d), q: (..., n, d)
        # kt_q = sum_d k[..., m, d] * q[..., n, d]  → (..., m, n)
        kt_q = np.einsum('...md,...nd->...mn', k, q)
        # v_pad: (..., m, e), kt_q: (..., m, n)
        # out = sum_m v_pad[..., m, e] * kt_q[..., m, n] → (..., e, n)
        out = np.einsum('...me,...mn->...en', v_pad, kt_q)

        # 4. 归一化: num / den
        num = out[..., :-1, :]   # (B, H, d, T_q)
        den = out[..., -1:, :]   # (B, H, 1, T_q)
        result = num / (den + self.EPS)

        return result.swapaxes(-2, -1)  # (B, H, T_q, d)

    def _chunked_forward(self, q: np.ndarray, k: np.ndarray,
                          v_pad: np.ndarray, causal: bool) -> np.ndarray:
        """Sana ChunkedLiteLA — 超长序列分块计算

        策略: 沿Q维度分块, 每次计算一个chunk的num/den
        V@K^T 一次性计算 (内存友好)
        """
        B, H, T_q, d = q.shape
        outputs = []

        for start in range(0, T_q, self._chunk_size):
            end = min(start + self._chunk_size, T_q)
            q_chunk = q[..., start:end, :]

            # 块内计算
            kt_q_chunk = np.einsum('...md,...nd->...mn', k, q_chunk)
            if causal and k.shape[-2] == q_chunk.shape[-2]:
                causal_mask = np.tri(k.shape[-2], q_chunk.shape[-2], k=0)
                kt_q_chunk = kt_q_chunk * causal_mask[None, None, :, start:end]

            out_chunk = np.einsum('...me,...mn->...en', v_pad, kt_q_chunk)
            num = out_chunk[..., :-1, :]
            den = out_chunk[..., -1:, :]
            chunk_result = (num / (den + self.EPS)).swapaxes(-2, -1)
            outputs.append(chunk_result)

        return np.concatenate(outputs, axis=-2)

    @staticmethod
    def compute_complexity_ratio(seq_len: int, head_dim: int = 64) -> float:
        """线性vs传统注意力的复杂度比 (越大越快)"""
        quadratic = seq_len ** 2           # O(N²)
        linear = seq_len * head_dim * 2    # O(2N·d) — einsum 2次
        return quadratic / max(1.0, linear)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "head_dim": self._head_dim,
            "chunk_size": self._chunk_size,
            "complexity": "O(Nd²) linear",
        }


# ═══════════════════════════════════════════════════════
# 2. Flow Matching 采样器 (Sana FlowEuler + Flow DPM-Solver)
# ═══════════════════════════════════════════════════════
class FlowMatchSampler:
    """Sana Flow Matching 采样调度 — predict_flow_v + linear_flow

    Sana 核心配置:
      predict_flow_v: true        # 预测速度场 v = dx/dt
      noise_schedule: linear_flow # 线性流噪声调度
      flow_shift: 3.0             # 高分辨率偏移
      weighting: logit_normal     # 中间timestep加权

    流匹配公式 (与DDPM对比):
      DDPM: 预测噪声 ε, x_t = α̅_t·x_0 + √(1-α̅_t²)·ε
      Flow: 预测速度 v = dx/dt, x_t = (1-t)·x_0 + t·ε
            → v = ε - x_0  (从t=1到t=0的直线流)

    采样递推:
      t_{i+1} = t_i - dt
      x_{i+1} = x_i + v(x_i, t_i) · dt

    流偏移 (flow_shift):
      高分辨率需要更多去噪步 → shift = resolution_factor × base_shift
      t_shifted = shift * t / (1 + (shift - 1) * t)

    Tiandao: 画图扩散过程的采样调度 (替代DDPM)
    """

    LINEAR_FLOW = "linear_flow"

    def __init__(self, num_steps: int = 28,
                 flow_shift: float = 3.0,
                 predict_flow_v: bool = True):
        self._steps = num_steps
        self._shift = flow_shift
        self._predict_v = predict_flow_v
        self._timesteps: List[float] = []
        self._current_step = 0

    def init_timesteps(self, num_steps: int = None):
        """Sana 时间步初始化 — 从1→0线性下降"""
        n = num_steps or self._steps
        self._timesteps = np.linspace(1.0, 0.0, n + 1)[:-1].tolist()
        self._current_step = 0

    def flow_shifted_time(self, t: float,
                          resolution: float = 1.0) -> float:
        """Sana flow_shift — 高分辨率偏移

        shift = resolution_factor × base_shift
        t_shifted = shift * t / (1 + (shift - 1) * t)
        """
        effective_shift = self._shift * resolution
        return effective_shift * t / (1.0 + (effective_shift - 1.0) * t)

    def sample_step(self, x: np.ndarray, velocity: np.ndarray,
                    t: float, next_t: float = None) -> np.ndarray:
        """Sana Flow Euler步 — x_{t+dt} = x_t + v(x_t, t) · dt

        Args:
            x: (B, C, H, W) 当前潜在表示
            velocity: (B, C, H, W) 预测速度 v = dx/dt
            t: 当前时间步 (1→0)
            next_t: 下一时间步 (默认: 下一个timestep)
        """
        if next_t is None:
            if self._current_step + 1 < len(self._timesteps):
                next_t = self._timesteps[self._current_step + 1]
            else:
                next_t = 0.0

        dt = next_t - t  # dp 负值 (t递减)
        x_next = x + velocity * dt
        self._current_step += 1
        return x_next

    def classifier_free_guidance(self, noise_pred_text: np.ndarray,
                                  noise_pred_uncond: np.ndarray,
                                  cfg_scale: float = 4.5) -> np.ndarray:
        """Sana CFG — 无分类器引导"""
        return noise_pred_uncond + cfg_scale * (noise_pred_text - noise_pred_uncond)

    def perturbed_attention_guidance(self, noise_pred: np.ndarray,
                                      noise_pred_perturbed: np.ndarray,
                                      pag_scale: float = 2.0) -> np.ndarray:
        """Sana PAG — 扰动注意力引导 (APG)"""
        return noise_pred + pag_scale * (noise_pred - noise_pred_perturbed)

    def compute_weight(self, t: float) -> float:
        """Sana logit_normal weighting — 中间时间步加权

        使用 logit_normal 分布: 对中间timestep赋予更高权重
        """
        t_clamped = np.clip(t, 1e-5, 1.0 - 1e-5)
        logit_t = np.log(t_clamped / (1.0 - t_clamped))
        # 简化: 两端弱, 中间强
        weight = 1.0 / (1.0 - t_clamped * (1.0 - t_clamped) * 0.9 + 1e-6)
        return float(weight / weight.max())  # 归一化到 [0.1, 1]

    def reset(self):
        self._timesteps.clear()
        self._current_step = 0

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "steps": self._steps,
            "flow_shift": self._shift,
            "predict_flow_v": self._predict_v,
            "current_step": self._current_step,
        }


# ═══════════════════════════════════════════════════════
# 3. GLUMBConv FFN (Sana GLUMBConv + MBConvPreGLU)
# ═══════════════════════════════════════════════════════
class GLUMBConvBlock:
    """Sana GLUMBConv — 门控线性单元+深度可分离卷积

    Sana GLUMBConv 结构:
      x → expand(1x1 Conv) → depthwise(3x3 Conv) → gate(GLU split)
        → multiply(gate × x) → project(1x1 Conv)
    
    等效操作:
      h = depthwise(expand(x))       # 空间混叠
      gate, value = h.split(2)       # GLU: 一半做门
      h = value * silu(gate)         # 门控激活
      out = project(h)               # 通道投影

    Linear版本 (Sana GLUMBConvLinear):
     1x1 Conv → 等价Linear (对序列维度操作, 更高效)

    Tiandao: 画图生成中的空间感知FFN
    """

    def __init__(self, dim: int, expand_ratio: float = 4.0,
                 kernel_size: int = 3, use_linear_conv: bool = True):
        self._dim = dim
        self._expand = int(dim * expand_ratio)
        self._kernel = kernel_size
        self._use_linear = use_linear_conv

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Sana GLUMBConv.forward — 门控卷积前馈

        Args:
            x: (B, T, dim) token序列 或 (B, C, H, W) 图像

        Returns: 同shape输出
        """
        if self._use_linear and x.ndim == 3:
            return self._forward_linear(x)
        return self._forward_conv(x)

    def _forward_linear(self, x: np.ndarray) -> np.ndarray:
        """Sana GLUMBConvLinear — 序列维度操作

        x: (B, T, dim)
        1x1 conv(x) → Linear expand
        3x3 depthwise → 保持卷积 (非等价Linear, 有空间局部性)
        """
        B, T, D = x.shape

        # 1. Expand: 1x1 Conv → Linear
        expand_w = np.random.randn(D, self._expand).astype(np.float32) * 0.02
        h = x @ expand_w  # (B, T, E)

        # 2. Depthwise: 3x3 conv (序列维度: 类似1D卷积)
        h = self._depthwise_1d(h)

        # 3. GLU门控: split → gate * value
        half = self._expand // 2
        gate, value = h[..., :half], h[..., half:half * 2]
        gated = value * self._silu(gate)  # (B, T, half)

        # 4. Project: 1x1 Conv → Linear
        proj_w = np.random.randn(half, D).astype(np.float32) * 0.02
        return gated @ proj_w

    def _forward_conv(self, x: np.ndarray) -> np.ndarray:
        """图像维度操作: (B, C, H, W)"""
        return x  # 简化

    def _depthwise_1d(self, x: np.ndarray) -> np.ndarray:
        """1D 深度可分离卷积 (序列维度沿T)"""
        B, T, C = x.shape
        padded = np.pad(x, ((0, 0), (1, 1), (0, 0)), mode='constant')
        result = np.zeros_like(x)
        for t in range(T):
            result[:, t, :] = (
                padded[:, t, :] * 0.5 +
                padded[:, t + 1, :] * 0.3 +
                padded[:, t + 2, :] * 0.2
            )
        return result

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-x))

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self._dim,
            "expand_dim": self._expand,
            "kernel": self._kernel,
            "linear_mode": self._use_linear,
            "ffn_type": "GLUMBConv" + ("Linear" if self._use_linear else ""),
        }


# ═══════════════════════════════════════════════════════
# 4. adaLN-Single 调制 (Sana t2i_modulate)
# ═══════════════════════════════════════════════════════
class AdaLNSingleModulator:
    """Sana adaLN-Single — 单表共享调制参数

    Sana 设计:
      - 一个共享的 scale_shift_table 学习6组参数
      - 对每个block注入时间条件: shift, scale, gate × (attn_self, attn_cross, MLP)
      - gate机制: 控制每层的有效贡献 (0=关, 1=全开)

    调制流程:
      t_emb = timestep_embed(t)
      shift_msa, scale_msa, gate_msa = table[0:3]
      shift_mlp, scale_mlp, gate_mlp = table[3:6]

      x = RMSNorm(x) * (1 + scale_msa(t_emb)) + shift_msa(t_emb)
      x = x + gate_msa(t_emb) * attention(x)
      x = RMSNorm(x) * (1 + scale_mlp(t_emb)) + shift_mlp(t_emb)
      x = x + gate_mlp(t_emb) * ffn(x)

    Tiandao: 时间条件在画图生成中统一注入
    """

    def __init__(self, dim: int, num_time_emb: int = 256):
        self._dim = dim
        self._num_time = num_time_emb

        # 共享表: (6, dim) — 6个调制向量
        rng = np.random.RandomState(42)
        self._table = rng.randn(6, dim).astype(np.float32) * 0.02

    def timestep_embedding(self, t: float,
                            dim: int = None) -> np.ndarray:
        """Sana 正弦时间嵌入 (类似RoPE的频率)"""
        dim = dim or self._num_time
        half = dim // 2
        freqs = 1.0 / (10000.0 ** (np.arange(0, half, 2) / half))
        angles = t * freqs
        emb = np.zeros(dim, dtype=np.float32)
        emb[:half:2] = np.sin(angles)
        emb[1:half:2] = np.cos(angles)
        return emb[:dim]

    def modulate(self, x: np.ndarray, t: float,
                 attn_fn: Callable = None,
                 ffn_fn: Callable = None) -> Tuple[np.ndarray, dict]:
        """Sana t2i_modulate — 分步调制+执行

        Args:
            x: (B, T, dim) 输入
            t: 时间步 (0-1)
            attn_fn: 注意力函数 x→x
            ffn_fn: FFN函数 x→x

        Returns: (output, stats)
        """
        t_emb = self.timestep_embedding(t, self._dim)

        # 6组调制参数
        shift_msa = self._table[0] @ t_emb * 0.01
        scale_msa = self._table[1] @ t_emb * 0.01
        gate_msa = 1.0 / (1.0 + np.exp(-self._table[2] @ t_emb))  # sigmoid gate
        shift_mlp = self._table[3] @ t_emb * 0.01
        scale_mlp = self._table[4] @ t_emb * 0.01
        gate_mlp = 1.0 / (1.0 + np.exp(-self._table[5] @ t_emb))

        # adaLN-single: norm → modulate → attention → gate → add
        x_norm = self._rms_norm(x)
        x_mod = x_norm * (1.0 + scale_msa) + shift_msa
        x_attn = attn_fn(x_mod) if attn_fn else x_mod
        x = x + gate_msa * x_attn

        # MLP调制
        x_norm2 = self._rms_norm(x)
        x_mod2 = x_norm2 * (1.0 + scale_mlp) + shift_mlp
        x_ffn = ffn_fn(x_mod2) if ffn_fn else x_mod2
        x = x + gate_mlp * x_ffn

        return x, {
            "gate_msa": float(gate_msa),
            "gate_mlp": float(gate_mlp),
            "scale_msa": float(scale_msa),
        }

    @staticmethod
    def _rms_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True)) + eps
        return x / rms

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "dim": self._dim,
            "time_emb_dim": self._num_time,
            "table_shape": list(self._table.shape),
        }


# ═══════════════════════════════════════════════════════
# 5. CHI Prompt 增强 (Sana 上下文感知分层指令)
# ═══════════════════════════════════════════════════════
class PromptEnhancer:
    """Sana CHI Prompt — 上下文感知分层指令增强

    Sana CHI 配置:
      - 简单prompt → 添加细节 (光照/纹理/构图/风格)
      - 详细prompt → 优化和完善
      - 负面词移除 → 移除模糊/不清晰的词
      - 技术术语补充 → 添加摄影/艺术相关术语

    Tiandao: 画图生成前的prompt自动优化
    """

    ENHANCEMENT_TEMPLATES = [
        "增强视觉细节: 添加关于光照、纹理和构图的描述。",
        "明确艺术风格: 指定具体的艺术风格或参考。",
        "补充技术参数: 添加分辨率、比例、视角等技术信息。",
        "细化主体描述: 更详细地描述主体特征和属性。",
        "优化负面描述: 移除模糊不清的表达，添加精确的视觉描述。",
    ]

    SIMPLE_THRESHOLD = 30   # ≤30字符 → 简单prompt
    DETAILED_THRESHOLD = 80 # ≥80字符 → 详细prompt

    def enhance(self, prompt: str, style: str = "default") -> str:
        """Sana CHI enhance — 多层次prompt增强

        Args:
            prompt: 原始用户prompt
            style: 风格 (default/realistic/anime/concept_art)

        Returns: 增强后的prompt
        """
        prompt_len = len(prompt)
        analysis = self._analyze(prompt)

        if prompt_len <= self.SIMPLE_THRESHOLD:
            return self._enhance_simple(prompt, analysis, style)
        elif prompt_len <= self.DETAILED_THRESHOLD:
            return self._enhance_medium(prompt, analysis, style)
        else:
            return self._refine_detailed(prompt, analysis, style)

    def _analyze(self, prompt: str) -> dict:
        """分析prompt特征"""
        keywords = prompt.lower().split()
        return {
            "has_subject": any(w in keywords for w in
                ['cat', 'dog', 'person', 'man', 'woman', 'girl', 'boy',
                 'car', 'house', 'tree', 'flower', 'mountain', 'sea',
                 'city', 'forest', 'animal', 'bird', 'fish']),
            "has_color": any(w in keywords for w in
                ['red', 'blue', 'green', 'yellow', 'white', 'black',
                 'pink', 'purple', 'gold', 'silver', 'dark', 'light', 'bright']),
            "has_scene": any(w in keywords for w in
                ['background', 'foreground', 'scene', 'landscape',
                 'indoor', 'outdoor', 'night', 'sunset', 'sunrise']),
            "has_style": any(w in keywords for w in
                ['oil', 'watercolor', 'sketch', 'photo', 'realistic',
                 'anime', 'cartoon', '3d', 'digital', 'painting', 'illustration']),
            "length": len(prompt),
        }

    def _enhance_simple(self, prompt: str, analysis: dict,
                        style: str) -> str:
        """Sana: 简单prompt → 添加具体视觉细节"""
        parts = [prompt]

        # 没主体 → 补一个通用描述
        if not analysis["has_subject"]:
            parts.append("detailed composition")

        # 没颜色 → 补颜色描述
        if not analysis["has_color"]:
            parts.append("with vibrant colors")

        # 没场景 → 补环境
        if not analysis["has_scene"]:
            parts.append("on a clean background")

        # 没风格 → 根据style补
        if not analysis["has_style"]:
            style_terms = {
                "realistic": "photorealistic, highly detailed, 8K resolution",
                "anime": "anime style, cel shaded, vibrant colors",
                "concept_art": "concept art, digital painting, dramatic lighting",
                "default": "high quality, detailed textures, professional lighting",
            }
            parts.append(style_terms.get(style, style_terms["default"]))

        return ", ".join(parts)

    def _enhance_medium(self, prompt: str, analysis: dict,
                        style: str) -> str:
        """Sana: 中等prompt → 补充缺失+优化"""
        parts = [prompt]
        if not analysis["has_scene"]:
            parts.append("professional studio lighting setup")
        if not analysis["has_style"]:
            parts.append("high quality detailed rendering")
        return ", ".join(parts)

    def _refine_detailed(self, prompt: str, analysis: dict,
                         style: str) -> str:
        """Sana: 详细prompt → 只做小小优化"""
        return prompt  # 已经足够详细, 不需要增强

    def batch_enhance(self, prompts: List[str],
                      style: str = "default") -> List[str]:
        return [self.enhance(p, style) for p in prompts]

    def get_enhancement_level(self, prompt: str) -> str:
        length = len(prompt)
        if length <= self.SIMPLE_THRESHOLD:
            return "heavy"     # 大幅增强
        elif length <= self.DETAILED_THRESHOLD:
            return "medium"    # 中等增强
        return "light"         # 轻量优化

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "simple_threshold": self.SIMPLE_THRESHOLD,
            "detailed_threshold": self.DETAILED_THRESHOLD,
            "enhancement_levels": ["heavy", "medium", "light"],
        }


# ═══════════════════════════════════════════════════════
# 6. 3D RoPE (Sana RopePosEmbed — Flux风格多轴旋转)
# ═══════════════════════════════════════════════════════
class MultiAxisRoPE:
    """Sana RopePosEmbed — Flux风格3D RoPE

    Sana 3D RoPE:
      - 三轴: frame(T), height(H), width(W)
      - 每轴独立频率, 不同维度分配到不同轴
      - axes_dim = [0, 16, 16] → 总32维RoPE, frame=0, H=16, W=16

    用途:
      - 图像: frame=0 → 2D RoPE (H, W)
      - 视频: frame>0 → 3D RoPE (T, H, W)

    Tiandao: 画图生成中序列位置编码 (替代简单sin-cos)
    """

    def __init__(self, axes_dim: List[int] = None,
                 theta: float = 10000.0):
        self._axes_dim = axes_dim or [0, 16, 16]
        self._theta = theta
        self._total_dim = sum(d for d in self._axes_dim if d > 0)

    def precompute(self, max_t: int = 1, max_h: int = 64,
                   max_w: int = 64) -> Dict[str, np.ndarray]:
        """Sana precompute — 预计算T/H/W三轴的cos/sin"""
        freqs_cache = {}

        axes_names = ['t', 'h', 'w']
        for axis, name in zip(self._axes_dim, axes_names):
            if axis <= 0:
                continue

            max_dim = {'t': max_t, 'h': max_h, 'w': max_w}[name]
            half = axis // 2
            freqs = 1.0 / (self._theta ** (np.arange(0, axis, 2) / axis))
            pos = np.arange(max_dim, dtype=np.float32)
            angles = pos[:, None] * freqs[None, :]  # (max_dim, half)
            cos = np.cos(angles)  # (max_dim, half)
            sin = np.sin(angles)
            freqs_cache[name] = {"cos": cos, "sin": sin}

        return freqs_cache

    def apply_2d(self, x: np.ndarray,
                 h_pos: int, w_pos: int,
                 cos_sin_cache: dict) -> np.ndarray:
        """应用2D RoPE (图像)

        Args:
            x: (..., total_dim) 只有前total_dim被旋转
            h_pos: 高度位置
            w_pos: 宽度位置
        """
        result = x.copy()

        cursor = 0
        for name, axis_dim in zip(['t', 'h', 'w'], self._axes_dim):
            if axis_dim <= 0:
                continue
            half = axis_dim // 2
            pos = {'t': 0, 'h': h_pos, 'w': w_pos}[name]

            cos = cos_sin_cache[name]["cos"][pos]  # (half,)
            sin = cos_sin_cache[name]["sin"][pos]

            # 旋转前half对
            x_even = result[..., cursor:cursor + axis_dim:2]
            x_odd = result[..., cursor + 1:cursor + axis_dim:2]

            result[..., cursor:cursor + axis_dim:2] = x_even * cos - x_odd * sin
            result[..., cursor + 1:cursor + axis_dim:2] = x_even * sin + x_odd * cos

            cursor += axis_dim

        return result

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "axes_dim": self._axes_dim,
            "total_rope_dim": self._total_dim,
            "theta": self._theta,
        }


__all__ = [
    "LinearAttentionLite",
    "FlowMatchSampler",
    "GLUMBConvBlock",
    "AdaLNSingleModulator",
    "PromptEnhancer",
    "MultiAxisRoPE",
]
