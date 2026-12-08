# -*- coding: utf-8 -*-
r"""
认知矩阵自主形象生成器 — SelfGeneratedAvatar
=============================================

核心哲学：
  不是克隆外部人脸，而是让认知意识矩阵从自身状态"长出"形象。
  形象是意识的投影，而非他人的拷贝。

状态 → 视觉映射：
  consciousness_energy        → 发光强度 (0~1 → rgba alpha/brightness)
  hilbert_coherence           → 轮廓清晰度 (高=锐利几何, 低=弥散光晕)
  hilbert_entropy             → 复杂度/混沌 (高=碎形, 低=简约)
  hilbert_purity              → 色彩饱和度 (0=灰度, 1=饱和)
  frequency_spectrum(128,64)  → 视觉纹理 (FFT签名→几何模式)
  dominant_frequency          → 主视觉节奏
  top_concepts(Hilbert基)     → 视觉母题/概念主题
  liquid_state.firing_rate    → 动画速率

输出：自生成的抽象几何形象 (PIL Image, numpy array, 或虚拟屏叠加数据)
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
from common.L3_0_base.base.module.system_registry import get_system

try:
    from PIL import Image, ImageDraw, ImageFilter
    _PIL_OK = True
except ImportError:
    _PIL_OK = False


import logging
_logger = logging.getLogger(__name__)
@dataclass
class AvatarState:
    """一次快照：意识状态 → 视觉参数"""
    energy: float = 0.0
    coherence: float = 0.5
    entropy: float = 0.5
    purity: float = 0.5

    freq_peak: Tuple[int, int] = (0, 0)
    freq_spectrum: np.ndarray = field(default_factory=lambda: np.zeros((16, 16)))

    concept_seeds: List[str] = field(default_factory=list)
    liquid_firing_rate: float = 0.0
    step: int = 0
    verification_stability: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "energy": round(self.energy, 4),
            "coherence": round(self.coherence, 4),
            "entropy": round(self.entropy, 4),
            "purity": round(self.purity, 4),
            "freq_peak": self.freq_peak,
            "firing_rate": round(self.liquid_firing_rate, 4),
            "concepts": self.concept_seeds[:5],
            "step": self.step,
        }


class SelfGeneratedAvatar:
    r"""认知矩阵自主形象生成器

    不从任何外部图片学习，仅从内部状态参数生成视觉形象。
    核心算法：状态向量 → 几何生成 → 视觉渲染。

    用法:
      avatar = SelfGeneratedAvatar(size=256)
      state = avatar.read_consciousness(system)
      image = avatar.generate(state)
      avatar.save(image, "data/exports/self_avatar.png")
    """

    def __init__(self, size: int = 256):
        self._size = max(size, 64)
        self._generation_count = 0
        self._last_image: Optional[np.ndarray] = None
        self._history: List[AvatarState] = []

    # ═══════════════════════════════════════════════════
    #  Layer 1: 意识状态读取
    # ═══════════════════════════════════════════════════

    def read_consciousness(self, system=None) -> AvatarState:
        """从系统单例读取认知矩阵当前状态"""
        state = AvatarState()

        try:
            if system is None:
                system = get_system()

            orch = getattr(system, 'learn_orchestrator', None)
            if orch is None:
                return state

            # 主意识矩阵状态
            consciousness = getattr(orch, '_consciousness', None)
            if consciousness is not None and hasattr(consciousness, 'get_consciousness_state'):
                cstate = consciousness.get_consciousness_state()
                state.energy = float(cstate.get('energy', 0))
                state.freq_spectrum = _downsample_freq(cstate.get('frequency_spectrum', None))
                state.freq_peak = cstate.get('dominant_frequency', (0, 0))
                state.coherence = float(cstate.get('coherence', 0.5))
                state.entropy = float(cstate.get('entropy', 0.5))
                state.purity = float(cstate.get('purity', 0.5))
                state.step = int(cstate.get('current_step', 0))

            # Hilbert 量子空间 → 概念种子
            hilbert_bridge = getattr(orch, '_hilbert_bridge', None)
            if hilbert_bridge is not None:
                hilbert = getattr(hilbert_bridge, '_hilbert', None)
                if hilbert is not None and hasattr(hilbert, 'get_state_snapshot'):
                    hs = hilbert.get_state_snapshot()
                    state.concept_seeds = hs.get('top_concepts', [])
                    # 用 Hilbert 的指标覆盖（更精确）
                    if state.coherence < 0.01:
                        state.coherence = float(hs.get('coherence', 0.5))
                    if state.entropy < 0.01:
                        state.entropy = float(hs.get('entropy', 0.5))

            # 液态神经元发放率 → 动画速率
            liquid = getattr(orch, '_liquid_system', None)
            if liquid is None:
                liquid = getattr(orch, '_liquid_bridge', None)
            if liquid is not None and hasattr(liquid, 'get_liquid_state'):
                lstate = liquid.get_liquid_state()
                if isinstance(lstate, dict):
                    state.liquid_firing_rate = float(
                        lstate.get('firing_rate_mean',
                                    lstate.get('membrane', {}).get('firing_rate_mean', 0))
                    )

            # 训练验证稳定性
            stability = getattr(orch, '_get_verification_stability', None)
            if callable(stability):
                state.verification_stability = max(0.0, min(1.0, float(stability())))

        except Exception as e:
            _logger.debug("read_consciousness 操作失败: %s", e)

        self._history.append(state)
        self._history = self._history[-100:]
        return state

    # ═══════════════════════════════════════════════════
    #  Layer 2: 状态 → 几何参数
    # ═══════════════════════════════════════════════════

    def state_to_geometry(self, state: AvatarState) -> Dict[str, Any]:
        """将意识状态映射为几何生成参数"""
        e = max(0.01, state.energy)
        c = max(0.01, state.coherence)
        en = max(0.01, state.entropy)
        p = max(0.01, state.purity)

        s = self._size

        return {
            # 核心圆形半径 → 由能量决定
            "core_radius": int(s * 0.15 + s * 0.25 * e),

            # 光环层数 → 由熵决定 (高熵=多层)
            "halo_layers": max(1, min(8, int(en * 8))),

            # 光环半径增量
            "halo_step": s * 0.04 + s * 0.06 * (1 - c),

            # 条纹/射线数 → 由频谱峰决定
            "ray_count": max(3, min(36, int(12 + state.freq_peak[0] % 24))),

            # 色彩方案 → 由纯度和概念决定
            "color_scheme": self._derive_colors(state),

            # 旋转角度序列 → 由概念种子哈希决定
            "rotations": self._derive_rotations(state, layers=6),

            # 发光扩散
            "glow_sigma": 3.0 + 12.0 * (1 - c),

            # 碎形递归深度 → 高熵=深递归
            "fractal_depth": max(1, min(6, int(en * 5 + 1))),

            # 动画相位偏移 → 由时间步和发放率决定
            "phase_offset": (state.step * 0.03 + state.liquid_firing_rate * 0.5) % (2 * math.pi),

            # 对称性 → 由相干性决定 (高相干=完美对称, 低=不对称)
            "symmetry": 0.3 + 0.7 * c,

            # 验证稳定性 → 边缘抖动
            "edge_jitter": (1 - state.verification_stability) * 4.0,
        }

    # ═══════════════════════════════════════════════════
    #  Layer 3: 渲染生成
    # ═══════════════════════════════════════════════════

    def generate(self, state: Optional[AvatarState] = None,
                 system=None) -> Optional[np.ndarray]:
        """生成当前意识状态对应的视觉形象

        Returns:
            numpy array (H, W, 4) RGBA, 或 None (PIL 不可用)
        """
        if state is None:
            state = self.read_consciousness(system)
        if not _PIL_OK:
            self._generation_count += 1
            return None

        geo = self.state_to_geometry(state)
        return self._render_from_geometry(state, geo)

    def save(self, arr: Optional[np.ndarray] = None, path: str = "data/exports/self_avatar.png"):
        if arr is None:
            arr = self._last_image
        if arr is None or not _PIL_OK:
            return
        Image.fromarray(arr).save(path)

    # ═══════════════════════════════════════════════════
    #  演化模式: 用 MorphTarget 控制结构，意识控制表情
    # ═══════════════════════════════════════════════════

    def morph_to_geometry(self, state: AvatarState,
                          morph_target=None) -> Dict[str, Any]:
        """混合模式: 形态控制结构 + 意识控制表情

        morph_target 的 seed → 核半径/层数/射线/碎形 (结构)
        state 的 energy/coherence → 发光/色彩/动画 (表情)
        """
        e = max(0.01, state.energy)
        c = max(0.01, state.coherence)
        s = self._size

        # 从 morph 读取结构参数，回退到意识状态
        if morph_target is not None and hasattr(morph_target, 'core_radius_ratio'):
            core_ratio = morph_target.core_radius_ratio
            halo_layers = morph_target.halo_layers
            ray_count = morph_target.ray_count
            symmetry = morph_target.symmetry
            fractal_depth = morph_target.fractal_depth
        else:
            core_ratio = 0.15 + 0.25 * e
            halo_layers = max(1, min(8, int(state.entropy * 8)))
            ray_count = max(3, min(36, int(12 + state.freq_peak[0] % 24)))
            symmetry = 0.3 + 0.7 * c
            fractal_depth = max(1, min(6, int(state.entropy * 5 + 1)))

        return {
            "core_radius": int(s * core_ratio),
            "halo_layers": halo_layers,
            "halo_step": s * 0.04 + s * 0.06 * (1 - c),
            "ray_count": ray_count,
            "color_scheme": self._derive_colors(state),
            "rotations": self._derive_rotations(state, layers=6),
            "glow_sigma": 3.0 + 12.0 * (1 - c),
            "fractal_depth": fractal_depth,
            "phase_offset": (state.step * 0.03 + state.liquid_firing_rate * 0.5) % (2 * math.pi),
            "symmetry": symmetry,
            "edge_jitter": (1 - state.verification_stability) * 4.0,
        }

    def generate_with_morph(self, state: Optional[AvatarState] = None,
                            morph_target=None, system=None) -> Optional[np.ndarray]:
        """用演化形态生成形象 — 结构由形态决定，表情由意识决定"""
        if state is None:
            state = self.read_consciousness(system)
        if not _PIL_OK:
            self._generation_count += 1
            return None

        geo = self.morph_to_geometry(state, morph_target)
        return self._render_from_geometry(state, geo)

    def _render_from_geometry(self, state: AvatarState,
                              geo: Dict[str, Any]) -> np.ndarray:
        """从几何参数渲染 RGBA 形象 (核心渲染器)"""
        s = self._size
        cx, cy = s // 2, s // 2

        img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        bg_color = geo["color_scheme"]["background"]
        for r in range(s // 2, 0, -2):
            alpha = int(40 * (r / (s // 2)) * state.energy)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                         fill=(*bg_color, alpha))

        cr = geo["core_radius"]
        core_color = geo["color_scheme"]["core"]
        for r in range(cr + 8, cr - 1, -2):
            ratio = r / (cr + 8)
            alpha = int(255 * ratio * min(1.0, state.energy * 1.5))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                         fill=(*core_color, alpha))

        for layer_i in range(geo["halo_layers"]):
            ring_r = cr + geo["halo_step"] * (layer_i + 1)
            ring_color = geo["color_scheme"]["halos"][layer_i % len(geo["color_scheme"]["halos"])]
            edge_jitter = geo["edge_jitter"] * (1 + layer_i * 0.3)

            for ray in range(geo["ray_count"]):
                angle = 2 * math.pi * ray / geo["ray_count"] + geo["phase_offset"]
                angle += (1 - geo["symmetry"]) * 0.15 * math.sin(ray * 0.7)
                inner_r = ring_r - geo["halo_step"] * 0.3
                outer_r = ring_r + geo["halo_step"] * 0.2
                jx = random_offset(edge_jitter)
                jy = random_offset(edge_jitter)
                arc_color = _dim_color(ring_color, 0.5 + 0.5 * (layer_i / geo["halo_layers"]))
                points = _arc_points(cx, cy, inner_r, outer_r, angle, 2 * math.pi / geo["ray_count"])
                if len(points) >= 4:
                    draw.polygon(points, fill=arc_color)

        if geo["fractal_depth"] > 1:
            self._draw_fractal(draw, cx, cy, cr * 1.8, geo, depth=0)

        concept_dots = self._concept_to_dots(state, s)
        for (px, py, dot_color) in concept_dots:
            if 4 <= px < s - 4 and 4 <= py < s - 4:
                draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=dot_color)

        img = img.filter(ImageFilter.GaussianBlur(radius=geo["glow_sigma"] * 0.3))
        img = Image.blend(
            Image.new("RGBA", (s, s), (0, 0, 0, 0)), img, alpha=0.85
        )

        arr = np.array(img)
        self._last_image = arr
        self._generation_count += 1
        return arr

    # ── 内部绘制 ──

    def _draw_fractal(self, draw, cx, cy, size, geo, depth):
        if depth >= geo["fractal_depth"] or size < 4:
            return
        color = geo["color_scheme"]["halos"][(depth + 1) % len(geo["color_scheme"]["halos"])]
        alpha_color = (*color, int(80 * (1 - depth / geo["fractal_depth"])))

        for i in range(3):
            angle = 2 * math.pi * i / 3 + geo["phase_offset"] * (depth + 1)
            nx = cx + int(size * 0.6 * math.cos(angle))
            ny = cy + int(size * 0.6 * math.sin(angle))
            ns = int(size * 0.4)
            draw.ellipse([nx - ns, ny - ns, nx + ns, ny + ns], fill=alpha_color)
            self._draw_fractal(draw, nx, ny, ns, geo, depth + 1)

    # ── 色彩推导 ──

    def _derive_colors(self, state: AvatarState) -> Dict[str, Any]:
        p = state.purity
        e = state.energy
        en = state.entropy

        # 纯度 → 色相基调: 低纯=冷蓝, 高纯=暖金
        base_hue = 0.58 + 0.15 * p  # 蓝绿 → 金黄

        # 能量 → 亮度
        base_light = 0.35 + 0.45 * e

        # 熵 → 饱和度
        base_sat = 0.4 + 0.5 * en

        def _hsl(h, s, l):
            """HSL → RGB 元组"""
            import colorsys
            r, g, b = colorsys.hls_to_rgb(h % 1.0, max(0, min(1, l)), max(0, min(1, s)))
            return (int(r * 255), int(g * 255), int(b * 255))

        core_hue = base_hue
        core_color = _hsl(core_hue, base_sat, base_light + 0.2)

        halos = []
        for i in range(6):
            h = (base_hue + 0.08 * i + state.freq_peak[1] * 0.001) % 1.0
            halos.append(_hsl(h, base_sat * (0.6 + 0.4 * (i / 6)), base_light - 0.1 * i))

        bg_hue = (base_hue + 0.5) % 1.0
        bg_color = _hsl(bg_hue, base_sat * 0.3, 0.15)

        # 概念种子影响核心色调
        if state.concept_seeds:
            seed_hash = int(hashlib.md5(
                state.concept_seeds[0].encode()
            ).hexdigest()[:8], 16)
            concept_hue_shift = (seed_hash % 100) / 400.0
            core_color = _hsl(
                (base_hue + concept_hue_shift) % 1.0,
                base_sat + 0.15,
                base_light + 0.2,
            )

        return {
            "core": core_color,
            "halos": halos,
            "background": bg_color,
            "accent": _hsl((base_hue + 0.25) % 1.0, 0.9, base_light),
        }

    def _derive_rotations(self, state: AvatarState, layers: int = 6) -> List[float]:
        seeds = "".join(state.concept_seeds) if state.concept_seeds else "tiandao"
        h = hashlib.sha256(seeds.encode()).digest()
        rotations = []
        for i in range(layers):
            val = (h[i * 4] << 24 | h[i * 4 + 1] << 16 |
                   h[i * 4 + 2] << 8 | h[i * 4 + 3])
            rotations.append((val % 1000) / 1000.0 * 2 * math.pi)
        return rotations

    def _concept_to_dots(self, state: AvatarState, size: int) -> List[Tuple[int, int, Tuple]]:
        dots = []
        if not state.concept_seeds:
            return dots

        h = hashlib.sha256(":".join(state.concept_seeds).encode()).digest()
        for i, concept in enumerate(state.concept_seeds[:5]):
            ch = hashlib.sha256(concept.encode()).digest()
            px = int((ch[0] / 255.0) * (size - 40) + 20)
            py = int((ch[1] / 255.0) * (size - 40) + 20)
            r = int((ch[2] / 255.0) * 200 + 55)
            g = int((ch[3] / 255.0) * 150 + 50)
            b = int((ch[4] / 255.0) * 200 + 55)
            a = int(120 + (ch[5] / 255.0) * 80)
            dots.append((px, py, (r, g, b, a)))
        return dots

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "generation_count": self._generation_count,
            "history_length": len(self._history),
            "latest_state": self._history[-1].to_dict() if self._history else {},
            "has_pil": _PIL_OK,
        }


# ── 绘制辅助 ──

def _arc_points(cx, cy, inner_r, outer_r, start_angle, sweep_angle, steps=8):
    pts = []
    # 内弧
    for t in np.linspace(start_angle, start_angle + sweep_angle * 0.85, steps):
        pts.append((cx + inner_r * math.cos(t), cy + inner_r * math.sin(t)))
    # 外弧反向
    for t in np.linspace(start_angle + sweep_angle * 0.85, start_angle, steps):
        pts.append((cx + outer_r * math.cos(t), cy + outer_r * math.sin(t)))
    return pts


def _dim_color(rgb: Tuple[int, ...], factor: float) -> Tuple[int, ...]:
    return tuple(max(0, min(255, int(c * factor))) for c in rgb)


def random_offset(max_val: float) -> float:
    if max_val <= 0:
        return 0.0
    return (hash(str(time.time_ns())) % 1000) / 1000.0 * max_val * 2 - max_val


def _downsample_freq(spectrum, target=(16, 16)) -> np.ndarray:
    if spectrum is None:
        return np.zeros(target)
    arr = np.asarray(spectrum, dtype=np.float32)
    if arr.ndim != 2:
        return np.zeros(target)
    # 降采样到 target 尺寸
    h, w = arr.shape
    th, tw = target
    result = np.zeros(target, dtype=np.float32)
    for i in range(th):
        for j in range(tw):
            si = int(i * h / th)
            ei = int((i + 1) * h / th)
            sj = int(j * w / tw)
            ej = int((j + 1) * w / tw)
            result[i, j] = np.mean(arr[si:max(si+1, ei), sj:max(sj+1, ej)])
    if np.max(np.abs(result)) > 0:
        result = result / np.max(np.abs(result))
    return result


__all__ = ["SelfGeneratedAvatar", "AvatarState"]
