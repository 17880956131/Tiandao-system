import base64
import html
import math
import os
import struct
import time
import zlib
from typing import Any, Dict, List, Optional

import numpy as np

from common.L2_0_tools.tools_core.tool_base import ToolBase
_W = 800
_H = 600
_MARGIN = 40
_CENTER = (_W // 2, _H // 2)


import logging
_logger = logging.getLogger(__name__)
def _clamp(v, lo=0.0, hi=1.0):
    return float(max(lo, min(hi, v)))


def _lerp(a, b, t):
    return a + (b - a) * _clamp(t)


def _hsl_to_rgb(h, s, l):
    h = h % 360.0
    s = _clamp(s)
    l = _clamp(l)
    c = (1.0 - abs(2.0 * l - 1.0)) * s
    x = c * (1.0 - abs((h / 60.0) % 2.0 - 1.0))
    m = l - c / 2.0
    if h < 60:
        r, g, b = c, x, 0.0
    elif h < 120:
        r, g, b = x, c, 0.0
    elif h < 180:
        r, g, b = 0.0, c, x
    elif h < 240:
        r, g, b = 0.0, x, c
    elif h < 300:
        r, g, b = x, 0.0, c
    else:
        r, g, b = c, 0.0, x
    return int((r + m) * 255), int((g + m) * 255), int((b + m) * 255)


def _rgb_hex(r, g, b):
    return f"#{r:02x}{g:02x}{b:02x}"


class CognitiveViz(ToolBase):
    def __init__(self, width: int = _W, height: int = _H):
        self.width = width
        self.height = height
        self.cx = width // 2
        self.cy = height // 2

    def render_svg(self, agent_snapshot: Dict[str, Any]) -> str:
        ms = agent_snapshot.get("mental_state", {})
        concepts = agent_snapshot.get("concepts", {})
        memories = agent_snapshot.get("memory", [])
        tick = agent_snapshot.get("tick_count", 0)
        name = agent_snapshot.get("name", "?")
        personality = agent_snapshot.get("personality", {})

        energy = _clamp(float(ms.get("energy", 0.5)))
        curiosity = _clamp(float(ms.get("curiosity", 0.5)))
        trust = _clamp(float(ms.get("trust", 0.5)))
        attention = _clamp(float(ms.get("attention", 0.5)))
        fatigue = _clamp(float(ms.get("fatigue", 0.0)))

        bg_r, bg_g, bg_b = self._background_color(energy, fatigue)
        parts: List[str] = []

        parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" '
                     f'viewBox="0 0 {self.width} {self.height}" '
                     f'width="{self.width}" height="{self.height}">')

        parts.append(f'<rect width="{self.width}" height="{self.height}" '
                     f'fill="{_rgb_hex(bg_r, bg_g, bg_b)}"/>')

        parts.extend(self._render_memory_dots(memories, fatigue, curiosity))

        parts.extend(self._render_age_rings(tick, fatigue))

        if concepts:
            parts.extend(self._render_concept_shapes(concepts, energy, curiosity,
                                                       trust, fatigue))
        else:
            parts.extend(self._render_idle_pulse(energy, attention, fatigue))

        if attention > 0.3:
            parts.extend(self._render_attention_glow(attention, fatigue))

        parts.extend(self._render_legend(name, personality, energy, curiosity,
                                          trust, attention, fatigue, tick,
                                          len(concepts), len(memories)))

        parts.append('</svg>')
        return '\n'.join(parts)

    def _background_color(self, energy, fatigue):
        l = _lerp(0.08, 0.25, energy)
        s = _lerp(0.3, 0.6, energy)
        fatigue_fade = 1.0 - fatigue * 0.5
        r, g, b = _hsl_to_rgb(220.0, s * 0.3, l * fatigue_fade)
        return r, g, b

    def _render_memory_dots(self, memories, fatigue, curiosity):
        lines: List[str] = []
        n = len(memories)
        if n == 0:
            return lines
        dot_count = min(n * 3, 200)
        rng = np.random.RandomState(42)
        alpha = _clamp(1.0 - fatigue * 0.8, 0.2, 1.0)
        hue_base = 200.0 + curiosity * 160.0
        for i in range(dot_count):
            x = rng.randint(_MARGIN, self.width - _MARGIN)
            y = rng.randint(_MARGIN, self.height - _MARGIN)
            r = rng.uniform(1.0, 3.0)
            h = hue_base + rng.uniform(-30, 30)
            rgb = _hsl_to_rgb(h, 0.4, 0.5)
            lines.append(f'<circle cx="{x}" cy="{y}" r="{r:.1f}" '
                         f'fill="{_rgb_hex(*rgb)}" opacity="{alpha:.2f}"/>')
        return lines

    def _render_age_rings(self, tick, fatigue):
        lines: List[str] = []
        rings = min(tick // 5, 12)
        if rings == 0:
            return lines
        alpha_base = _clamp(1.0 - fatigue * 0.9, 0.1, 1.0)
        for i in range(rings):
            r = 120.0 + i * 18.0
            alpha = alpha_base * (0.3 + 0.7 * (i + 1) / rings)
            gray = int(200 * alpha)
            lines.append(f'<circle cx="{self.cx}" cy="{self.cy}" r="{r:.1f}" '
                         f'fill="none" stroke="{_rgb_hex(gray, gray, gray)}" '
                         f'stroke-width="1" opacity="{alpha:.2f}"/>')
        return lines

    def _render_concept_shapes(self, concepts, energy, curiosity, trust, fatigue):
        lines: List[str] = []
        items = list(concepts.items())
        items.sort(key=lambda x: x[1].get("activation_count", 0), reverse=True)
        n = min(len(items), 20)
        alpha = _clamp(1.0 - fatigue * 0.7, 0.3, 1.0)
        rng = np.random.RandomState(hash(tuple(sorted(concepts.keys()))) % (2**31))
        hue_center = _lerp(200.0, 20.0, trust)

        base_radius = _lerp(18.0, 45.0, energy)
        for i in range(n):
            name, info = items[i]
            count = info.get("activation_count", 1)
            angle = 2.0 * math.pi * i / n
            orbit = _lerp(50.0, 220.0, i / max(1, n - 1))
            x = self.cx + math.cos(angle) * orbit
            y = self.cy + math.sin(angle) * orbit
            r = base_radius + count * 2.0
            hue = hue_center + rng.uniform(-30.0 * curiosity, 30.0 * curiosity)
            sat = _lerp(0.4, 0.85, curiosity)
            light = _lerp(0.35, 0.65, energy)
            rgb = _hsl_to_rgb(hue, sat, light)

            label = html.escape(name[:6])
            if count <= 2:
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" '
                             f'fill="{_rgb_hex(*rgb)}" opacity="{alpha:.2f}"/>')
            elif count <= 5:
                pts = []
                for k in range(6):
                    a = 2.0 * math.pi * k / 6 - math.pi / 6
                    pts.append(f'{x + r * math.cos(a):.1f},{y + r * math.sin(a):.1f}')
                lines.append(f'<polygon points="{" ".join(pts)}" '
                             f'fill="{_rgb_hex(*rgb)}" opacity="{alpha:.2f}"/>')
            else:
                half = r * 0.7
                lines.append(f'<rect x="{x - half:.1f}" y="{y - half:.1f}" '
                             f'width="{half * 2:.1f}" height="{half * 2:.1f}" '
                             f'fill="{_rgb_hex(*rgb)}" opacity="{alpha:.2f}" '
                             f'rx="{half * 0.2:.1f}"/>')
            fs = max(8, int(r * 0.5))
            lines.append(f'<text x="{x:.1f}" y="{y + fs * 0.35:.1f}" '
                         f'text-anchor="middle" font-size="{fs}" '
                         f'fill="{_rgb_hex(255, 255, 255)}" '
                         f'opacity="{min(1.0, alpha * 1.2):.2f}">{label}</text>')
        return lines

    def _render_idle_pulse(self, energy, attention, fatigue):
        lines: List[str] = []
        alpha = _clamp(1.0 - fatigue * 0.6, 0.2, 1.0)
        pulse_r = 60.0 + attention * 40.0 + energy * 20.0
        for ring in range(3):
            r = pulse_r + ring * 25.0
            a = alpha * (0.5 - ring * 0.15)
            rgb = _hsl_to_rgb(210.0, 0.3, 0.5)
            lines.append(f'<circle cx="{self.cx}" cy="{self.cy}" r="{r:.1f}" '
                         f'fill="none" stroke="{_rgb_hex(*rgb)}" '
                         f'stroke-width="2" opacity="{max(0.05, a):.2f}">'
                         f'<animate attributeName="r" values="{r};{r + 10};{r}" '
                         f'dur="{3.0 - ring * 0.8}s" repeatCount="indefinite"/>'
                         f'</circle>')
        return lines

    def _render_attention_glow(self, attention, fatigue):
        alpha = _clamp(attention * 0.6 * (1.0 - fatigue * 0.8), 0.05, 0.6)
        glow_r = attention * 280.0
        rgb = _hsl_to_rgb(40.0, 0.8, 0.7)
        lines: List[str] = []
        for i in range(4):
            r = glow_r - i * 60.0
            if r <= 0:
                continue
            a = alpha * (0.25 - i * 0.06)
            lines.append(f'<circle cx="{self.cx}" cy="{self.cy}" r="{r:.1f}" '
                         f'fill="{_rgb_hex(*rgb)}" opacity="{max(0.02, a):.2f}" '
                         f'filter="blur(20px)"/>')
        return lines

    def _render_legend(self, name, personality, energy, curiosity, trust,
                        attention, fatigue, tick, concept_count, memory_count):
        role = personality.get("role", personality.get("temperament", ""))
        label = f"{name}" + (f" · {role}" if role else "")
        lines: List[str] = []

        lines.append(f'<text x="20" y="30" font-size="16" font-weight="bold" '
                     f'fill="#ffffff" opacity="0.9">{html.escape(label)}</text>')
        lines.append(f'<text x="20" y="50" font-size="11" fill="#aaa" opacity="0.7">'
                     f'tick={tick} concepts={concept_count} mem={memory_count}</text>')

        bars = [
            ("E", energy, _hsl_to_rgb(60, 0.7, 0.55)),
            ("C", curiosity, _hsl_to_rgb(160, 0.7, 0.55)),
            ("T", trust, _hsl_to_rgb(20, 0.7, 0.55)),
            ("A", attention, _hsl_to_rgb(40, 0.8, 0.6)),
            ("F", 1.0 - fatigue, _hsl_to_rgb(0, 0.7, 0.55)),
        ]
        bar_y = 70
        for idx, (abbr, val, rgb) in enumerate(bars):
            bx = 20 + idx * 55
            bw = 45
            bh = 6
            fy = bar_y + bh // 2 - 2
            lines.append(f'<rect x="{bx:.0f}" y="{fy:.0f}" width="{bw:.0f}" '
                         f'height="{bh:.0f}" fill="#333" rx="3"/>')
            lines.append(f'<rect x="{bx:.0f}" y="{fy:.0f}" width="{bw * val:.0f}" '
                         f'height="{bh:.0f}" fill="{_rgb_hex(*rgb)}" rx="3"/>')
            lines.append(f'<text x="{bx + bw/2:.0f}" y="{fy - 6:.0f}" '
                         f'font-size="9" fill="#aaa" text-anchor="middle">'
                         f'{abbr} {val:.2f}</text>')

        shapes_y = bar_y + 22
        shapes = [
            ("○ volatile", "circle", 10),
            ("⬡ stabilizing", "hex", 10),
            ("□ hardened", "rect", 10),
        ]
        for idx, (label_s, shape, sz) in enumerate(shapes):
            sx = 22 + idx * 110
            if shape == "circle":
                lines.append(f'<circle cx="{sx:.0f}" cy="{shapes_y:.0f}" r="{sz//2:.0f}" '
                             f'fill="#888" opacity="0.5"/>')
            elif shape == "hex":
                pts = []
                for k in range(6):
                    a = 2.0 * math.pi * k / 6 - math.pi / 6
                    pts.append(f'{sx + sz/2 * math.cos(a):.0f},{shapes_y + sz/2 * math.sin(a):.0f}')
                lines.append(f'<polygon points="{" ".join(pts)}" '
                             f'fill="#888" opacity="0.5"/>')
            else:
                lines.append(f'<rect x="{sx - sz/2:.0f}" y="{shapes_y - sz/2:.0f}" '
                             f'width="{sz:.0f}" height="{sz:.0f}" fill="#888" opacity="0.5" rx="2"/>')
            lines.append(f'<text x="{sx + 14:.0f}" y="{shapes_y + 4:.0f}" '
                         f'font-size="9" fill="#888" opacity="0.7">{label_s}</text>')

        return lines

    def to_png_bytes(self, agent_snapshot: Dict[str, Any]) -> bytes:
        svg = self.render_svg(agent_snapshot)
        try:
            import cairosvg
            return cairosvg.svg2png(bytestring=svg.encode("utf-8"))
        except ImportError as e:
            _logger.debug("to_png_bytes 操作失败: %s", e)
        data = self._render_to_array(svg)
        return self._encode_png(data)

    def _render_to_array(self, svg: str) -> np.ndarray:
        lines = svg.split('\n')
        img = np.zeros((self.height, self.width, 4), dtype=np.uint8)

        bg_match = None
        for line in lines:
            if '<rect width=' in line and 'fill=' in line:
                import re
                m = re.search(r'fill="([^"]+)"', line)
                if m:
                    bg_match = m.group(1)
                    break
        if bg_match and bg_match.startswith('#') and len(bg_match) == 7:
            r = int(bg_match[1:3], 16)
            g = int(bg_match[3:5], 16)
            b = int(bg_match[5:7], 16)
            img[:, :, 0] = r
            img[:, :, 1] = g
            img[:, :, 2] = b
            img[:, :, 3] = 255
        else:
            img[:, :, :] = [20, 24, 36, 255]
        return img

    def _encode_png(self, data: np.ndarray) -> bytes:
        h, w = data.shape[:2]
        raw_rows: List[bytes] = []
        for y in range(h):
            row = data[y, :, :4].tobytes()
            raw_rows.append(b'\x00' + row)
        raw = b''.join(raw_rows)

        def chunk(ctype, cdata):
            c = ctype + cdata
            return struct.pack('>I', len(cdata)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)

        sig = b'\x89PNG\r\n\x1a\n'
        ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)
        return sig + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')

    def render_demo_svg(self) -> str:
        snapshot = {
            "name": "Alice",
            "personality": {"role": "村民", "temperament": "友善"},
            "tick_count": 42,
            "mental_state": {
                "energy": 0.75, "curiosity": 0.6, "trust": 0.85,
                "attention": 0.7, "fatigue": 0.1,
            },
            "concepts": {
                "过敏": {"activation_count": 8, "first_learned": time.time()},
                "海鲜": {"activation_count": 6, "first_learned": time.time()},
                "跑步": {"activation_count": 4, "first_learned": time.time()},
                "地点": {"activation_count": 3, "first_learned": time.time()},
                "天气": {"activation_count": 6, "first_learned": time.time()},
                "食物": {"activation_count": 2, "first_learned": time.time()},
                "朋友": {"activation_count": 1, "first_learned": time.time()},
                "时间": {"activation_count": 1, "first_learned": time.time()},
            },
            "memory": [{"content": "x"} for _ in range(18)],
        }
        return self.render_svg(snapshot)


def generate_viz(agent, output_path: Optional[str] = None,
                  fmt: str = "svg") -> str:
    viz = CognitiveViz()
    snapshot = agent.to_dict() if hasattr(agent, "to_dict") else agent
    if fmt == "png":
        data = viz.to_png_bytes(snapshot)
        if output_path:
            with open(output_path, "wb") as f:
                f.write(data)
            return output_path
        return base64.b64encode(data).decode("ascii")
    svg = viz.render_svg(snapshot)
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(svg)
        return output_path
    return svg


def _demo():
    viz = CognitiveViz()

    print("🎨 认知状态可视化 Demo\n")

    snapshots = [
        {"name": "状态1: 刚苏醒", "tick_count": 0, "mental_state": {
            "energy": 1.0, "curiosity": 0.5, "trust": 0.5,
            "attention": 0.3, "fatigue": 0.0},
         "concepts": {}, "memory": [], "personality": {}},
        {"name": "状态2: 学习中", "tick_count": 15, "mental_state": {
            "energy": 0.7, "curiosity": 0.8, "trust": 0.6,
            "attention": 0.9, "fatigue": 0.1},
         "concepts": {"苹果": {"activation_count": 2}, "红色": {"activation_count": 3},
                      "圆形": {"activation_count": 1}},
         "memory": [{"content": "x"} for _ in range(8)], "personality": {}},
        {"name": "状态3: 概念固化后", "tick_count": 50, "mental_state": {
            "energy": 0.4, "curiosity": 0.3, "trust": 0.9,
            "attention": 0.5, "fatigue": 0.4},
         "concepts": {"过敏": {"activation_count": 12}, "海鲜": {"activation_count": 8},
                      "跑步": {"activation_count": 6}, "朋友": {"activation_count": 4},
                      "食物": {"activation_count": 3}, "地点": {"activation_count": 2},
                      "时间": {"activation_count": 1}},
         "memory": [{"content": "x"} for _ in range(30)], "personality": {}},
    ]

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data")
    os.makedirs(data_dir, exist_ok=True)

    for snap in snapshots:
        fname = f"viz_{snap['name'].replace(': ', '_').replace(' ', '_')}.svg"
        path = os.path.join(data_dir, fname)
        generate_viz(snap, path, fmt="svg")
        print(f"  ✅ {snap['name']:20s} → {fname}")

    demo_svg = viz.render_demo_svg()
    demo_path = os.path.join(data_dir, "viz_alice_demo.svg")
    with open(demo_path, "w", encoding="utf-8") as f:
        f.write(demo_svg)
    print("  ✅ Demo画像          → viz_alice_demo.svg")

    print(f"\n📂 输出目录: {data_dir}")
    print("🌐 用浏览器打开任意 .svg 文件即可查看")

    return demo_svg


if __name__ == "__main__":
    _demo()
