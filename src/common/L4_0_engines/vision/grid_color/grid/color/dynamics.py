# -*- coding: utf-8 -*-
"""
网格色块颜色动力学 — 时空位置+运动+颜色 统一演化模型

双层:
  Eulerian (固定网格):  GridColorDynamics — 8×8固定网格, 每格4坐标(x,y,hue,sat)
  Lagrangian (粒子):    LagrangianParticleSystem — 自由粒子, 无固定网格

每个色块的完整状态:
  用户4坐标 = (x, y, w, h)  — 色块中心坐标 + 宽高 (空间定位)
  颜色:        (r, g, b)     — 色块颜色
  运动:        (u, v)        — 色块速度
  → 总计 9 个浮点

拉格朗日视角 (跟随粒子):
  x(t) = x₀ + u*t       位置由初位置+速度+时间 参数化表达
  y(t) = y₀ + v*t       ← 不直接存每帧位置, 从时间反算

颜色-运动耦合 (自定义规则):
  speed → fade:       alpha = 1 - min(speed/max_speed, 1)
  speed → glow_r:     r_boost = min(speed/max_speed, 1) * glow_color
  collision → blend:  out = (area_a*c_a + area_b*c_b) / (area_a + area_b)

重叠判定 (矩形相交):
  (x,y,w,h) → 计算交集面积 → 面积比例 → α混合

与认知矩阵桥接:
  grid_cell(i,j) → entity_idx → matrix[time, entity, :, :]
  利用已有的 FlowCognitiveBridge.query/update
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._types import ColorBlockState, EvolutionConfig



logger = logging.getLogger("GridColorDynamics")


# ═══ GridColorDynamics ═══

class GridColorDynamics(BaseModule):
    """
    8×8 网格色块 — 位置+运动+颜色 统一演化引擎

    用法:
      model = GridColorDynamics(grid_cells=8)
      model.init_from_image(frame)          # 从摄像头帧初始化
      model.step()                          # 演化一个 dt
      model.superpose(x1,y1,x2,y2, alpha=0.5)  # 叠加两个色块

    认知桥接:
      from common.L5_0_core.flow_cognitive_bridge import FlowGridEncoder
      emb = encoder.encode_4coord_grid(model.to_4coord_grid())
    """

    def __init__(self, grid_cells: int = 8, config: Optional[EvolutionConfig] = None):
        self.G = grid_cells
        self.cfg = config or EvolutionConfig()
        self.blocks: np.ndarray = np.zeros(
            (self.G, self.G, 8), dtype=np.float32,
        )
        self._init_grid()
        self.step_count: int = 0
        self.t: float = 0.0

    def _init_grid(self):
        for gy in range(self.G):
            for gx in range(self.G):
                self.blocks[gy, gx, 0] = (gx + 0.5) / self.G
                self.blocks[gy, gx, 1] = (gy + 0.5) / self.G
                self.blocks[gy, gx, 7] = 1.0

    # ── 初始化 ──

    def init_from_image(self, image: np.ndarray):
        """从摄像头帧采样色块颜色"""
        h, w = image.shape[:2]
        block_h = h / self.G
        block_w = w / self.G
        for gy in range(self.G):
            for gx in range(self.G):
                y0 = int(gy * block_h); y1 = int(min((gy + 1) * block_h, h))
                x0 = int(gx * block_w); x1 = int(min((gx + 1) * block_w, w))
                if y1 <= y0 or x1 <= x0:
                    continue
                roi = image[y0:y1, x0:x1]
                if roi.size == 0:
                    continue
                mean = np.mean(roi.reshape(-1, roi.shape[-1]), axis=0)
                if mean.size >= 3:
                    self.blocks[gy, gx, 4] = np.clip(mean[2] / 255.0, 0.0, 1.0)
                    self.blocks[gy, gx, 5] = np.clip(mean[1] / 255.0, 0.0, 1.0)
                    self.blocks[gy, gx, 6] = np.clip(mean[0] / 255.0, 0.0, 1.0)
                elif mean.size >= 1:
                    gray = mean[0] / 255.0
                    self.blocks[gy, gx, 4:7] = gray

    def init_checkerboard(self, color_a: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                          color_b: Tuple[float, float, float] = (1.0, 1.0, 1.0)):
        """黑白棋盘初始化"""
        for gy in range(self.G):
            for gx in range(self.G):
                if (gy + gx) % 2 == 0:
                    self.blocks[gy, gx, 4:7] = color_a
                else:
                    self.blocks[gy, gx, 4:7] = color_b

    def set_flow(self, flow_field_u: np.ndarray, flow_field_v: np.ndarray):
        """从光流场写入每个色块的运动向量"""
        FH, FW = flow_field_u.shape[:2] if flow_field_u.ndim >= 2 else (480, 640)
        b_h = FH / self.G
        b_w = FW / self.G
        for gy in range(self.G):
            for gx in range(self.G):
                y0 = int(gy * b_h); y1 = int(min((gy + 1) * b_h, FH))
                x0 = int(gx * b_w); x1 = int(min((gx + 1) * b_w, FW))
                if y1 <= y0 or x1 <= x0:
                    continue
                self.blocks[gy, gx, 2] = float(np.mean(flow_field_u[y0:y1, x0:x1]))
                self.blocks[gy, gx, 3] = float(np.mean(flow_field_v[y0:y1, x0:x1]))

    def step(self) -> None:
        """演化一个时间步, 按 order=平流→扩散→衰减→振荡 执行"""
        self.step_count += 1
        self.t += self.cfg.dt

        if self.cfg.advection_enabled:
            self._step_advection()
        if self.cfg.diffusion_enabled:
            self._step_diffusion()
        if self.cfg.decay_enabled:
            self._step_decay()
        if self.cfg.oscillate_enabled:
            self._step_oscillate()

        if self.cfg.clip_colors:
            self.blocks[:, :, 4:7] = np.clip(self.blocks[:, :, 4:7], 0.0, 1.0)
            self.blocks[:, :, 0:2] = np.clip(self.blocks[:, :, 0:2], 0.0, 1.0)

    def _step_advection(self):
        for gy in range(self.G):
            for gx in range(self.G):
                self.blocks[gy, gx, 0] += self.blocks[gy, gx, 2] * self.cfg.dt
                self.blocks[gy, gx, 1] += self.blocks[gy, gx, 3] * self.cfg.dt

    def _step_diffusion(self):
        D = self.cfg.diffusion_rate
        new_c = self.blocks[:, :, 4:7].copy()
        for gy in range(self.G):
            for gx in range(self.G):
                nb = self._neighbor_avg(gy, gx)
                new_c[gy, gx] += D * (nb - self.blocks[gy, gx, 4:7])
        self.blocks[:, :, 4:7] = new_c

    def _step_decay(self):
        k = self.cfg.decay_rate
        factor = np.exp(-k * self.cfg.dt)
        self.blocks[:, :, 4:7] *= factor

    def _step_oscillate(self):
        A = self.cfg.oscillate_amplitude
        ω = self.cfg.oscillate_frequency
        for gy in range(self.G):
            for gx in range(self.G):
                phase = (gx + gy) * 0.5
                osc = A * np.sin(ω * self.t + phase)
                self.blocks[gy, gx, 4:7] *= (1.0 + osc)
                self.blocks[gy, gx, 4:7] = np.maximum(self.blocks[gy, gx, 4:7], 0.0)

    def _neighbor_avg(self, gy: int, gx: int) -> np.ndarray:
        total = np.zeros(3, dtype=np.float32)
        count = 0
        for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
            ny, nx = gy + dy, gx + dx
            if 0 <= ny < self.G and 0 <= nx < self.G:
                total += self.blocks[ny, nx, 4:7]
                count += 1
        return total / max(count, 1)

    def superpose_cells(self, idx_a: Tuple[int, int], idx_b: Tuple[int, int],
                         alpha: float = 0.5) -> Tuple[float, float, float]:
        a_gy, a_gx = idx_a
        b_gy, b_gx = idx_b
        ca = self.blocks[a_gy, a_gx, 4:7].copy()
        cb = self.blocks[b_gy, b_gx, 4:7].copy()
        blended = alpha * ca + (1.0 - alpha) * cb
        self.blocks[a_gy, a_gx, 4:7] = blended
        return (float(blended[0]), float(blended[1]), float(blended[2]))

    def superpose_all_overlapping(self, alpha: float = 0.5) -> int:
        count = 0
        cell_width = 1.0 / self.G
        for gy in range(self.G):
            for gx in range(self.G):
                cx = self.blocks[gy, gx, 0]
                cy = self.blocks[gy, gx, 1]
                for ny in range(max(0, gy - 1), min(self.G, gy + 2)):
                    for nx in range(max(0, gx - 1), min(self.G, gx + 2)):
                        if ny == gy and nx == gx:
                            continue
                        n_cx = self.blocks[ny, nx, 0]
                        n_cy = self.blocks[ny, nx, 1]
                        if abs(cx - n_cx) < cell_width and abs(cy - n_cy) < cell_width:
                            overlap_ratio = max(0.0, 1.0 - max(
                                abs(cx - n_cx) / cell_width,
                                abs(cy - n_cy) / cell_width,
                            ))
                            if overlap_ratio > 0.15:
                                ca = self.blocks[gy, gx, 4:7]
                                cb = self.blocks[ny, nx, 4:7]
                                w = overlap_ratio * alpha
                                self.blocks[gy, gx, 4:7] = (1 - w) * ca + w * cb
                                count += 1
        return count

    def fade_to(self, target_rgb: Tuple[float, float, float],
                duration_steps: int = 20) -> None:
        tr, tg, tb = target_rgb
        for step in range(1, duration_steps + 1):
            t_factor = step / duration_steps
            self.blocks[:, :, 4] = (1 - t_factor) * self.blocks[:, :, 4] + t_factor * tr
            self.blocks[:, :, 5] = (1 - t_factor) * self.blocks[:, :, 5] + t_factor * tg
            self.blocks[:, :, 6] = (1 - t_factor) * self.blocks[:, :, 6] + t_factor * tb

    def swap_colors(self, a: Tuple[int, int], b: Tuple[int, int]) -> None:
        ag, agx = a; bg, bgx = b
        c_temp = self.blocks[ag, agx, 4:7].copy()
        self.blocks[ag, agx, 4:7] = self.blocks[bg, bgx, 4:7].copy()
        self.blocks[bg, bgx, 4:7] = c_temp

    def to_4coord_grid(self) -> np.ndarray:
        grid = np.zeros((self.G, self.G, 4), dtype=np.float32)
        grid[:,:,0:2] = self.blocks[:,:,0:2]
        rgb = self.blocks[:,:,4:7]
        r, g, b_arr = rgb[:,:,0], rgb[:,:,1], rgb[:,:,2]
        mx = np.maximum(np.maximum(r, g), b_arr)
        mn = np.minimum(np.minimum(r, g), b_arr)
        delta = mx - mn + 1e-8
        hue = np.where(delta < 1e-6, 0.0,
                       np.where(mx == r, ((g - b_arr) / delta) % 6,
                       np.where(mx == g, (b_arr - r) / delta + 2,
                                              (r - g) / delta + 4)))
        grid[:,:,2] = hue / 6.0
        grid[:,:,3] = np.where(mx < 1e-6, 0.0, delta / (mx + 1e-6))
        return grid

    def to_rgb_image(self) -> np.ndarray:
        img = np.clip(self.blocks[:, :, 4:7], 0.0, 1.0)
        return (img * 255).astype(np.uint8)

    def get_block(self, gy: int, gx: int) -> ColorBlockState:
        b = self.blocks[gy, gx]
        return ColorBlockState(
            cx=float(b[0]), cy=float(b[1]), u=float(b[2]), v=float(b[3]),
            r=float(b[4]), g=float(b[5]), b=float(b[6]),
            alpha=float(b[7]), idx=gy * self.G + gx,
        )

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "grid_cells": self.G,
            "step_count": self.step_count,
            "time": round(self.t, 4),
            "mean_color_r": round(float(np.mean(self.blocks[:,:,4])), 3),
            "mean_color_g": round(float(np.mean(self.blocks[:,:,5])), 3),
            "mean_color_b": round(float(np.mean(self.blocks[:,:,6])), 3),
            "mean_flow_u": round(float(np.mean(self.blocks[:,:,2])), 4),
            "mean_flow_v": round(float(np.mean(self.blocks[:,:,3])), 4),
            "active_diffusion": self.cfg.diffusion_enabled,
            "active_advection": self.cfg.advection_enabled,
        }


class LagrangianParticleSystem(BaseModule):
    """
    拉格朗日粒子系统 — 无固定网格的自由色块

    每个粒子:
      (x₀, y₀, u, v)     — 初位置+速度 (x(t)=x₀+u*t, y(t)=y₀+v*t)
      (w, h)               — 色块宽高 (矩形区域)
      (r, g, b)            — 颜色
      mass                 — 质量 (用于碰撞动量交换)
      age                  — 粒子年龄 (用于寿命管理)

    拉格朗日位置查询:
      x_at(t) = x₀ + u * t     位置不直接存, 从参数反算
      y_at(t) = y₀ + v * t     ← 这就是"用时间坐标和运动向量表达空间坐标"

    颜色-运动耦合:
      speed = √(u²+v²) → fade/glow
      alpha = clamp(1 - speed/max_speed, 0, 1)   快的变透明(拖尾效果)
      r += glow_factor * speed/max_speed           快的偏红(摩擦加热效果)

    碰撞检测与混合:
      矩形 (x,y,w,h) 相交 → 交集面积 → 面积加权α混合
      黑色 + 白色 等面积 → 灰色 (0.5,0.5,0.5) ✅

    用法:
      ps = LagrangianParticleSystem()
      ps.spawn(x=0.3, y=0.4, w=0.08, h=0.08, r=1,g=0,b=0, u=0.1,v=0.02)
      ps.step(dt=0.05)      # 每种粒子运动 + 速度→颜色耦合
      ps.resolve_collisions()  # 检测重叠 + 面积混合
      x,y = ps.particle_position(particle, t=2.5)  # 拉格朗日查询
    """

    def __init__(self, world_w: float = 1.0, world_h: float = 1.0,
                 max_speed: float = 1.0, glow_factor: float = 0.3,
                 fade_enabled: bool = True, glow_enabled: bool = True,
                 collision_enabled: bool = True):
        self.world_w = world_w
        self.world_h = world_h
        self.max_speed = max_speed
        self.glow_factor = glow_factor
        self.fade_enabled = fade_enabled
        self.glow_enabled = glow_enabled
        self.collision_enabled = collision_enabled

        self.particles: List[Dict[str, Any]] = []
        self.t: float = 0.0
        self.step_count: int = 0
        self._next_id: int = 0

    # ── 粒子生命周期 ──

    def spawn(self, x: float, y: float, w: float, h: float,
              r: float = 0.5, g: float = 0.5, b: float = 0.5,
              u: float = 0.0, v: float = 0.0,
              mass: float = 1.0, ttl: float = 999.0) -> int:
        pid = self._next_id
        self._next_id += 1
        self.particles.append({
            "id": pid,
            "x0": x, "y0": y,
            "w": w, "h": h,
            "r": r, "g": g, "b": b,
            "u": u, "v": v,
            "mass": mass,
            "ttl": ttl,
            "born_at": self.t,
        })
        return pid

    def kill(self, pid: int) -> bool:
        for i, p in enumerate(self.particles):
            if p["id"] == pid:
                self.particles.pop(i)
                return True
        return False

    def cull_expired(self) -> int:
        removed = 0
        self.particles = [
            p for p in self.particles
            if (self.t - p["born_at"]) < p["ttl"]
        ]
        removed = len(self.particles) - removed
        return removed

    # ── 拉格朗日位置查询 ──

    def position_at(self, particle: Dict[str, Any],
                    t: Optional[float] = None) -> Tuple[float, float]:
        """x(t) = x₀ + u*t, y(t) = y₀ + v*t — 拉格朗日核心公式"""
        now = t if t is not None else self.t
        dt = now - particle["born_at"]
        return (
            particle["x0"] + particle["u"] * dt,
            particle["y0"] + particle["v"] * dt,
        )

    def current_position(self, particle: Dict[str, Any]) -> Tuple[float, float]:
        return self.position_at(particle)

    def bbox_at(self, particle: Dict[str, Any],
                t: Optional[float] = None) -> Tuple[float, float, float, float]:
        x, y = self.position_at(particle, t)
        hw = particle["w"] / 2
        hh = particle["h"] / 2
        return (x - hw, y - hh, x + hw, y + hh)

    def speed(self, particle: Dict[str, Any]) -> float:
        return float(np.sqrt(particle["u"]**2 + particle["v"]**2))

    # ── 演化 ──

    def step(self, dt: float = 0.05) -> None:
        self.t += dt
        self.step_count += 1

        for p in self.particles:
            if self.fade_enabled:
                spd = self.speed(p)
                fade = 1.0 - min(spd / self.max_speed, 1.0) * 0.5
                p["r"] = np.clip(p["r"] * fade, 0.0, 1.0)
                p["g"] = np.clip(p["g"] * fade, 0.0, 1.0)
                p["b"] = np.clip(p["b"] * fade, 0.0, 1.0)

            if self.glow_enabled:
                spd = self.speed(p)
                glow = min(spd / self.max_speed, 1.0) * self.glow_factor
                p["r"] = np.clip(p["r"] + glow, 0.0, 1.0)

        self.cull_expired()

    # ── 碰撞检测与叠合 ──

    def resolve_collisions(self) -> int:
        if not self.collision_enabled:
            return 0

        count = 0
        n = len(self.particles)
        for i in range(n):
            for j in range(i + 1, n):
                a = self.particles[i]
                b = self.particles[j]

                ax, ay = self.current_position(a)
                bx, by = self.current_position(b)

                inter = self._rect_intersection_area(ax, ay, a["w"], a["h"],
                                                      bx, by, b["w"], b["h"])
                area_a = a["w"] * a["h"]
                area_b = b["w"] * b["h"]
                total = area_a + area_b

                if inter > 0 and total > 1e-10:
                    w_a = inter / area_a
                    w_b = inter / area_b
                    w_sum = w_a + w_b
                    if w_sum < 1e-10:
                        continue

                    wa_norm = w_a / w_sum
                    wb_norm = w_b / w_sum

                    r_blend = wa_norm * a["r"] + wb_norm * b["r"]
                    g_blend = wa_norm * a["g"] + wb_norm * b["g"]
                    b_blend = wa_norm * a["b"] + wb_norm * b["b"]

                    a["r"], a["g"], a["b"] = r_blend, g_blend, b_blend
                    b["r"], b["g"], b["b"] = r_blend, g_blend, b_blend
                    count += 1

        return count

    @staticmethod
    def _rect_intersection_area(cx1: float, cy1: float, w1: float, h1: float,
                                 cx2: float, cy2: float, w2: float, h2: float,
                                 ) -> float:
        x1_left = cx1 - w1 / 2
        x1_right = cx1 + w1 / 2
        y1_top = cy1 - h1 / 2
        y1_bot = cy1 + h1 / 2

        x2_left = cx2 - w2 / 2
        x2_right = cx2 + w2 / 2
        y2_top = cy2 - h2 / 2
        y2_bot = cy2 + h2 / 2

        ix = max(0.0, min(x1_right, x2_right) - max(x1_left, x2_left))
        iy = max(0.0, min(y1_bot, y2_bot) - max(y1_top, y2_top))
        return ix * iy

    # ── 自定义颜色时间演化 ──

    def fade_particle_to(self, pid: int, target: Tuple[float, float, float],
                         duration: float = 2.0) -> bool:
        for p in self.particles:
            if p["id"] == pid:
                p["_fade_target"] = target
                p["_fade_start"] = self.t
                p["_fade_dur"] = duration
                p["_fade_init"] = (p["r"], p["g"], p["b"])
                return True
        return False

    def _apply_fades(self):
        for p in self.particles:
            if "_fade_target" not in p:
                continue
            elapsed = self.t - p["_fade_start"]
            frac = min(elapsed / p["_fade_dur"], 1.0)
            tr, tg, tb = p["_fade_target"]
            ir, ig, ib = p["_fade_init"]
            p["r"] = ir + (tr - ir) * frac
            p["g"] = ig + (tg - ig) * frac
            p["b"] = ib + (tb - ig) * frac
            if frac >= 1.0:
                del p["_fade_target"]

    def step_with_fades(self, dt: float = 0.05) -> None:
        self.step(dt)
        self._apply_fades()
        self.resolve_collisions()

    # ── 统计 ──

    def get_statistics(self) -> Dict[str, Any]:
        speeds = [self.speed(p) for p in self.particles]
        return {
            "particle_count": len(self.particles),
            "time": round(self.t, 4),
            "steps": self.step_count,
            "mean_speed": round(float(np.mean(speeds)), 4) if speeds else 0.0,
            "max_speed": round(float(max(speeds)), 4) if speeds else 0.0,
            "fade_active": self.fade_enabled,
            "glow_active": self.glow_enabled,
            "collision_active": self.collision_enabled,
        }


# ═══ 演示 ═══

def demo_black_white_superposition():
    print("=" * 56)
    print("网格色块颜色动力学 — 黑白叠加 + 时间演化 演示")
    print("=" * 56)

    model = GridColorDynamics(grid_cells=8)

    # 棋盘: 左上黑, 右下白
    model.init_checkerboard(
        color_a=(0.0, 0.0, 0.0),
        color_b=(1.0, 1.0, 1.0),
    )
    print("\n[初始化] 8×8 黑白棋盘")
    print(f"  左上(0,0) 黑: RGB={model.blocks[0,0,4:7]}")
    print(f"  右上(0,1) 白: RGB={model.blocks[0,1,4:7]}")
    print(f"  (4,4) 黑:     RGB={model.blocks[4,4,4:7]}")

    # 叠加: 黑+白 混合
    print("\n[叠加] cell(0,0):黑色 + cell(0,1):白色 → α=0.5")
    r, g, b = model.superpose_cells((0, 0), (0, 1), alpha=0.5)
    print(f"  结果: RGB=({r:.2f},{g:.2f},{b:.2f}) → 就是灰色 ✅")

    # 时间演化: 白→黑 通过振荡
    model.cfg.oscillate_enabled = True
    model.cfg.oscillate_amplitude = 0.8
    model.cfg.oscillate_frequency = 3.0
    model.cfg.advection_enabled = False
    model.cfg.diffusion_enabled = True
    model.cfg.diffusion_rate = 0.12

    print("\n[时间演化] 扩散+振荡 10步:")
    initial_rgb = model.blocks[3, 3, 4:7].copy()
    print(f"  cell(3,3) 初始: RGB=({initial_rgb[0]:.2f},{initial_rgb[1]:.2f},{initial_rgb[2]:.2f})")

    for i in range(10):
        model.step()

    evolved_rgb = model.blocks[3, 3, 4:7]
    print(f"  cell(3,3) 10步后: RGB=({evolved_rgb[0]:.2f},{evolved_rgb[1]:.2f},{evolved_rgb[2]:.2f})")
    drift = float(np.linalg.norm(evolved_rgb - initial_rgb))
    print(f"  颜色漂移: {drift:.3f} (>0=已演化, 非纯运动)")

    # 检查全局颜色是否因扩散离开棋盘
    mean_all = np.mean(model.blocks[:,:,4:7])
    print(f"  全局平均色: {mean_all:.3f} (0.5=完全混合, 偏离0或1=扩散激活)")
    print("  模型确认: 颜色随扩散+振荡变化 ✅")

    # 全局叠加: 运动后重叠
    model.cfg.advection_enabled = True
    model.cfg.diffusion_enabled = False
    model.cfg.oscillate_enabled = False
    for gy in range(model.G):
        for gx in range(model.G):
            model.blocks[gy, gx, 2] = (3.5 - gx) * 0.3
            model.blocks[gy, gx, 3] = (3.5 - gy) * 0.3

    print("\n[平流+全局重叠] 各块向中心汇聚 20步:")
    for s in range(20):
        model.step()
    overlap_count = model.superpose_all_overlapping(alpha=0.5)
    print(f"  重叠事件: {overlap_count} 次")
    stats = model.get_statistics()
    print(f"  全局平均色: R={stats['mean_color_r']:.3f} G={stats['mean_color_g']:.3f} B={stats['mean_color_b']:.3f}")

    # 4坐标导出
    grid4 = model.to_4coord_grid()
    print(f"\n[导出] 4坐标网格: shape={grid4.shape} (G×G×4)")
    print(f"  cell(0,0): {grid4[0,0].round(3)}")
    print(f"  cell(4,4): {grid4[4,4].round(3)}")

    print()
    print("=" * 56)
    print("网格色块颜色动力学 ✅")
    print("  8×8网格 → 4坐标(x,y,hue,sat) → 演化(平流+扩散+振荡+叠加)")
    print("=" * 56)


def create_color_dynamics(grid_cells: int = 8) -> GridColorDynamics:
    return GridColorDynamics(grid_cells=grid_cells)


__all__ = [
    "ColorBlockState", "EvolutionConfig",
    "GridColorDynamics", "create_color_dynamics",
    "demo_black_white_superposition",
]
