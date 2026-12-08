# -*- coding: utf-8 -*-
"""引擎侧 CPU 高斯溅射渲染器（C 分期2 · 引擎侧 · brain_region: world_model）

消费 SelfShapeGenerator 输出的 15 个 3D 高斯（每高斯 14 参数：
    position[3] + opacity[1] + scale[3] + rotation[4(单位四元数 w,x,y,z)] + color[3]），
用纯 CPU 软高斯溅射把它们合成 RGB/RGBA 图像。无 GPU 也能跑。

算法（CPU 软高斯溅射，向量化 numpy）：
  1. 针孔相机模型：相机绕 target 环绕（方位角/俯仰角/距离可配），look-at 构造
     world→camera 旋转 R（行 = right/up/forward），相机沿 +forward 看出去。
  2. 透视投影：depth = p_cam.z；u = f*x/z + W/2；v = H/2 - f*y/z（f 由 fov 推）。
  3. EWA 屏幕空间协方差：Σ3D = R_q diag(scale^2) R_q^T → Σcam = R Σ3D R^T
     → Σ2 = J Σcam J^T（J 为透视雅可比）。加 sigma 下限防奇异。
  4. 每个高斯取 ±truncate·σ_max 包围盒，盒内逐像素算
     density = exp(-0.5 d^T Σ2^-1 d)，alpha = opacity·density。
  5. 按深度 far→near 排序，back-to-front alpha-over 合成到背景。

诚实标注（P102）：本渲染为**合成占位形体的质量示意**——参数化椭球高斯软溅射
叠加，未经训练、不具备真实 3DGS 光学/解剖学质量，仅作世界模型"形象"通路可视化
占位，供后续可微 3DGS 渲染器替换。生成图强制叠加标题/水印。

L8 零回归：enabled=false / 非法输入(NaN/形状不符) / 配置加载失败
→ 中性缺省渲染（标准站姿骨架），绝不抛异常打断主循环。

依赖（顶层仅 numpy）；PIL 仅在存图方法内延迟 import；torch 不使用。
config_router / path_canon 一律在方法内延迟 import（避免链入 whole_brain 卡死）。
创建时间：2026-10-05。
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import logging
_logger = logging.getLogger(__name__)

_CONFIG_NAME = "self_shape_renderer"

# ── 内置兜底缺省（配置加载失败时使用，同样中性）──
_FALLBACK_ENABLED = True
_FALLBACK_W = 512
_FALLBACK_H = 512
_FALLBACK_FOV = 38.0
_FALLBACK_DIST = 3.2
_FALLBACK_ELEV = 6.0
_FALLBACK_TARGET = [0.0, 0.95, 0.0]
_FALLBACK_AZIM = [0.0, 90.0, 180.0]
_FALLBACK_BG = [0.09, 0.10, 0.13]
_FALLBACK_SIGMA_FLOOR = 0.6
_FALLBACK_TRUNCATE = 3.0
_FALLBACK_ALPHA_SCALE = 1.0
_FALLBACK_MIN_ALPHA = 0.003
_FALLBACK_NEAR = 0.05

# 内置兜底 15 部件（与 self_shape.yaml body_parts 对齐；不依赖 self_shape 包）
_FALLBACK_PARTS: List[Dict[str, Any]] = [
    {"position": [0.0, 0.90, 0.0], "scale": [0.14, 0.10, 0.10], "color": [0.42, 0.45, 0.60]},
    {"position": [0.0, 1.35, 0.0], "scale": [0.16, 0.22, 0.11], "color": [0.45, 0.48, 0.63]},
    {"position": [0.0, 1.78, 0.0], "scale": [0.11, 0.12, 0.11], "color": [0.62, 0.60, 0.66]},
    {"position": [-0.26, 1.48, 0.0], "scale": [0.055, 0.13, 0.055], "color": [0.45, 0.48, 0.63]},
    {"position": [0.26, 1.48, 0.0], "scale": [0.055, 0.13, 0.055], "color": [0.45, 0.48, 0.63]},
    {"position": [-0.34, 1.16, 0.0], "scale": [0.045, 0.12, 0.045], "color": [0.47, 0.50, 0.65]},
    {"position": [0.34, 1.16, 0.0], "scale": [0.045, 0.12, 0.045], "color": [0.47, 0.50, 0.65]},
    {"position": [-0.37, 0.90, 0.0], "scale": [0.04, 0.06, 0.04], "color": [0.62, 0.60, 0.66]},
    {"position": [0.37, 0.90, 0.0], "scale": [0.04, 0.06, 0.04], "color": [0.62, 0.60, 0.66]},
    {"position": [-0.10, 0.55, 0.0], "scale": [0.06, 0.16, 0.06], "color": [0.40, 0.43, 0.58]},
    {"position": [0.10, 0.55, 0.0], "scale": [0.06, 0.16, 0.06], "color": [0.40, 0.43, 0.58]},
    {"position": [-0.10, 0.25, 0.0], "scale": [0.05, 0.14, 0.05], "color": [0.42, 0.45, 0.60]},
    {"position": [0.10, 0.25, 0.0], "scale": [0.05, 0.14, 0.05], "color": [0.42, 0.45, 0.60]},
    {"position": [-0.10, 0.06, 0.04], "scale": [0.05, 0.035, 0.08], "color": [0.35, 0.37, 0.50]},
    {"position": [0.10, 0.06, 0.04], "scale": [0.05, 0.035, 0.08], "color": [0.35, 0.37, 0.50]},
]

# 14 参数列布局契约（与 self_shape 公共接口一致，禁止更改）：
# 0:2 position(x,y,z) | 3 opacity | 4:7 scale(x,y,z) | 7:11 rotation(w,x,y,z) | 11:14 color(r,g,b)
COL_POS = slice(0, 3)
COL_OPACITY = 3
COL_SCALE = slice(4, 7)
COL_ROT = slice(7, 11)
COL_COLOR = slice(11, 14)


def _project_root() -> str:
    return os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), *([".."] * 4)))


def _load_config() -> Dict[str, Any]:
    """延迟加载 self_shape_renderer 配置（方法内 import，避免链入 whole_brain）。

    L8：路由不可用/解析失败 → 返回空 dict（走内置兜底）。
    """
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        data = load_yaml_config(_CONFIG_NAME, required=False) or {}
        return data.get("self_shape_renderer", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("_load_config 执行失败: %s", e)
        return {}


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """单位四元数 [w,x,y,z] → 3x3 旋转矩阵（列=局部基）。退化时返回单位阵。"""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class SelfShapeRenderer:
    """引擎侧 CPU 高斯溅射渲染器（纯推理、无 GPU、单例友好）。

    trainable=false：不实现 train_step，不注册为可训练组件。
    """

    def __init__(self) -> None:
        cfg = _load_config()
        self._cfg: Dict[str, Any] = cfg
        self.enabled: bool = bool(cfg.get("enabled", _FALLBACK_ENABLED))

        out = cfg.get("output") or {}
        self.width: int = int(out.get("width", _FALLBACK_W))
        self.height: int = int(out.get("height", _FALLBACK_H))
        self.channels: int = int(out.get("channels", 3))

        cam = cfg.get("camera") or {}
        self._target = np.asarray(cam.get("target", _FALLBACK_TARGET), dtype=np.float64)
        self._distance = float(cam.get("distance", _FALLBACK_DIST))
        self._fov = float(cam.get("fov_deg", _FALLBACK_FOV))
        self._near = float(cam.get("near", _FALLBACK_NEAR))
        self._elev = float(cam.get("elevation_deg", _FALLBACK_ELEV))
        up = cam.get("up", [0.0, 1.0, 0.0])
        self._up = np.asarray(up, dtype=np.float64)
        azim = cam.get("azimuth_views_deg", _FALLBACK_AZIM)
        self._views: List[float] = [float(a) for a in (azim or _FALLBACK_AZIM)]

        sp = cfg.get("splat") or {}
        self._sigma_floor = float(sp.get("sigma_floor_px", _FALLBACK_SIGMA_FLOOR))
        self._truncate = float(sp.get("gaussian_truncate", _FALLBACK_TRUNCATE))
        self._alpha_scale = float(sp.get("alpha_scale", _FALLBACK_ALPHA_SCALE))
        self._min_alpha = float(sp.get("min_alpha", _FALLBACK_MIN_ALPHA))

        self._bg = np.asarray(cfg.get("background", _FALLBACK_BG), dtype=np.float64)

        ann = cfg.get("annotation") or {}
        self._ann_on: bool = bool(ann.get("enabled", True))
        self._title: str = str(ann.get("title", "SelfShapeRenderer · CPU 软高斯溅射"))
        self._watermark: str = str(
            ann.get("watermark", "渲染质量示意——合成占位形体，非真实 3DGS 渲染"))

        # 中性缺省 15 部件（配置缺省 → 内置兜底）
        parts = cfg.get("neutral_parts") or _FALLBACK_PARTS
        self._neutral = self._parts_to_structured(parts)

    # ── 工具：部件 list → 结构化数组 ──
    @staticmethod
    def _parts_to_structured(parts: Sequence[Dict[str, Any]]
                             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(parts)
        pos = np.zeros((n, 3), dtype=np.float64)
        scl = np.zeros((n, 3), dtype=np.float64)
        col = np.zeros((n, 3), dtype=np.float64)
        opa = np.full((n,), 0.85, dtype=np.float64)
        rot = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n, 1))
        for i, p in enumerate(parts):
            pos[i] = np.asarray(p.get("position", [0, 0, 0]), dtype=np.float64)
            scl[i] = np.asarray(p.get("scale", [0.1, 0.1, 0.1]), dtype=np.float64)
            col[i] = np.asarray(p.get("color", [0.5, 0.5, 0.5]), dtype=np.float64)
        return pos, opa, scl, rot, col

    # ── 输入归一化：接受 dict / (N,14) / (B,N,14) → 结构化五元组 ──
    def _normalize(self, gaussians: Any
                   ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        try:
            if gaussians is None:
                return None
            # dict（SelfShapeGenerator.to_gaussians 输出）
            if isinstance(gaussians, dict):
                pos = np.asarray(gaussians.get("positions"), dtype=np.float64)
                opa = np.asarray(gaussians.get("opacities"), dtype=np.float64)
                scl = np.asarray(gaussians.get("scales"), dtype=np.float64)
                rot = np.asarray(gaussians.get("rotations"), dtype=np.float64)
                col = np.asarray(gaussians.get("colors"), dtype=np.float64)
                if not all(x.ndim >= 1 and x.shape[0] > 0 for x in (pos, opa, scl, rot, col)):
                    return None
                return pos, opa.reshape(-1), scl, rot, col
            # ndarray
            arr = np.asarray(gaussians, dtype=np.float64)
            if arr.ndim == 3:  # (B,N,14) → 取 batch 0
                arr = arr[0]
            if arr.ndim != 2 or arr.shape[1] != 14 or arr.shape[0] == 0:
                return None
            if not np.all(np.isfinite(arr)):  # NaN/Inf → 拒收
                return None
            pos = arr[:, COL_POS]
            opa = arr[:, COL_OPACITY]
            scl = arr[:, COL_SCALE]
            rot = arr[:, COL_ROT]
            col = arr[:, COL_COLOR]
            return pos, opa, scl, rot, col
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_normalize 执行失败: %s", e)
            return None

    # ── 相机坐标系（look-at）──
    def _camera_basis(self, azim_deg: float, elev_deg: float
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        az = math.radians(azim_deg)
        el = math.radians(elev_deg)
        cam_pos = self._target + self._distance * np.array([
            math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
        forward = self._target - cam_pos
        forward = forward / (np.linalg.norm(forward) + 1e-12)
        right = np.cross(forward, self._up)
        right = right / (np.linalg.norm(right) + 1e-12)
        up = np.cross(right, forward)
        R = np.stack([right, up, forward], axis=0)  # 行=right/up/forward
        f = (self.height * 0.5) / math.tan(math.radians(self._fov) * 0.5)
        return cam_pos, R, forward, np.array([f])

    # ── 单视角渲染核心 ──
    def _render_one(self, struct: Tuple[np.ndarray, np.ndarray, np.ndarray,
                                        np.ndarray, np.ndarray],
                    azim_deg: float) -> np.ndarray:
        """CPU 软高斯溅射（批量向量化：相机投影/2D 协方差/解析求逆/特征值全部批量，
        并剔除背面/离屏高斯；循环仅保留必需的局部 patch 光栅化）。"""
        pos, opa, scl, rot, col = struct
        H, W = self.height, self.width
        cam_pos, R, _fwd, f_arr = self._camera_basis(azim_deg, self._elev)
        f = float(f_arr[0])

        out = np.tile(self._bg.reshape(1, 1, 3), (H, W, 1)).astype(np.float64)
        alpha_acc = np.zeros((H, W), dtype=np.float64)

        # ── 批量相机投影 ──
        rel = pos - cam_pos.reshape(1, 3)
        p_cam = (R @ rel.T).T  # (N,3)
        px, py, pz = p_cam[:, 0], p_cam[:, 1], p_cam[:, 2]
        depths = pz
        u_all = f * px / pz + W * 0.5
        v_all = H * 0.5 - f * py / pz

        # ── 批量四元数 → 旋转矩阵（numpy 广播）──
        q = rot
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        nn = np.sqrt(w * w + x * x + y * y + z * z)
        nn = np.maximum(nn, 1e-8)
        w, x, y, z = w / nn, x / nn, y / nn, z / nn
        Rq = np.empty((q.shape[0], 3, 3), dtype=np.float64)
        Rq[:, 0, 0] = 1 - 2 * (y * y + z * z)
        Rq[:, 0, 1] = 2 * (x * y - w * z)
        Rq[:, 0, 2] = 2 * (x * z + w * y)
        Rq[:, 1, 0] = 2 * (x * y + w * z)
        Rq[:, 1, 1] = 1 - 2 * (x * x + z * z)
        Rq[:, 1, 2] = 2 * (y * z - w * x)
        Rq[:, 2, 0] = 2 * (x * z - w * y)
        Rq[:, 2, 1] = 2 * (y * z + w * x)
        Rq[:, 2, 2] = 1 - 2 * (x * x + y * y)

        # ── 批量 EWA 2D 屏幕空间协方差 ──
        s3 = np.maximum(scl, 1e-6) ** 2
        sig3 = Rq * s3[:, None, :]                     # (N,3,3) diag(s^2) @ Rq^T
        sig3 = np.matmul(sig3, Rq.transpose(0, 2, 1))
        sig_cam = np.matmul(R, np.matmul(sig3, R.T))  # R(3,3) 广播
        J = np.zeros((q.shape[0], 2, 3), dtype=np.float64)
        fz = f / pz
        J[:, 0, 0] = fz
        J[:, 0, 2] = -f * px / (pz * pz)
        J[:, 1, 1] = fz
        J[:, 1, 2] = -f * py / (pz * pz)
        sig2 = np.matmul(J, np.matmul(sig_cam, J.transpose(0, 2, 1)))
        sig2 = (sig2 + sig2.transpose(0, 2, 1)) * 0.5
        sig2 = sig2 + (self._sigma_floor ** 2) * np.eye(2)

        # ── 批量 2x2 解析求逆 + 特征值（避免逐高斯 np.linalg）──
        a = sig2[:, 0, 0]; b = sig2[:, 0, 1]
        c = sig2[:, 1, 0]; d = sig2[:, 1, 1]
        det = a * d - b * c
        det_safe = np.where(np.abs(det) < 1e-12, 1.0, det)
        inv = np.empty_like(sig2)
        inv[:, 0, 0] = d / det_safe
        inv[:, 0, 1] = -b / det_safe
        inv[:, 1, 0] = -c / det_safe
        inv[:, 1, 1] = a / det_safe
        half = (a + d) * 0.5
        disc = np.sqrt(np.maximum(half * half - (a * d - b * c), 0.0))
        lam_max = half + disc
        sigma_max = np.sqrt(np.maximum(lam_max, 1e-8))
        radius = np.maximum(np.ceil(self._truncate * sigma_max).astype(np.int64), 1)

        # ── 剔除背面/近剪裁/离屏高斯（屏幕外按 sigma 缓冲）──
        margin = self._truncate * sigma_max + 4.0
        valid = ((pz > self._near)
                 & (u_all > -margin) & (u_all < W + margin)
                 & (v_all > -margin) & (v_all < H + margin))
        valid_idx = np.nonzero(valid)[0]
        # far→near（back-to-front）
        sub_order = valid_idx[np.argsort(-depths[valid_idx])]

        alpha_scale = self._alpha_scale
        min_alpha = self._min_alpha
        for idx in sub_order:
            z = float(depths[idx])
            u = float(u_all[idx]); v = float(v_all[idx])
            r = float(radius[idx])
            x0 = int(max(0, math.floor(u - r)))
            x1 = int(min(W - 1, math.ceil(u + r)))
            y0 = int(max(0, math.floor(v - r)))
            y1 = int(min(H - 1, math.ceil(v + r)))
            if x1 < x0 or y1 < y0:
                continue

            xs = np.arange(x0, x1 + 1, dtype=np.float64)
            ys = np.arange(y0, y1 + 1, dtype=np.float64)
            gx, gy = np.meshgrid(xs, ys)
            dx = gx - u
            dy = gy - v
            iv = inv[idx]
            aa = iv[0, 0] * dx + iv[0, 1] * dy
            bb = iv[1, 0] * dx + iv[1, 1] * dy
            power = -0.5 * (dx * aa + dy * bb)
            power = np.clip(power, -40.0, 0.0)
            density = np.exp(power)
            alpha = float(opa[idx]) * alpha_scale * density
            alpha = np.clip(alpha, 0.0, 1.0)
            if float(alpha.max()) < min_alpha:
                continue

            sub = out[y0:y1 + 1, x0:x1 + 1, :]
            sub_alpha = alpha_acc[y0:y1 + 1, x0:x1 + 1]
            af = alpha[..., None]
            out[y0:y1 + 1, x0:x1 + 1, :] = sub * (1.0 - af) + col[idx].reshape(1, 1, 3) * af
            alpha_acc[y0:y1 + 1, x0:x1 + 1] = sub_alpha + (1.0 - sub_alpha) * alpha

        out = np.clip(out, 0.0, 1.0)
        if self.channels == 4:
            rgba = np.concatenate([out, alpha_acc[..., None]], axis=-1)
            return rgba.astype(np.float32)
        return out.astype(np.float32)

    # ── 公共 API：单视角 ──
    def render(self, gaussians: Any, view_index: int = 0) -> np.ndarray:
        """渲染一个视角，返回 (H,W,3) 或 (H,W,4) float32（0~1）。

        L8：enabled=false / 非法输入 / 异常 → 中性缺省标准站姿渲染，绝不抛异常。
        """
        try:
            if not self.enabled:
                return self._render_one(self._neutral, self._views[0] if self._views else 0.0)
            struct = self._normalize(gaussians)
            if struct is None:
                struct = self._neutral
            azim = self._views[view_index % len(self._views)] if self._views else 0.0
            return self._render_one(struct, azim)
        except Exception as e:  # noqa: BLE001 — L8 任何异常 → 中性缺省
            _logger.warning("render 执行失败: %s", e)
            try:
                return self._render_one(self._neutral, self._views[0] if self._views else 0.0)
            except Exception as e:  # noqa: BLE001 — 兜底中的兜底
                _logger.warning("render 执行失败: %s", e)
                return np.tile(self._bg.reshape(1, 1, 3),
                               (self.height, self.width, 1)).astype(np.float32)

    # ── 公共 API：全部配置视角 ──
    def render_views(self, gaussians: Any) -> List[np.ndarray]:
        """渲染配置中全部环绕视角，返回图像列表（每张 (H,W,C) float32）。"""
        outs: List[np.ndarray] = []
        for i in range(len(self._views)):
            outs.append(self.render(gaussians, view_index=i))
        return outs

    # ── 加载 CJK TrueType 字体（中文标注可读；失败回退默认位图字体）──
    @staticmethod
    def _load_font(size: int):
        try:
            from PIL import ImageFont
        except Exception as e:  # noqa: BLE001
            _logger.warning("_load_font 执行失败: %s", e)
            return None
        candidates = [
            r"C:\Windows\Fonts\msyh.ttc",    # 微软雅黑
            r"C:\Windows\Fonts\simhei.ttf",   # 黑体
            r"C:\Windows\Fonts\simsun.ttc",  # 宋体
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
        for path in candidates:
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception as e:  # noqa: BLE001
                    _logger.warning("_load_font 执行失败: %s", e)
                    continue
        try:
            return ImageFont.load_default()
        except Exception as e:  # noqa: BLE001
            _logger.warning("_load_font 执行失败: %s", e)
            return None

    # ── 存图（PIL 延迟 import；叠加 P102 诚实标注水印）──
    def save_png(self, img: np.ndarray, path: str, label: str = "") -> str:
        """把渲染 ndarray 存为 PNG，叠加标题/水印。path 必须走 path_canon（P382）。

        返回最终写入的绝对路径。PIL 不可用时退化为裸存（仍保证不抛）。
        """
        # path_canon 方法内延迟 import
        try:
            from common.L5_0_core.path_canon import path_canon
            canon = path_canon.canonicalize(path)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("save_png 执行失败: %s", e)
            canon = path
        abs_path = os.path.join(_project_root(), canon.replace("/", os.sep))
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)

        try:
            from PIL import Image, ImageDraw, ImageFont
            arr = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
            if arr.shape[2] == 4:
                im = Image.fromarray(arr, mode="RGBA")
            else:
                im = Image.fromarray(arr, mode="RGB")
            if self._ann_on:
                draw = ImageDraw.Draw(im)
                W, H = im.size
                # 加载 CJK TrueType 字体（中文标注必须可读；失败回退默认位图字体）
                font = self._load_font(15)
                # 顶部标题条
                draw.rectangle([0, 0, W, 24], fill=(20, 22, 30))
                draw.text((6, 4), self._title, fill=(210, 215, 230), font=font)
                # 底部水印条（加高以容纳中文）
                draw.rectangle([0, H - 34, W, H], fill=(20, 22, 30))
                wm = self._watermark
                if label:
                    wm = f"{label} | {wm}"
                draw.text((6, H - 24), wm, fill=(150, 155, 170), font=font)
            im.save(abs_path, format="PNG")
        except Exception as e:  # noqa: BLE001 — PIL 不可用 → numpy 裸存
            _logger.debug("save_png 执行失败: %s", e)
            try:
                from PIL import Image
                arr = (np.clip(img[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
                Image.fromarray(arr, mode="RGB").save(abs_path, format="PNG")
            except Exception as e:  # noqa: BLE001
                _logger.warning("save_png 执行失败: %s", e)
        return abs_path


__all__ = ["SelfShapeRenderer"]
