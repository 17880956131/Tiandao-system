# -*- coding: utf-8 -*-
"""全脑自建 3D 形体生成器（C 分期1 · 模型侧 · brain_region: world_model）

把 128 维「自我 latent」（SelfLatentAssembler 输出）确定性地解码为
参数化关节球形体的 3D 高斯参数。**全脑自建、不导入外部模型当主体**；
分期1 为纯推理确定性生成器（trainable=false，不实现 train_step）。

输出表示（每部件 = 1 个 3D 高斯，共 22 部件（15 主体 + 7 面部子部件）= 22 高斯）：
    每高斯 14 参数：position[3] + opacity[1] + scale[3] + rotation[4] + color[3]
    （position/scale/color 单位见 body_parts 配置；rotation 为单位四元数 w,x,y,z）

四段映射表（段边界读 self_shape.yaml，与 self_latent.yaml 对齐，禁止硬编码）：
┌────────────┬──────────────┬───────────────────────────────────────────────┐
│ 段         │ latent 区间  │ → 形体作用                                     │
├────────────┼──────────────┼───────────────────────────────────────────────┤
│ identity   │ [0,32)       │ 确定性形状基线：段哈希→LCG 扰动基位置/基尺度   │
│            │              │ （同身份→同形体，确定性种子）                  │
│ cognition  │ [32,64)      │ 姿势微调：energy/attention→关节小旋转/位移      │
│ expression │ [64,96)      │ 12 blendshape 驱动面部高斯形变（嘴/眼/眉/颊 position/scale/rotation，连续强度缩放）│
│ state      │ [96,128)     │ 颜色/稳定度：entropy/eci→颜色偏移 + opacity    │
└────────────┴──────────────┴───────────────────────────────────────────────┘

诚实标注（P102）：本分期输出为**合成占位形体**——由确定性规则把 latent
映射到参数化椭球骨架，**未经训练、不具备真实解剖学/光学质量**，仅作为
世界模型"形象"通路的结构占位，供后续可微生成器替换。

L8 零回归：enabled=false / 非法输入 / 无身份段 / 配置加载失败
→ 中性缺省（标准站姿、中性灰蓝、标准 opacity），绝不抛异常打断主循环。

依赖（顶层仅轻量）：numpy / hashlib / os / time / typing。
config_router / path_canon 一律在方法内延迟 import（避免链入 whole_brain 整包卡死）。
创建时间：2026-10-05。
"""
from __future__ import annotations

import hashlib
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import logging
_logger = logging.getLogger(__name__)

_CONFIG_NAME = "self_shape"

# 内置兜底缺省（配置加载失败时使用，同样中性）
_FALLBACK_ENABLED = False
_FALLBACK_NEUTRAL_COLOR = [0.45, 0.48, 0.62]

# 表情段兜底肌肉顺序（与 pet_expression.MUSCLE_GROUPS 对齐；配置缺失时使用）
_FALLBACK_MUSCLE_ORDER: List[str] = [
    "fcl_all_joy", "fcl_mth_up", "fcl_mth_large", "fcl_eye_joy",
    "fcl_all_angry", "fcl_brw_angry", "fcl_mth_angry",
    "fcl_all_surprised", "fcl_brw_surprised", "fcl_eye_surprised",
    "fcl_eye_close", "fcl_mth_small",
]

_FALLBACK_BODY_PARTS: List[Dict[str, Any]] = [
    {"name": "pelvis",    "position": [0.0, 0.90, 0.0], "scale": [0.14, 0.10, 0.10],
     "color": [0.42, 0.45, 0.60]},
    {"name": "torso",      "position": [0.0, 1.35, 0.0], "scale": [0.16, 0.22, 0.11],
     "color": [0.45, 0.48, 0.63]},
    {"name": "head",       "position": [0.0, 1.78, 0.0], "scale": [0.11, 0.12, 0.11],
     "color": [0.62, 0.60, 0.66]},
    {"name": "mouth",      "position": [0.0, 1.702, 0.115], "scale": [0.030, 0.014, 0.008],
     "color": [0.50, 0.36, 0.38]},
    {"name": "eye_L",      "position": [-0.040, 1.792, 0.118], "scale": [0.013, 0.007, 0.005],
     "color": [0.32, 0.30, 0.34]},
    {"name": "eye_R",      "position": [0.040, 1.792, 0.118], "scale": [0.013, 0.007, 0.005],
     "color": [0.32, 0.30, 0.34]},
    {"name": "brow_L",     "position": [-0.040, 1.818, 0.112], "scale": [0.015, 0.005, 0.005],
     "color": [0.36, 0.34, 0.38]},
    {"name": "brow_R",     "position": [0.040, 1.818, 0.112], "scale": [0.015, 0.005, 0.005],
     "color": [0.36, 0.34, 0.38]},
    {"name": "cheek_L",    "position": [-0.052, 1.748, 0.100], "scale": [0.011, 0.009, 0.005],
     "color": [0.60, 0.56, 0.62]},
    {"name": "cheek_R",    "position": [0.052, 1.748, 0.100], "scale": [0.011, 0.009, 0.005],
     "color": [0.60, 0.56, 0.62]},
    {"name": "upper_arm_L", "position": [-0.26, 1.48, 0.0], "scale": [0.055, 0.13, 0.055],
     "color": [0.45, 0.48, 0.63]},
    {"name": "upper_arm_R", "position": [0.26, 1.48, 0.0], "scale": [0.055, 0.13, 0.055],
     "color": [0.45, 0.48, 0.63]},
    {"name": "lower_arm_L", "position": [-0.34, 1.16, 0.0], "scale": [0.045, 0.12, 0.045],
     "color": [0.47, 0.50, 0.65]},
    {"name": "lower_arm_R", "position": [0.34, 1.16, 0.0], "scale": [0.045, 0.12, 0.045],
     "color": [0.47, 0.50, 0.65]},
    {"name": "hand_L",     "position": [-0.37, 0.90, 0.0], "scale": [0.04, 0.06, 0.04],
     "color": [0.62, 0.60, 0.66]},
    {"name": "hand_R",     "position": [0.37, 0.90, 0.0], "scale": [0.04, 0.06, 0.04],
     "color": [0.62, 0.60, 0.66]},
    {"name": "upper_leg_L", "position": [-0.10, 0.55, 0.0], "scale": [0.06, 0.16, 0.06],
     "color": [0.40, 0.43, 0.58]},
    {"name": "upper_leg_R", "position": [0.10, 0.55, 0.0], "scale": [0.06, 0.16, 0.06],
     "color": [0.40, 0.43, 0.58]},
    {"name": "lower_leg_L", "position": [-0.10, 0.25, 0.0], "scale": [0.05, 0.14, 0.05],
     "color": [0.42, 0.45, 0.60]},
    {"name": "lower_leg_R", "position": [0.10, 0.25, 0.0], "scale": [0.05, 0.14, 0.05],
     "color": [0.42, 0.45, 0.60]},
    {"name": "foot_L",     "position": [-0.10, 0.06, 0.04], "scale": [0.05, 0.035, 0.08],
     "color": [0.35, 0.37, 0.50]},
    {"name": "foot_R",     "position": [0.10, 0.06, 0.04], "scale": [0.05, 0.035, 0.08],
     "color": [0.35, 0.37, 0.50]},
]


def _project_root() -> str:
    return os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), *([".."] * 4)))


def _load_config() -> Dict[str, Any]:
    """延迟加载 self_shape 配置（方法内 import，避免链入 whole_brain）。

    L8：路由不可用/解析失败 → 返回空 dict（走内置兜底）。
    """
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        data = load_yaml_config(_CONFIG_NAME, required=False) or {}
        return data.get("self_shape", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        _logger.warning("_load_config 执行失败: %s", e)
        return {}


class SelfShapeGenerator:
    """全脑自建 3D 形体生成器（纯推理、确定性、单例）。

    trainable=false：本分期不实现 train_step，不注册为可训练组件。
    """

    _instance: Optional["SelfShapeGenerator"] = None

    @classmethod
    def get_instance(cls) -> "SelfShapeGenerator":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        cfg = _load_config()
        self._cfg: Dict[str, Any] = cfg
        self.enabled: bool = bool(cfg.get("enabled", _FALLBACK_ENABLED))
        self.latent_dim: int = int(cfg.get("latent_dim", 128))
        self.drift_on: bool = bool((cfg.get("drift") or {}).get("enabled", True))

        # 段边界（缺省对齐 self_latent.yaml：各 32）
        segs = cfg.get("segments") or {}
        self._seg = {
            "identity":   (int((segs.get("identity")   or {}).get("start", 0)),
                           int((segs.get("identity")   or {}).get("dim", 32))),
            "cognition":  (int((segs.get("cognition")  or {}).get("start", 32)),
                           int((segs.get("cognition")  or {}).get("dim", 32))),
            "expression": (int((segs.get("expression") or {}).get("start", 64)),
                           int((segs.get("expression") or {}).get("dim", 32))),
            "state":      (int((segs.get("state")      or {}).get("start", 96)),
                           int((segs.get("state")      or {}).get("dim", 32))),
        }
        # 增益/映射系数
        gains = cfg.get("gains") or {}
        self._g_identity = float(gains.get("identity_shape", 0.18))
        self._g_pose = float(gains.get("cognition_pose", 1.0))
        self._g_color = float(gains.get("state_color", 0.35))
        self._g_opacity = float(gains.get("state_opacity", 0.25))
        mp = cfg.get("mapping") or {}
        self._pose_rot = float(mp.get("pose_rotation_rad", 0.35))
        self._pose_disp = float(mp.get("pose_displacement", 0.04))
        self._color_shift = float(mp.get("color_shift", 0.25))
        self._opacity_base = float(mp.get("opacity_base", 0.9))
        self._opacity_ent_drop = float(mp.get("opacity_entropy_drop", 0.4))
        self._opacity_eci_boost = float(mp.get("opacity_eci_boost", 0.15))

        # 面部肌肉映射（P363 配置驱动；enabled=false → 中性脸，不抛异常）
        fmm = cfg.get("face_muscle_mapping") or {}
        self._face_map_enabled = bool(fmm.get("enabled", False))
        self._face_global_gain = float(fmm.get("global_gain", 1.0))
        self._face_intensity_scale = bool(fmm.get("intensity_scale", True))
        order = fmm.get("muscle_order") or _FALLBACK_MUSCLE_ORDER
        self._muscle_order: List[str] = [str(x) for x in order]
        self._muscle_dim = len(self._muscle_order)
        self._face_map: Dict[str, List[Dict[str, Any]]] = {}
        self._face_part_names: Set[str] = set()
        valid_fields = {"position", "scale", "rotation"}
        for mname, entries in (fmm.get("muscles") or {}).items():
            if not isinstance(entries, list):
                continue
            cleaned: List[Dict[str, Any]] = []
            for e in entries:
                if not isinstance(e, dict):
                    continue
                part = e.get("part")
                field = e.get("field")
                axis = e.get("axis")
                amp = e.get("amp")
                if part is None or field not in valid_fields:
                    continue
                try:
                    axis_i = int(axis)
                    amp_f = float(amp)
                except (TypeError, ValueError) as e:
                    _logger.warning("__init__ 执行失败: %s", e)
                    continue
                if axis_i not in (0, 1, 2):
                    continue
                cleaned.append({"part": str(part), "field": str(field),
                                "axis": axis_i, "amp": amp_f})
            if cleaned:
                self._face_map[str(mname)] = cleaned
                for c in cleaned:
                    self._face_part_names.add(c["part"])

        neutral = cfg.get("neutral") or {}
        self._neutral_color = list(neutral.get("color", _FALLBACK_NEUTRAL_COLOR))
        self._neutral_opacity = float(neutral.get("opacity", 0.85))

        pc = cfg.get("pointcloud") or {}
        self._pc_per = int(pc.get("samples_per_gaussian", 20))

        # 部件骨架（配置缺省 → 内置兜底）
        parts = cfg.get("body_parts") or _FALLBACK_BODY_PARTS
        self._parts: List[Dict[str, Any]] = []
        for p in parts:
            self._parts.append({
                "name": str(p.get("name", "part")),
                "position": np.asarray(p.get("position", [0, 0, 0]), dtype=np.float32),
                "scale": np.asarray(p.get("scale", [0.1, 0.1, 0.1]), dtype=np.float32),
                "color": np.asarray(p.get("color", self._neutral_color), dtype=np.float32),
            })

        # 黄金比例面部分区粒子皮肤（升级1/P507：头部连续粒子场 + 功能分区归属，配置驱动 P363）
        fr = cfg.get("face_regions") or {}
        self._face_skin_on = bool(fr.get("enabled", False))
        self._particle_radius = float(fr.get("particle_radius", 0.004))
        self._head_surface_n = int(fr.get("head_surface_particles", 400))
        self._face_thresh = float(fr.get("face_thresh", 0.25))
        self._face_regions: List[Dict[str, Any]] = []
        for r in (fr.get("regions") or []):
            try:
                ny = r.get("ny"); nx = r.get("nx")
                reg = {"name": str(r.get("name", "region")), "muscle": r.get("muscle"),
                       "ny": [float(ny[0]), float(ny[1])]}
                if nx:
                    reg["nx"] = [float(nx[0]), float(nx[1])]
                self._face_regions.append(reg)
            except Exception as e:  # noqa: BLE001 — L8 跳过畸形条目
                _logger.warning("__init__ 执行失败: %s", e)
                continue
        # 全身连续粒子皮肤（升级2/P507：各部件黄金螺旋铺满 + 黄金比例分带，配置驱动 P363）
        bp = cfg.get("body_particles") or {}
        self._body_on = bool(bp.get("enabled", False))
        self._body_per_part = int(bp.get("per_part", 40))
        self._body_radius = float(bp.get("particle_radius", 0.006))
        self._body_golden = float(bp.get("golden", 0.382))
        # 全身运动肌肉驱动（升级3/P507：band→位移场，配置驱动 P363）
        bm = cfg.get("body_muscle_map") or {}
        self._body_muscle_on = bool(bm.get("enabled", False))
        self._body_sway = float(bm.get("limb_sway", 0.015))
        self._body_band_disp: Dict[str, np.ndarray] = {}
        for bn, v in (bm.get("bands") or {}).items():
            try:
                self._body_band_disp[str(bn)] = np.asarray(v, dtype=np.float32).reshape(3)
            except Exception as e:  # noqa: BLE001
                _logger.warning("__init__ 执行失败: %s", e)
                continue
        # 非面部主体部件（面部改走粒子皮肤，不再作为独立高斯；rng 序列零回归）
        self._body_parts: List[Dict[str, Any]] = [
            p for p in self._parts if p["name"] not in self._face_part_names]

    # ── 工具：段切片 ──
    def _slice(self, latent: np.ndarray, seg: str) -> np.ndarray:
        start, dim = self._seg[seg]
        end = min(start + dim, latent.shape[0])
        return latent[start:end].astype(np.float32)

    @staticmethod
    def _half(seg_vec: np.ndarray, which: int) -> float:
        """段内前半(0)/后半(1)的均值（对齐 self_latent 的 half 切分）。"""
        n = seg_vec.shape[0]
        h = n // 2
        if which == 0:
            return float(np.mean(seg_vec[:h])) if h > 0 else 0.5
        return float(np.mean(seg_vec[h:])) if (n - h) > 0 else 0.5

    @staticmethod
    def _quat_z(angle: float) -> np.ndarray:
        """绕 Z 轴小旋转 → 单位四元数 [w,x,y,z]。"""
        h = angle * 0.5
        return np.array([np.cos(h), 0.0, 0.0, np.sin(h)], dtype=np.float32)

    @staticmethod
    def _quat_from_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
        """绕 X/Y/Z 依次小旋转合成单位四元数 [w,x,y,z]。

        合成顺序 q = qz ⊗ qy ⊗ qx（先 X 后 Y 后 Z）；归一化；退化返回单位四元数。
        """
        try:
            hx, hy, hz = rx * 0.5, ry * 0.5, rz * 0.5
            qx = np.array([np.cos(hx), np.sin(hx), 0.0, 0.0], dtype=np.float32)
            qy = np.array([np.cos(hy), 0.0, np.sin(hy), 0.0], dtype=np.float32)
            qz = np.array([np.cos(hz), 0.0, 0.0, np.sin(hz)], dtype=np.float32)

            def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
                w = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3]
                x = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2]
                y = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1]
                z = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0]
                return np.array([w, x, y, z], dtype=np.float32)

            q = _mul(qz, _mul(qy, qx))
            n = float(np.linalg.norm(q))
            if n < 1e-8:
                return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            return (q / n).astype(np.float32)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_quat_from_xyz 执行失败: %s", e)
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    @staticmethod
    def _rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """单位四元数 q[w,x,y,z] 旋转向量 v（Rodrigues 公式）。"""
        try:
            w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
            qv = np.array([x, y, z], dtype=np.float32)
            vv = np.asarray(v, dtype=np.float32)
            return vv + 2.0 * np.cross(qv, np.cross(qv, vv) + w * vv)
        except Exception as e:  # noqa: BLE001
            _logger.warning("_rotate_vec 执行失败: %s", e)
            return np.asarray(v, dtype=np.float32)

    # ── 黄金功能分区归属：头部表面粒子 → 功能区（按归一化 ny/nx/nz）──
    def _assign_face_region(self, nx: float, ny: float, nz: float):
        """返回 (region_name, muscle)；后脑/侧面/未命中带 → ("head", None) 中性。"""
        if nz <= self._face_thresh:
            return "head", None
        for r in self._face_regions:
            if r["ny"][0] <= ny <= r["ny"][1]:
                nxr = r.get("nx")
                if nxr is None or (nxr[0] <= nx <= nxr[1]):
                    return r["name"], r.get("muscle")
        return "head", None

    # ── 主入口：latent → 3D 高斯参数 ──
    def to_gaussians(self, latent: Optional[np.ndarray]) -> Dict[str, Any]:
        """把 self latent 解码为结构化 3D 高斯参数。

        返回 dict：
          positions (N,3) / opacities (N,) / scales (N,3) /
          rotations (N,4) / colors (N,3)  的 np 数组，
          + meta: part_names / latent_hash / timestamp / enabled。
        确定性：同 latent → 逐字节一致。L8：非法/关闭 → 中性缺省站姿。
        """
        meta = {"enabled": 1.0 if self.enabled else 0.0,
                "latent_hash": "", "timestamp": time.time(),
                "note": "合成占位形体，未经训练（P102 诚实标注）"}
        try:
            if not self.enabled or latent is None:
                return self._neutral_result(meta)
            lat = np.asarray(latent, dtype=np.float32).reshape(-1)
            if lat.shape[0] < self.latent_dim:
                return self._neutral_result(meta)

            # 源 latent 哈希（元信息 + 确定性种子源）
            lh = hashlib.sha1(lat[:self.latent_dim].tobytes()).hexdigest()
            meta["latent_hash"] = lh[:16]

            ident = self._slice(lat, "identity")
            cog = self._slice(lat, "cognition")
            exp = self._slice(lat, "expression")
            state = self._slice(lat, "state")

            # ── ① 身份段：确定性形状基线（同身份→同形体）──
            seed = int(lh[:8], 16)
            rng = np.random.default_rng(seed)

            # ── ② 认知段：energy/attention → 姿势微调 ──
            energy = self._half(cog, 0)
            attention = self._half(cog, 1)
            de = (energy - 0.5) * 2.0   # [-1,1]
            da = (attention - 0.5) * 2.0

            # ── ③ 表情段：前 12 维 = 肌肉激活，其后 = intensity（全局倍率）──
            muscle_acts = np.zeros(self._muscle_dim, dtype=np.float32)
            m = min(self._muscle_dim, exp.shape[0])
            if m > 0:
                muscle_acts[:m] = exp[:m]
            if exp.shape[0] > self._muscle_dim:
                intensity = float(np.mean(exp[self._muscle_dim:]))
            else:
                intensity = 0.5

            # 预计算表情形变字典（仅面部部件；enabled=false → 全中性基线）
            face_pos_delta: Dict[str, np.ndarray] = {
                fn: np.zeros(3, dtype=np.float32) for fn in self._face_part_names}
            face_scale_factor: Dict[str, np.ndarray] = {
                fn: np.ones(3, dtype=np.float32) for fn in self._face_part_names}
            face_rot_rad: Dict[str, np.ndarray] = {
                fn: np.zeros(3, dtype=np.float32) for fn in self._face_part_names}
            if self._face_map_enabled and self._muscle_dim > 0:
                iscale = intensity if self._face_intensity_scale else 1.0
                for mi, mname in enumerate(self._muscle_order):
                    act = float(muscle_acts[mi]) if mi < muscle_acts.shape[0] else 0.0
                    if act == 0.0:
                        continue
                    eff = act * self._face_global_gain * iscale
                    for e in self._face_map.get(mname, []):
                        part = e["part"]
                        if part not in face_pos_delta:
                            continue
                        d = eff * e["amp"]
                        ax = e["axis"]
                        if e["field"] == "position":
                            face_pos_delta[part][ax] += d
                        elif e["field"] == "scale":
                            face_scale_factor[part][ax] *= (1.0 + d)
                        else:  # rotation
                            face_rot_rad[part][ax] += d

            # ── ④ 状态段：entropy/eci → 颜色/稳定度 ──
            entropy = self._half(state, 0)
            eci = self._half(state, 1)
            # opacity：基线 - entropy 抖动 + eci 稳定提升
            opacity = (self._opacity_base
                       - self._opacity_ent_drop * max(0.0, entropy)
                       + self._opacity_eci_boost * max(0.0, eci))
            opacity = float(np.clip(opacity, 0.05, 1.0))
            # 颜色偏移：高 entropy → 偏冷/灰，高 eci → 略饱和
            color_shift = (eci - 0.5) * self._color_shift

            n_body = len(self._body_parts)
            body_particles = 0
            if self._body_on and self._body_per_part > 0:
                body_particles = self._body_per_part * max(0, n_body - 1)  # 除 head(头部已 400)
            face_particles = (self._head_surface_n
                              if (self._face_skin_on and self._head_surface_n > 0) else 0)
            n = n_body + body_particles + face_particles
            positions = np.zeros((n, 3), dtype=np.float32)
            scales = np.zeros((n, 3), dtype=np.float32)
            colors = np.zeros((n, 3), dtype=np.float32)
            rotations = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                                (n, 1))
            opacities = np.full((n,), opacity, dtype=np.float32)

            # head 的身份扰动暂存（面部粒子刚体复用；不新增 rng 消耗，
            # 保证旧 15 个非面部主体的 rng 序列逐字节不变）
            head_jp = np.zeros(3, dtype=np.float32)
            head_js = np.zeros(3, dtype=np.float32)
            head_scale_ref = np.ones(3, dtype=np.float32)

            # ── ① 主体部件（15 个非面部；原循环逻辑，rng 序列零回归）──
            for i, part in enumerate(self._body_parts):
                name = part["name"]
                base_pos = part["position"].copy()
                base_scale = part["scale"].copy()
                base_col = part["color"].copy()

                # 身份段基线扰动（确定性 LCG 序列，同 seed → 同扰动）
                jitter_p = (rng.random(3).astype(np.float32) - 0.5) * 2.0
                jitter_s = (rng.random(3).astype(np.float32) - 0.5) * 2.0
                if self.drift_on:
                    base_pos = base_pos + jitter_p * self._g_identity * base_scale
                    base_scale = base_scale * (1.0 + jitter_s * self._g_identity)
                if name == "head":
                    head_jp = jitter_p.copy()
                    head_js = jitter_s.copy()
                    head_scale_ref = part["scale"].copy()

                # 认知段姿势：四肢小幅外展 + 整体微倾
                disp = np.zeros(3, dtype=np.float32)
                rot = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                if self.drift_on:
                    if name.endswith("_L") and ("arm" in name):
                        ang = -de * self._pose_rot * self._g_pose
                        rot = self._quat_z(ang)
                        disp[2] = de * self._pose_disp
                    elif name.endswith("_R") and ("arm" in name):
                        ang = de * self._pose_rot * self._g_pose
                        rot = self._quat_z(ang)
                        disp[2] = -de * self._pose_disp
                    # attention → 整体前后微动
                    disp[1] = da * self._pose_disp

                scale = base_scale
                pos_final = base_pos + disp

                # 状态段颜色偏移
                col = np.clip(base_col + color_shift, 0.0, 1.0)

                positions[i] = pos_final
                scales[i] = scale
                colors[i] = col
                rotations[i] = rot

            # ── ② 全身连续粒子皮肤（各部件黄金螺旋铺满 + 黄金比例分带）──
            body_part_names: List[str] = []
            if body_particles > 0:
                idx = n_body
                golden = 2.399963229728653
                ident_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                for i, part in enumerate(self._body_parts):
                    if part["name"] == "head":
                        continue
                    center = positions[i].copy()
                    scl = scales[i].copy()
                    prot = rotations[i].copy()
                    col = colors[i].copy()
                    has_rot = bool(float(np.abs(prot - ident_q).sum()) > 1e-9)
                    for k in range(self._body_per_part):
                        y = 1.0 - 2.0 * (k + 0.5) / self._body_per_part
                        rr = float(np.sqrt(max(0.0, 1.0 - y * y)))
                        phi = k * golden
                        sx = float(np.cos(phi)) * rr
                        sz = float(np.sin(phi)) * rr
                        off = np.array([sx * scl[0], y * scl[1], sz * scl[2]],
                                       dtype=np.float32)
                        if has_rot:
                            off = self._rotate_vec(prot, off)
                        band = "mid"
                        if y > self._body_golden:
                            band = "upper"
                        elif y < -self._body_golden:
                            band = "lower"
                        p = center + off
                        # 全身运动肌肉驱动（band→位移场；energy 呼吸起伏 + 肢体摆动）
                        if self._body_muscle_on:
                            disp_field = np.zeros(3, dtype=np.float32)
                            bd = self._body_band_disp.get(band)
                            if bd is not None:
                                disp_field += bd * float((energy - 0.5) * 2.0)
                            if self._body_sway > 0 and (
                                    "arm" in part["name"] or "leg" in part["name"]
                                    or "thigh" in part["name"] or "forearm" in part["name"]):
                                disp_field[2] += self._body_sway * de
                            p = p + disp_field
                        positions[idx] = p
                        scales[idx] = np.maximum(np.full(3, self._body_radius,
                                                         dtype=np.float32), 0.002)
                        colors[idx] = col
                        rotations[idx] = ident_q.copy()
                        body_part_names.append("body_%s_%s_%d" % (part["name"], band, k))
                        idx += 1

            # ── ③ 面部粒子皮肤（头部表面连续粒子场 + 黄金功能分区归属 + 肌肉驱动）──
            face_region_names: List[str] = []
            if face_particles > 0:
                head_part = next((p for p in self._body_parts if p["name"] == "head"), None)
                if head_part is not None:
                    hc = head_part["position"].copy()
                    hs = head_part["scale"].copy()
                    if self.drift_on:
                        hc = hc + head_jp * self._g_identity * hs
                        hs = hs * (1.0 + head_js * self._g_identity)
                    att_disp = np.zeros(3, dtype=np.float32)
                    if self.drift_on:
                        att_disp[1] = da * self._pose_disp
                    hc = hc + att_disp
                    # 头部皮肤色（head 色 + 状态偏移 → 连续肤色）
                    base_head_col = np.clip(head_part["color"] + color_shift, 0.0, 1.0)
                    idx = n_body + body_particles
                    golden = 2.399963229728653
                    for i in range(face_particles):
                        # 黄金螺旋均匀铺满头部椭球表面（连续无空隙，非孤立簇）
                        y = 1.0 - 2.0 * (i + 0.5) / face_particles
                        rr = float(np.sqrt(max(0.0, 1.0 - y * y)))
                        phi = i * golden
                        sx = float(np.cos(phi)) * rr
                        sz = float(np.sin(phi)) * rr
                        nx = sx
                        ny = y
                        nz = sz
                        # 黄金功能分区归属（后脑/侧面/未命中 → head 中性）
                        rname, muscle = self._assign_face_region(nx, ny, nz)
                        # 肌肉驱动（blendshape 激活 → 该区粒子位移/缩放/旋转）
                        pos_delta = np.zeros(3, dtype=np.float32)
                        scale_f = np.ones(3, dtype=np.float32)
                        rot_rr = np.zeros(3, dtype=np.float32)
                        if self._face_map_enabled and muscle:
                            if muscle in face_pos_delta:
                                pos_delta = face_pos_delta[muscle]
                            if muscle in face_scale_factor:
                                scale_f = np.maximum(face_scale_factor[muscle], 1e-4)
                            if muscle in face_rot_rad:
                                rot_rr = face_rot_rad[muscle]
                        rq = (self._quat_from_xyz(float(rot_rr[0]), float(rot_rr[1]), float(rot_rr[2]))
                              if float(np.abs(rot_rr).sum()) > 1e-9 else None)
                        p = np.array([sx * hs[0], y * hs[1], sz * hs[2]],
                                     dtype=np.float32) + hc
                        p = p + pos_delta
                        if rq is not None:
                            off = p - hc
                            off = self._rotate_vec(rq, off)
                            p = hc + off
                        scale = np.maximum(np.full(3, self._particle_radius,
                                                   dtype=np.float32) * scale_f, 0.002)
                        positions[idx] = p
                        scales[idx] = scale
                        colors[idx] = base_head_col
                        rotations[idx] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                        face_region_names.append("face_%s_%d" % (rname, i))
                        idx += 1

            part_names = [p["name"] for p in self._body_parts]
            if body_particles > 0:
                part_names.extend(body_part_names)
            if face_particles > 0:
                part_names.extend(face_region_names)

            return {
                "positions": positions,
                "opacities": opacities,
                "scales": scales,
                "rotations": rotations,
                "colors": colors,
                "meta": {**meta, "num_gaussians": n, "part_names": part_names},
            }
        except Exception as e:  # noqa: BLE001 — L8 任何异常 → 中性缺省
            _logger.warning("to_gaussians 执行失败: %s", e)
            return self._neutral_result(meta)

    # ── 中性缺省（L8）──
    def _neutral_result(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        n = len(self._parts)
        positions = np.zeros((n, 3), dtype=np.float32)
        scales = np.zeros((n, 3), dtype=np.float32)
        colors = np.zeros((n, 3), dtype=np.float32)
        rotations = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1))
        for i, p in enumerate(self._parts):
            positions[i] = p["position"]
            scales[i] = p["scale"]
            colors[i] = self._neutral_color
        opacities = np.full((n,), self._neutral_opacity, dtype=np.float32)
        return {
            "positions": positions, "opacities": opacities,
            "scales": scales, "rotations": rotations, "colors": colors,
            "meta": {**meta, "num_gaussians": n,
                     "part_names": [p["name"] for p in self._parts],
                     "degraded": True},
        }

    # ── 确定性点云采样（CPU，种子由 latent 哈希导出）──
    def to_pointcloud(self, latent: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
        """在每个椭球高斯内确定性采样点。返回 {points:(M,3), colors:(M,3)}。

        同 latent → 同采样（rng 种子 = latent 哈希），禁止无种子随机。
        """
        g = self.to_gaussians(latent)
        positions = g["positions"]
        scales = g["scales"]
        colors = g["colors"]
        lh = g["meta"].get("latent_hash", "")
        seed = int(lh[:8], 16) if lh else 0
        rng = np.random.default_rng(seed)

        pts: List[np.ndarray] = []
        cols: List[np.ndarray] = []
        for i in range(positions.shape[0]):
            # 椭球内均匀采样：球心 + scale * 单位球内点
            dirs = rng.normal(size=(self._pc_per, 3)).astype(np.float32)
            dirs /= (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8)
            rad = rng.random((self._pc_per, 1)).astype(np.float32) ** (1.0 / 3.0)
            local = dirs * rad * scales[i].reshape(1, 3)
            pts.append(positions[i].reshape(1, 3) + local)
            cols.append(np.tile(colors[i].reshape(1, 3), (self._pc_per, 1)))
        return {"points": np.concatenate(pts, axis=0).astype(np.float32),
                "colors": np.concatenate(cols, axis=0).astype(np.float32)}

    # ── 导出标准 ASCII PLY 点云 ──
    def export_ply(self, path: str, latent: Optional[np.ndarray] = None) -> str:
        """导出标准 ASCII PLY 点云。path 必须走 path_canon.canonicalize（P382）。

        返回最终写入的绝对路径。
        """
        # path_canon 方法内延迟 import（避免顶层链入）
        try:
            from common.L5_0_core.path_canon import path_canon
            canon = path_canon.canonicalize(path)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("export_ply 执行失败: %s", e)
            canon = path
        abs_path = os.path.join(_project_root_safe(), canon.replace("/", os.sep))
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)

        pc = self.to_pointcloud(latent)
        pts = pc["points"]
        cols = np.clip(pc["colors"] * 255.0, 0, 255).astype(np.uint8)
        n = pts.shape[0]
        lines = [
            "ply", "format ascii 1.0",
            "comment SelfShapeGenerator (synthetic placeholder, untrained)",
            f"element vertex {n}",
            "property float x", "property float y", "property float z",
            "property uchar red", "property uchar green", "property uchar blue",
            "end_header",
        ]
        with open(abs_path, "w", encoding="ascii") as f:
            f.write("\n".join(lines) + "\n")
            for k in range(n):
                f.write(f"{pts[k,0]:.5f} {pts[k,1]:.5f} {pts[k,2]:.5f} "
                        f"{cols[k,0]} {cols[k,1]} {cols[k,2]}\n")
        return abs_path


def _project_root_safe() -> str:
    return _project_root()


__all__ = ["SelfShapeGenerator"]
