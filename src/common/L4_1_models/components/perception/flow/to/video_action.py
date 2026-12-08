# -*- coding: utf-8 -*-
"""视频做片执行原语 — 脑内预演分镜 → 剪辑/转场/特效/运镜动作序列

延续图像侧 `action.py`（BrushStroke/BrushAction/FlowToActionMapper）的原语范式，
把"导演/剪辑师做片"的每一步离散化为可序列化的执行动作：

  camera     运镜（pan/tilt/zoom/dolly/orbit）
  clip       剪辑（cut/trim/splice/loop/speed）
  transition 转场（cut/fade/crossfade/dissolve/whip）
  effect     特效（chroma/glow/mosaic/blur/color_grade/particle/shockwave）
  region_motion  区域位移运动（位置关键帧：局部物体平移，特效软件式做片）

逆向设计（与 FlowToActionMapper 同构）:
  传统: 视频A→视频B 的帧间运动 = 观察到的运动
  做片: 当前时间线帧 → 预演分镜帧 的时序差异 = 需要补拍/修正/加特效的区域

用法:
  mapper = VideoFlowToActionMapper()
  actions = mapper.flow_to_actions(target_frames, current_frames)
  # → [{"action": "effect", "kind": "color_grade", "intensity": 0.7, ...}]
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("VideoFlowToAction")


# ── 运镜动作 ──────────────────────────────────────────────

@dataclass
class CameraAction:
    kind: str                   # pan / tilt / zoom / dolly / orbit
    magnitude: float            # 运动强度（相对比例 0~1）
    duration_frames: int        # 运镜持续帧数
    from_shot: int = 0          # 作用镜头起点
    to_shot: int = 0            # 作用镜头终点

    def to_action(self) -> Dict[str, Any]:
        return {
            "action": "camera",
            "kind": self.kind,
            "magnitude": round(float(self.magnitude), 3),
            "duration_frames": int(self.duration_frames),
            "from_shot": int(self.from_shot),
            "to_shot": int(self.to_shot),
        }


# ── 剪辑动作 ──────────────────────────────────────────────

@dataclass
class ClipAction:
    kind: str                   # cut / trim / splice / loop / speed
    start_frame: int = 0
    end_frame: int = 0
    speed: float = 1.0          # >1 快进, <1 慢放
    params: Dict[str, Any] = field(default_factory=dict)

    def to_action(self) -> Dict[str, Any]:
        return {
            "action": "clip",
            "kind": self.kind,
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "speed": round(float(self.speed), 3),
            **self.params,
        }


# ── 转场动作 ──────────────────────────────────────────────

@dataclass
class TransitionAction:
    kind: str                   # cut / fade / crossfade / dissolve / whip
    duration_frames: int = 8    # 转场持续帧数
    from_shot: int = 0
    to_shot: int = 1

    def to_action(self) -> Dict[str, Any]:
        return {
            "action": "transition",
            "kind": self.kind,
            "duration_frames": int(self.duration_frames),
            "from_shot": int(self.from_shot),
            "to_shot": int(self.to_shot),
        }


# ── 特效动作 ──────────────────────────────────────────────

@dataclass
class EffectAction:
    kind: str                   # chroma / glow / mosaic / blur / color_grade / particle / shockwave
    intensity: float = 0.5      # 强度 0~1
    region: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (y0, x0, y1, x1) 失效即全画幅
    params: Dict[str, Any] = field(default_factory=dict)

    def to_action(self) -> Dict[str, Any]:
        return {
            "action": "effect",
            "kind": self.kind,
            "intensity": round(float(self.intensity), 3),
            "region": [int(v) for v in self.region],
            **self.params,
        }


# ── 区域位移运动（位置关键帧，特效软件式做片）─────────────

@dataclass
class RegionMotionAction:
    duration_frames: int              # 运动持续帧数
    regions: List[Dict[str, Any]] = field(default_factory=list)
    # 每个 region: {"y0","x0","y1","x1","shift_x":[逐帧x位移],"shift_y":[逐帧y位移]}

    def to_action(self) -> Dict[str, Any]:
        return {
            "action": "region_motion",
            "duration_frames": int(self.duration_frames),
            "regions": self.regions,
        }


# ── 统一动作（对齐 BrushAction）───────────────────────────

@dataclass
class VideoEditAction:
    action_type: str            # camera / clip / transition / effect
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"action": self.action_type, **self.params}


class VideoFlowToActionMapper(BaseModule):
    """预演分镜帧序列 → 剪辑/转场/特效/运镜动作序列

    将"脑内预演的目标分镜"与"当前时间线"的帧级差异，映射为离散做片动作：
      目标分镜 → 归一化 → 时间窗聚类 → 动作排序 → 动作序列生成
    """

    def __init__(self, diff_threshold: float = 0.08,
                 motion_threshold: float = 0.05,
                 max_actions: int = 40,
                 min_span_frames: int = 3):
        self.diff_threshold = diff_threshold
        self.motion_threshold = motion_threshold
        self.max_actions = max_actions
        self.min_span_frames = min_span_frames
        self._step = 0
        # 色偏→特效映射（镜像平均色差）
        self._color_lag = np.zeros(3, dtype=np.float32)

    # ── 输入归一化: 任意帧序列 → [T, H, W, 3] ──

    @staticmethod
    def _to_numpy_htw3(frames) -> Optional[np.ndarray]:
        try:
            if isinstance(frames, np.ndarray):
                arr = frames
            else:
                import torch
                arr = frames.detach().cpu().numpy()
            # torch [T,3,H,W] → [T,H,W,3]
            if arr.ndim == 4 and arr.shape[1] in (1, 3, 4):
                arr = np.transpose(arr, (0, 2, 3, 1))
            arr = np.atleast_3d(arr.astype(np.float32))
            if arr.shape[-1] == 1:
                arr = np.repeat(arr[..., :1], 3, axis=-1)
            if arr.shape[-1] > 3:
                arr = arr[..., :3]
            if arr.max() > 1.0:
                arr = arr / 255.0
            return arr
        except Exception as e:  # noqa: BLE001 — L8
            logger.debug("帧序列归一化失败: %s", str(e)[:80])
            return None

    # ── 帧间色差 → 特效强度 ──

    def _rgb_diff_profile(self, target: np.ndarray,
                          current: np.ndarray) -> np.ndarray:
        T = min(target.shape[0], current.shape[0])
        profile = np.zeros((T, 3), dtype=np.float32)
        for t in range(T):
            d = np.abs(target[t] - current[t])
            profile[t] = d.reshape(-1, 3).mean(axis=0)
        return profile

    # ── 主接口：预演分镜 → 做片动作序列 ──

    def flow_to_actions(self, target_frames,
                        current_frames=None,
                        shot_labels: Optional[List[int]] = None
                        ) -> List[Dict[str, Any]]:
        """主接口: 预演分镜(T) → 做片动作序列。

        Args:
            target_frames:  预演分镜帧序列（[T,3,H,W] 或 [T,H,W,3]）
            current_frames: 当前时间线帧序列（None=空时间线，视为"从零拍"）
            shot_labels:    每帧所属镜头号（None=按帧索引分段）

        Returns:
            动作序列列表（空时间线→全片落法；有当前→差异修正动作）
        """
        self._step += 1
        tgt = self._to_numpy_htw3(target_frames)
        if tgt is None or tgt.shape[0] == 0:
            return []

        actions: List[Dict[str, Any]] = []

        # 空时间线 → 目标分镜直接落成"拍"（clip 分段 + 段间转场 + 平均运镜）
        if current_frames is None:
            actions = self._from_empty_timeline(tgt, shot_labels)
        else:
            cur = self._to_numpy_htw3(current_frames)
            if cur is None:
                actions = self._from_empty_timeline(tgt, shot_labels)
            else:
                actions = self._from_current_timeline(tgt, cur, shot_labels)

        return actions[:self.max_actions]

    # ── 空时间线：全片落法 ──

    def _from_empty_timeline(self, tgt: np.ndarray,
                             shot_labels: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        T = tgt.shape[0]
        actions: List[Dict[str, Any]] = []

        # 运镜估计（首帧→中帧质心位移）
        cam = self._estimate_camera(tgt)
        if cam is not None:
            actions.append(cam)

        # 分段为镜头
        segs = self._segment_shots(tgt, shot_labels)
        for i, (s, e) in enumerate(segs):
            if e - s < 1:
                continue
            actions.append(ClipAction(kind="trim", start_frame=s,
                                      end_frame=e).to_action())
            if i + 1 < len(segs):
                actions.append(TransitionAction(
                    kind="crossfade", duration_frames=min(8, max(2, (e - s) // 4)),
                    from_shot=i, to_shot=i + 1).to_action())

        # 全局色彩分级
        mean_rgb = tgt.reshape(-1, 3).mean(axis=0)
        if float(np.abs(mean_rgb[0] - mean_rgb[1]) +
                 np.abs(mean_rgb[1] - mean_rgb[2])) > 0.08:
            actions.append(EffectAction(kind="color_grade",
                                        intensity=0.4,
                                        params={"tint": [round(float(c), 3)
                                                         for c in mean_rgb]}).to_action())
        return actions

    # ── 当前时间线：差异修正 ──

    def _from_current_timeline(self, tgt: np.ndarray, cur: np.ndarray,
                               shot_labels: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        T = min(tgt.shape[0], cur.shape[0])
        actions: List[Dict[str, Any]] = []

        if T < 2:
            return actions

        profile = self._rgb_diff_profile(tgt, cur)
        diff_mag = profile.mean(axis=1)
        mean_diff = float(diff_mag.mean())

        # 区域位移修正：物体级独立平移("两物相向/分离")只能靠位置关键帧复现；
        # 全局 zoom 只缩放整个画幅，无法覆盖这种运动。残差区域原语优先于运镜。
        region = self._estimate_residual_regions(tgt, cur)
        if region is not None:
            actions.append(region)
            return actions

        # 运镜修正：始终用"残差"(当前 vs 目标)，做比例收拢/推进/平移；
        # 绝不复用"绝对目标运动"(只观测目标内部 motion)，否则每轮重复叠加
        # 同一满幅度运动，会把已对齐的时间线再次推远(过冲抖动)。
        cam = self._estimate_residual_camera(tgt, cur)
        if cam is not None:
            actions.append(cam)
            # 运动仍有可纠正残差时，本轮只做运镜。chroma/blur 是破坏性特效，
            # 会模糊/偏色已成形内容，让画面离目标更远，这里一律不发。
            return actions

        # 运动已对齐(残差运镜不再产片)但仍有结构性色偏残留 → 轻调色。
        # 仅做非破坏的色偏校正，不动几何。
        if mean_diff > self.diff_threshold:
            actions.append(EffectAction(
                kind="color_grade", intensity=min(0.5, mean_diff * 2.5),
                params={"mean_rgb_diff": [round(float(v), 3)
                                          for v in profile.mean(axis=0)]}).to_action())
        return actions

    # ── 区域位移原语（位置关键帧）──

    def _estimate_residual_regions(self, tgt: np.ndarray,
                                   cur: np.ndarray) -> Optional[Dict[str, Any]]:
        """残差区域位移：按左右半场逐帧质心差，做阻尼式局部平移(位置关键帧)。

        特效软件式做片：给每个"物体"设位置关键帧，让内容在局部区域内位移到目标
        位置，不改变整个画幅几何(区别于全局 zoom)。左右半场划分是最常见的
        "两物相向/分离"场景默认分区。阻尼步进(×0.9)抑制过冲振荡。
        """
        T = min(tgt.shape[0], cur.shape[0])
        if T < 2:
            return None
        H, W = tgt.shape[1], tgt.shape[2]
        if W < 4:
            return None
        halves = [(0, 0, H, W // 2), (0, W // 2, H, W)]  # 左右半场
        built: List[Dict[str, Any]] = []
        total_mag = 0.0
        for (y0, x0, y1, x1) in halves:
            sx: List[float] = []
            sy: List[float] = []
            mag = 0.0
            for t in range(T):
                ct = self._region_centroid(tgt[t], y0, x0, y1, x1)
                cc = self._region_centroid(cur[t], y0, x0, y1, x1)
                if ct is None or cc is None:
                    sx.append(0.0)
                    sy.append(0.0)
                    continue
                dx = float(np.clip((ct[1] - cc[1]) * 0.9, -3.0, 3.0))
                dy = float(np.clip((ct[0] - cc[0]) * 0.9, -3.0, 3.0))
                sx.append(dx)
                sy.append(dy)
                mag += abs(dx) + abs(dy)
            total_mag += mag
            if len(sx) == 0:
                continue
            built.append({
                "y0": int(y0), "x0": int(x0), "y1": int(y1), "x1": int(x1),
                "shift_x": [round(v, 3) for v in sx],
                "shift_y": [round(v, 3) for v in sy],
            })
        # 平均每帧每方向位移太小 → 视为已对齐，不产片
        avg = total_mag / max(1, T * len(halves) * 2.0)
        if avg < 0.15:
            return None
        return RegionMotionAction(duration_frames=T, regions=built).to_action()

    @staticmethod
    def _region_centroid(frame: np.ndarray, y0: int, x0: int,
                         y1: int, x1: int) -> Optional[Tuple[float, float]]:
        """子区域内**前景**(偏离背景)像素的亮度质心(绝对坐标)。

        若用全区亮度质心，会被高亮背景锚死在区域中心、感知不到运动物体位置；
        必须先用背景色掩出前景(与 _foreground_spread_x 同法)，再对前景做质心。
        空洞→None。
        """
        seg = frame[y0:y1, x0:x1].mean(axis=2)
        bg = float(frame[0, 0].mean())
        fg = np.abs(seg - bg) > 0.1
        w = seg.astype(np.float64) * fg
        total = float(w.sum()) + 1e-8
        if total < 1e-4:
            return None
        ys, xs = np.indices(w.shape)
        return (float((ys * w).sum()) / total + y0,
                float((xs * w).sum()) / total + x0)

    # ── 估计运镜（质心位移→相机动作）──

    def _estimate_camera(self, frames: np.ndarray) -> Optional[Dict[str, Any]]:
        T = frames.shape[0]
        if T < 2:
            return CameraAction(kind="static", magnitude=0.0, duration_frames=T).to_action()
        m = T // 2  # 以中帧为锚
        c0 = self._lum_centroid(frames[0])
        c1 = self._lum_centroid(frames[m])
        dx = float(c1[0] - c0[0])
        dy = float(c1[1] - c0[1])
        tmag = float(np.sqrt(dx * dx + dy * dy))
        # 缩放：前景 x 向散布变化 → 收拢(dolly-out, 正) / 扩散(dolly-in, 负)
        zoom = self._zoom_magnitude(frames)
        if zoom is not None:
            return CameraAction(kind="zoom", magnitude=zoom, duration_frames=T).to_action()
        if tmag >= 0.01:
            kind = "pan" if abs(dx) >= abs(dy) else "tilt"
            return CameraAction(kind=kind, magnitude=min(1.0, tmag * 4.0),
                                duration_frames=T).to_action()
        return None

    def _estimate_residual_camera(self, tgt: np.ndarray,
                                  cur: np.ndarray) -> Optional[Dict[str, Any]]:
        """残差缩放：按当前与目标的前景 x 向散布之比，做阻尼式收敛运镜。

        每轮只走残差的一小部分(阻尼)，避免一步跨过头又反拉回来的正反馈振荡，
        保证闭环朝向"当前散布=目标散布"单调收敛：
          当前散布 > 目标 → 内容还太分散 → dolly-out(正) 向中心收拢；
          当前散布 < 目标 → 内容收过头 → dolly-in(负) 向外拉开。
        """
        T = min(tgt.shape[0], cur.shape[0])
        if T < 2:
            return None
        spread_tgt = self._foreground_spread_x(tgt[T // 2])
        spread_cur = self._foreground_spread_x(cur[T // 2])
        if spread_tgt <= 1e-4:
            return None
        ratio = spread_cur / spread_tgt
        if abs(ratio - 1.0) < 0.04:
            return None  # 已对齐
        # 阻尼步进：比例差做小增益 + 上下限，双向对称，抑制过冲振荡
        mag = float(np.clip(0.6 * (ratio - 1.0), -0.25, 0.25))
        if abs(mag) < 0.03:
            return None
        return CameraAction(kind="zoom", magnitude=mag, duration_frames=T).to_action()

    def _zoom_magnitude(self, frames: np.ndarray) -> Optional[float]:
        """据首/中帧前景 x 向散布变化判断收敛(正)/发散(负)；无明显缩放→None。"""
        T = frames.shape[0]
        if T < 2:
            return None
        m = T // 2
        s0 = self._foreground_spread_x(frames[0])
        sm = self._foreground_spread_x(frames[m])
        if s0 <= 1e-4:
            return None
        ratio = sm / s0
        if ratio < 0.9:      # 收拢
            return min(1.0, float(1.0 - ratio) * 4.0)
        if ratio > 1.1:      # 发散
            return -min(1.0, float(ratio - 1.0) * 4.0)
        return None

    @staticmethod
    def _foreground_spread_x(frame: np.ndarray) -> float:
        """前景(非背景)像素的 x 向加权标准差 → 物体横向散布宽度。"""
        gray = frame.mean(axis=2)
        bg = float(gray[0, 0])
        fg = np.abs(gray - bg) > 0.1
        _, xs = np.indices(fg.shape)
        w = (gray.astype(np.float64) * fg)
        total = w.sum() + 1e-8
        if total <= 1e-8:
            return 0.0
        mean_x = (xs.astype(np.float64) * w).sum() / total
        var_x = (xs.astype(np.float64) ** 2 * w).sum() / total - mean_x * mean_x
        return float(np.sqrt(max(var_x, 0.0)))

    @staticmethod
    def _is_static(frames: np.ndarray) -> bool:
        """当前时间线内部帧间运动是否近乎为零（静止镜头）。"""
        if frames.shape[0] < 2:
            return True
        seq = frames.astype(np.float32)
        diffs = [float(np.abs(seq[t] - seq[t - 1]).mean()) for t in range(1, seq.shape[0])]
        return (sum(diffs) / len(diffs)) < 0.01

    @staticmethod
    def _has_motion(frames: np.ndarray) -> bool:
        """目标分镜内部是否有明显帧间运动。"""
        if frames.shape[0] < 2:
            return False
        seq = frames.astype(np.float32)
        diffs = [float(np.abs(seq[t] - seq[t - 1]).mean()) for t in range(1, seq.shape[0])]
        return (sum(diffs) / len(diffs)) > 1e-4

    @staticmethod
    def _lum_centroid(frame: np.ndarray) -> Tuple[float, float]:
        gray = frame.mean(axis=2)
        lum = gray * (gray > 0.05)
        total = float(lum.sum()) + 1e-8
        ys, xs = np.indices(lum.shape)
        return (float((ys * lum).sum()) / total,
                float((xs * lum).sum()) / total)

    # ── 镜头分段 ──

    def _segment_shots(self, frames: np.ndarray,
                       shot_labels: Optional[List[int]] = None) -> List[Tuple[int, int]]:
        T = frames.shape[0]
        if shot_labels is not None and len(shot_labels) >= T:
            segs: List[Tuple[int, int]] = []
            start = 0
            for t in range(1, T):
                if shot_labels[t] != shot_labels[start]:
                    segs.append((start, t))
                    start = t
            segs.append((start, T))
            return segs

        # 无标签 → 按镜头切换阈值（帧间亮度突变）分段
        segs = []
        start = 0
        for t in range(1, T):
            d = float(np.abs(frames[t].mean() - frames[t - 1].mean()))
            if d > 0.06 and (t - start) >= self.min_span_frames:
                segs.append((start, t))
                start = t
        segs.append((start, T))
        return segs

    # ── 差异时间窗聚类 ──

    def _cluster_spans(self, diff_mag: np.ndarray) -> List[Tuple[int, int]]:
        active = diff_mag > self.diff_threshold
        spans: List[Tuple[int, int]] = []
        T = len(active)
        i = 0
        while i < T:
            if active[i]:
                j = i
                while j < T and active[j]:
                    j += 1
                if (j - i) >= self.min_span_frames:
                    spans.append((i, j))
                i = j
            else:
                i += 1
        return spans

    def reset(self):
        self._step = 0


__all__ = [
    "CameraAction",
    "ClipAction",
    "TransitionAction",
    "EffectAction",
    "RegionMotionAction",
    "VideoEditAction",
    "VideoFlowToActionMapper",
]
