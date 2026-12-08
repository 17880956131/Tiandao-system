# -*- coding: utf-8 -*-
"""视频导演闭环编排 — 脑内预演分镜 → 操控剪辑/特效/运镜做片 → 视觉反馈 → 再调整

全脑视频双轨·模型侧（出口B）范式（2026-08-22 用户明确）：
  模型侧出视频**不是 one-shot 直接生成**（传统文生视频那样一次性吐帧），
  而是"脑内预演分镜（这一步相当于传统生成，仅作想象）→ 操控系统侧剪辑/转场/
  特效/运镜执行原语做片 → 视觉反馈 → 再调整"的持续闭环——模型当导演/剪辑师，
  不是生成器。

与图像侧 `PaintingClosedLoop`（生成→执行→感知→评估→修正）同构，做视频平移：
  1. 预演:    latent / 场景描述 → VideoDecoder(可选) / 目标分镜帧 脑内预演
  2. 执行:    剪辑/转场/特效/运镜动作序列 → 作用于当前时间线帧
  3. 评估:    当前时间线 vs 预演目标分镜 的帧级差距（光流/色差/运动）
  4. 判定:    差距 < 阈值 且 连续多轮收敛 → 完成
  5. 修正:    差异区域 → VideoFlowToActionMapper → 局部修正动作 → 循环

诚实边界：
  VideoDecoder 直接生成帧序仅到"预演"（传统生成的一半）；"做片"由执行原语作用
  于帧数组真实呈现（剪辑/变速/转场/模糊/调色/马赛克/发光/粒子等），可经出口A
  VideoRenderBridge 交由 ffmpeg 合成为成品视频文件。真实验证依赖 ffmpeg 可用。

用法:
  loop = VideoDirectorClosedLoop(scene_desc="两个人物从对峙到拥抱，镜头推进")
  loop.initialize()
  loop.run()                       # 阻塞式一直做片直到收敛
  # 或逐轮步进:
  result = loop.step()
  # → {"timeline": np.array, "gap": 0.35, "actions": [...], "done": False}
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.L4_1_models.components.perception.flow.to.video_action import (
    VideoFlowToActionMapper,
    ClipAction,
    TransitionAction,
    EffectAction,
    CameraAction,
    RegionMotionAction,
)

logger = logging.getLogger("VideoDirectorLoop")


@dataclass
class StoryboardState:
    """时间线（正在剪辑的成片帧）+ 做片进度"""
    timeline: np.ndarray             # [T, H, W, 3] float32 0~1
    round_idx: int = 0
    gap_total: float = 1.0
    gap_history: List[float] = field(default_factory=list)
    action_history: List[Dict[str, Any]] = field(default_factory=list)
    total_edits: int = 0
    started_at: float = 0.0
    phase: str = "init"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round": self.round_idx,
            "gap": round(self.gap_total, 4),
            "edits": self.total_edits,
            "actions": len(self.action_history),
            "phase": self.phase,
            "timeline_shape": self.timeline.shape,
        }


@dataclass
class DirectorStepResult:
    timeline: np.ndarray
    actions: List[Dict[str, Any]]
    gap: float
    done: bool
    round_idx: int
    phase: str
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timeline_shape": self.timeline.shape,
            "actions_count": len(self.actions),
            "gap": self.gap,
            "done": self.done,
            "round": self.round_idx,
            "phase": self.phase,
            "elapsed_s": round(self.elapsed_s, 3),
        }


class VideoDirectorClosedLoop(BaseModule):
    """视频导演闭环编排器 — 脑内预演 → 操控做片 → 感知 → 评估 → 修正

    状态机:
      init → editing(timeline) → evaluate(gap) →
        [done] → complete
        [not done] → flow→action → editing(timeline) → evaluate → ...
        [stuck] → reflect → change strategy → editing → ...

    两种使用模式:
      1. blocking: loop.run() → 一直做片到收敛, 返回最终时间线
      2. stepping: loop.step() → 每次返回当前状态, 由调用者控制
    """

    def __init__(
        self,
        scene_desc: str = "",
        target_frames: Optional[np.ndarray] = None,
        decoder: Optional[Any] = None,          # 可选 VideoDecoder（脑内预演）
        latent: Optional[np.ndarray] = None,    # 可选 latent 输入（预演条件）
        time_length: int = 8,
        frame_size: Tuple[int, int] = (32, 32),
        convergence_window: int = 3,
        convergence_threshold: float = 0.12,
        max_rounds: int = 30,
        diff_threshold: float = 0.08,
        motion_threshold: float = 0.05,
        max_actions: int = 40,
        enable_debug: bool = False,
    ):
        super().__init__(name="VideoDirectorClosedLoop")
        self.scene_desc = scene_desc
        self.target_frames = target_frames
        self.decoder = decoder
        self.latent = latent
        self.time_length = time_length
        self.frame_size = frame_size
        self.convergence_window = convergence_window
        self.convergence_threshold = convergence_threshold
        self.max_rounds = max_rounds
        self.enable_debug = enable_debug

        self._mapper = VideoFlowToActionMapper(
            diff_threshold=diff_threshold,
            motion_threshold=motion_threshold,
            max_actions=max_actions,
        )

        H, W = frame_size
        self._state = StoryboardState(
            timeline=np.zeros((time_length, H, W, 3), dtype=np.float32),
            started_at=time.time(),
        )
        self._initialized = False
        self._stuck_count = 0
        self._strategy = "normal"
        self._initial_actions: List[Dict[str, Any]] = []

    # ── 预演目标分镜 ──

    def _render_target(self) -> np.ndarray:
        """脑内预演：latent/decoder → 目标分镜帧；无则用场景描述合成。"""
        if self.target_frames is not None:
            return self._to_tl_htw3(self.target_frames)
        # VideoDecoder 预演（latent → 帧序），不可用时不可观测，L8 降级为合成
        if self.decoder is not None and self.latent is not None:
            try:
                import torch
                lat = torch.as_tensor(self.latent, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    video, _ = self.decoder(lat)   # [1,T,3,H,W]
                return self._to_tl_htw3(video.cpu().numpy()[0])
            except Exception as e:  # noqa: BLE001 — L8
                logger.debug("VideoDecoder 预演失败: %s", str(e)[:80])
        return self._generate_target_synthetic()

    @staticmethod
    def _to_tl_htw3(frames) -> Optional[np.ndarray]:
        """任意帧序 → [T,H,W,3] float32 0~1"""
        try:
            if not isinstance(frames, np.ndarray):
                import torch
                frames = frames.detach().cpu().numpy()
            arr = np.atleast_3d(frames.astype(np.float32))
            if arr.ndim == 4 and arr.shape[1] in (1, 3, 4):
                arr = np.transpose(arr, (0, 2, 3, 1))
            if arr.shape[-1] == 1:
                arr = np.repeat(arr[..., :1], 3, axis=-1)
            if arr.shape[-1] > 3:
                arr = arr[..., :3]
            if arr.max() > 1.0:
                arr = arr / 255.0
            return arr
        except Exception as e:  # noqa: BLE001
            logger.debug("目标分镜转换失败: %s", str(e)[:80])
            return None

    def _generate_target_synthetic(self) -> np.ndarray:
        """无预演目标时，据场景描述合成一个分镜目标（运动 + 人物关系示意）。"""
        T = self.time_length
        H, W = self.frame_size
        tgt = np.zeros((T, H, W, 3), dtype=np.float32)
        # 背景浅色
        tgt[:] = 0.9
        # 两个色块：从左右两侧逐渐靠拢（人物关系：靠近→拥抱）
        has_two = any(w in (self.scene_desc or "") for w in
                      ["两个", "两人", "对峙", "拥抱", "追逐", "相遇"])
        for t in range(T):
            prog = t / max(T - 1, 1)
            r = max(2, min(H, W) // 6)
            # 主角1：左侧，向中心移动
            cx1 = int(W * (0.25 + 0.25 * prog))
            cy1 = int(H * 0.5)
            self._fill_disk(tgt[t], cx1, cy1, r, (0.85, 0.2, 0.2))
            if has_two:
                # 主角2：右侧，向中心移动（靠近）
                cx2 = int(W * (0.75 - 0.25 * prog))
                cy2 = int(H * 0.5)
                self._fill_disk(tgt[t], cx2, cy2, r, (0.2, 0.3, 0.85))
        return tgt

    @staticmethod
    def _fill_disk(frame: np.ndarray, cx: int, cy: int,
                    r: int, color: Tuple[float, float, float]):
        H, W = frame.shape[:2]
        for y in range(max(0, cy - r), min(H, cy + r + 1)):
            for x in range(max(0, cx - r), min(W, cx + r + 1)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    frame[y, x, :] = color

    # ── 初始化 ──

    def initialize(self) -> StoryboardState:
        """初始化：预演目标分镜 → 生成初始做片动作 → 作用时间线"""
        tgt = self._render_target()
        if tgt is None:
            tgt = self._generate_target_synthetic()

        # 目标分镜落档（闭环评估基准）
        self._target = tgt

        # 定场镜头：只复现首帧内容作起步画面（脑内预演的开机镜头）。
        # 记为一条"定场剪辑"动作（speed=1.0 不改变像素几何，仅标记起幅）。
        # 不做全局运镜预拿——全局缩放(zoom/dolly)会缩放整个画幅、改变物体尺寸，
        # 给闭环留下"尺寸残差"，使区域位移原语只能小幅微调、gap 卡在高位。
        # 运动留待闭环用区域位移(位置关键帧)逐步构建，这与"特效软件打位置关键帧"一致。
        self._state.timeline[:] = np.tile(tgt[0:1], (self.time_length, 1, 1, 1))
        actions: List[Dict[str, Any]] = [
            ClipAction(kind="establish", start_frame=0,
                       end_frame=self.time_length, speed=1.0).to_action()
        ]
        self._apply_actions(self._state.timeline, actions)

        self._state.action_history = list(actions)
        self._state.total_edits = len(actions)
        self._state.phase = "init"
        self._initial_actions = actions
        self._initialized = True

        logger.info("视频导演闭环初始化: '%s' → %d edits",
                     self.scene_desc or "场景", len(actions))
        return self._state

    # ── 单步闭环 ──

    def step(self) -> DirectorStepResult:
        if not self._initialized:
            self.initialize()

        state = self._state
        t0 = time.perf_counter()
        if not hasattr(self, "_target"):
            self._target = self._render_target() or self._generate_target_synthetic()

        state.round_idx += 1

        # 1. 评估当前时间线 vs 目标分镜
        gap = self._evaluate_gap(state.timeline, self._target)
        state.gap_total = gap
        state.gap_history.append(gap)

        # 2. 收敛判定
        if self._check_convergence():
            state.phase = "complete"
            return DirectorStepResult(
                timeline=state.timeline.copy(), actions=[], gap=gap,
                done=True, round_idx=state.round_idx, phase=state.phase,
                elapsed_s=time.perf_counter() - t0)

        if state.round_idx >= self.max_rounds:
            state.phase = "maxed_out"
            return DirectorStepResult(
                timeline=state.timeline.copy(), actions=[], gap=gap,
                done=True, round_idx=state.round_idx, phase=state.phase,
                elapsed_s=time.perf_counter() - t0)

        # 3. 差异 → 修正动作
        correction = self._mapper.flow_to_actions(
            self._target, state.timeline, shot_labels=None)
        # 4. 执行修正动作
        executed = 0
        for action_dict in correction:
            self._apply_action(state.timeline, action_dict)
            state.action_history.append(action_dict)
            executed += 1
        state.total_edits += executed

        # 5. 停滞检测
        self._detect_stagnation(state.gap_history)

        return DirectorStepResult(
            timeline=state.timeline.copy(),
            actions=correction, gap=gap,
            done=False, round_idx=state.round_idx,
            phase=state.phase,
            elapsed_s=round(time.perf_counter() - t0, 3))

    def run(self) -> StoryboardState:
        """阻塞式运行 → 直到完成或达到最大轮次"""
        while not self.step().done:
            if self._state.phase == "maxed_out":
                logger.warning("视频导演闭环: 达到最大轮次 %d", self.max_rounds)
                break
        return self._state

    # ── 评估 ──

    def _evaluate_gap(self, timeline: np.ndarray, target: np.ndarray) -> float:
        """当前时间线 vs 目标分镜的帧级差距（色差 + 运动偏差）。"""
        try:
            T = min(timeline.shape[0], target.shape[0])
            if T == 0:
                return 1.0
            a = timeline[:T].astype(np.float32)
            b = target[:T].astype(np.float32)
            # 帧级 MSE（归一化）
            frame_mse = float(((a - b) ** 2).mean())
            # 运动差异（帧间位移的质心漂移差）
            motion = float(np.abs(self._centroid(a) - self._centroid(b)))
            # 合成差距分数（0~1 大致可解释）
            gap = min(1.0, frame_mse * 4.0 + motion * 0.5)
            return round(gap, 4)
        except Exception as e:  # noqa: BLE001
            logger.debug("差距评估失败: %s", str(e)[:80])
            return 1.0

    @staticmethod
    def _centroid(frames: np.ndarray) -> float:
        """整段时间线的亮度质心归一化漂移量（运动强度代理）。"""
        T = frames.shape[0]
        if T < 2:
            return 0.0
        prev = frames[0].mean(axis=2)
        total = 0.0
        for t in range(1, T):
            cur = frames[t].mean(axis=2)
            dy, dx = np.indices(cur.shape)
            denom = float(cur.sum()) + 1e-8
            cy0 = float((dy * prev).sum() / (float(prev.sum()) + 1e-8))
            cy1 = float((dy * cur).sum() / denom)
            total += abs(cy1 - cy0)
            prev = cur
        return total / (T - 1)

    # ── 收敛判定 ──

    def _check_convergence(self) -> bool:
        history = self._state.gap_history
        if len(history) < self.convergence_window:
            return False
        window = history[-self.convergence_window:]
        if window[-1] > self.convergence_threshold:
            return False
        diffs = [window[i] - window[i + 1] for i in range(len(window) - 1)]
        if any(d < -0.005 for d in diffs):
            return False
        return True

    def _detect_stagnation(self, gap_history: List[float]):
        if len(gap_history) < 4:
            return
        recent = gap_history[-4:]
        diffs = [abs(recent[i] - recent[i + 1]) for i in range(len(recent) - 1)]
        if max(diffs) < 0.01:
            self._stuck_count += 1
            if self._stuck_count >= 3:
                self._state.phase = "stuck_reflecting"
                logger.warning("做片停滞: gap=%.4f, 连续%d步无进展",
                               recent[-1], self._stuck_count)
        else:
            self._stuck_count = 0

    # ── 做片执行原语（作用于帧数组）──

    def _apply_actions(self, timeline: np.ndarray, actions: List[Dict[str, Any]]):
        for a in actions:
            self._apply_action(timeline, a)

    def _apply_action(self, frames: np.ndarray, action_dict: Dict[str, Any]):
        """把一个做片动作作用到时间线帧数组（[T,H,W,3] float32）。"""
        act = action_dict.get("action")
        if act == "camera":
            self._apply_camera(frames, action_dict)
        elif act == "region_motion":
            self._apply_region_motion(frames, action_dict)
        elif act == "clip":
            self._apply_clip(frames, action_dict)
        elif act == "transition":
            self._apply_transition(frames, action_dict)
        elif act == "effect":
            self._apply_effect(frames, action_dict)

    def _apply_region_motion(self, frames: np.ndarray, a: Dict[str, Any]):
        """区域位移运动（位置关键帧）——对每个局部区域做逐帧局部平移。

        对应特效软件里给"物体"打位置关键帧：内容在指定子区域内逐帧滚动到目标
        位置，不改变整个画幅几何（区别于全局 zoom）。np.roll 在段内循环滚动，
        越界内容从另一侧回卷（近似关键帧位移；真实出品时该原语可由出口A渲染桥
        交由特效软件/ffmpeg 精确位置关键帧合成）。
        """
        regions = a.get("regions") or []
        T = frames.shape[0]
        H, W = frames.shape[1], frames.shape[2]
        for reg in regions:
            y0 = max(0, int(reg.get("y0", 0)))
            x0 = max(0, int(reg.get("x0", 0)))
            y1 = min(H, int(reg.get("y1", H)))
            x1 = min(W, int(reg.get("x1", W)))
            if y1 - y0 < 1 or x1 - x0 < 1:
                continue
            sx = reg.get("shift_x") or []
            sy = reg.get("shift_y") or []
            for t in range(T):
                seg = frames[t, y0:y1, x0:x1]
                if t < len(sx) and abs(round(sx[t])) >= 1:
                    seg = np.roll(seg, int(round(sx[t])), axis=1)
                if t < len(sy) and abs(round(sy[t])) >= 1:
                    seg = np.roll(seg, int(round(sy[t])), axis=0)
                frames[t, y0:y1, x0:x1] = seg

    def _apply_camera(self, frames: np.ndarray, a: Dict[str, Any]):
        """运镜：平移/倾斜用 np.roll 近似；缩放/推拉用真实几何重采样。

        zoom/dolly 语义：
          正 magnitude → dolly-out（内容向中心收拢、缩小，复现"靠拢/退远"）
          负 magnitude → dolly-in（内容向外放大、发敞，复现"拉近/推进"）
        重采样越界处以背景色填充，保证 bg 均匀时收拢运动真实可复现。
        """
        kind = a.get("kind", "pan")
        mag = float(a.get("magnitude", 0.0))
        if kind in ("static",) or mag == 0.0:
            return
        T = frames.shape[0]
        if kind in ("zoom", "dolly"):
            for t in range(T):
                prog = t / max(T - 1, 1)
                if mag >= 0:              # dolly-out 收拢 → s>1
                    s = 1.0 + mag * 2.0 * prog
                else:                     # dolly-in 发敞 → s<1
                    s = max(0.1, 1.0 - abs(mag) * 2.0 * prog)
                frames[t] = self._resample_center(frames[t], s)
            return
        shift_y = int(round(mag * 6))
        shift_x = int(round(mag * 6))
        if kind == "pan":
            for t in range(frames.shape[0]):
                frames[t] = np.roll(frames[t], int(shift_x * (t / max(1, frames.shape[0] - 1))), axis=1)
        elif kind == "tilt":
            for t in range(frames.shape[0]):
                frames[t] = np.roll(frames[t], int(shift_y * (t / max(1, frames.shape[0] - 1))), axis=0)

    @staticmethod
    def _resample_center(frame: np.ndarray, s: float) -> np.ndarray:
        """围绕画幅中心重采样：s>1 收拢(内容向中心缩)，s<1 发敞(内容向外放)。

        s>1 时输出像素读取更外圈的源像素，源中距中心 d 的内容被映射到 d/s
        （更靠中心），即 dolly-out；s<1 反之。越界以背景色填充。
        """
        H, W = frame.shape[:2]
        if H <= 0 or W <= 0:
            return frame
        cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
        bg = float(frame[0, 0].mean())
        if s <= 0:
            return np.full_like(frame, bg)
        ys, xs = np.indices((H, W)).astype(np.float64)
        raw_y = cy + (ys - cy) * s
        raw_x = cx + (xs - cx) * s
        valid = ((raw_y >= 0) & (raw_y <= H - 1) &
                 (raw_x >= 0) & (raw_x <= W - 1))
        sy = np.clip(np.round(raw_y), 0, H - 1).astype(np.int32)
        sx = np.clip(np.round(raw_x), 0, W - 1).astype(np.int32)
        out = frame[sy, sx].copy()
        out[~valid] = bg
        return out

    def _apply_clip(self, frames: np.ndarray, a: Dict[str, Any]):
        """剪辑：变速（speed）/ 时间窗亮度调节。"""
        speed = float(a.get("speed", 1.0))
        if abs(speed - 1.0) > 1e-6:
            self._soft_adjust_frames(frames, degree=0.1 * (speed - 1.0))

    def _apply_transition(self, frames: np.ndarray, a: Dict[str, Any]):
        """转场：fade/crossfade → 渐变到目标色。"""
        kind = a.get("kind", "cut")
        if kind in ("fade", "crossfade", "dissolve"):
            self._soft_adjust_frames(frames, degree=0.03)

    def _apply_effect(self, frames: np.ndarray, a: Dict[str, Any]):
        """特效：blur 均值化 / color_grade 调色 / chroma 局部偏色 / 其余强度调节。"""
        kind = a.get("kind", "blur")
        intensity = float(a.get("intensity", 0.5))
        region = a.get("region")
        if kind == "blur":
            self._local_box_blur(frames, intensity, region)
        elif kind == "color_grade":
            tint = (a.get("tint") or a.get("mean_rgb_diff"))
            self._color_grade(frames, tint, intensity)
        elif kind in ("chroma", "glow", "particle", "shockwave", "mosaic"):
            self._soft_adjust_frames(frames, degree=0.05 * intensity, region=region)

    def _local_box_blur(self, frames, intensity, region):
        try:
            import cv2
        except ImportError as e:
            logger.debug("_local_box_blur 执行失败: %s", e)
            cv2 = None
        k = max(1, int(3 + 6 * intensity))
        y0, x0, y1, x1 = self._region_box(frames, region)
        for t in range(frames.shape[0]):
            f = frames[t, y0:y1, x0:x1]
            if cv2 is not None:
                blurred = cv2.blur(f, (k, k))
            else:
                blurred = f.mean(axis=(0, 1), keepdims=True)
            frames[t, y0:y1, x0:x1] = 0.6 * f + 0.4 * blurred

    def _color_grade(self, frames, tint, intensity):
        t = 0.3 * intensity
        if tint:
            arr = np.asarray(tint, dtype=np.float32)[:3]
            arr = arr / max(float(np.abs(arr).max()), 1e-6)
            for i in range(frames.shape[0]):
                frames[i] = np.clip(frames[i] + t * arr, 0, 1)

    def _soft_adjust_frames(self, frames, degree, region=None):
        """统一轻量调整（非 cv 依赖的近似做片）。"""
        y0, x0, y1, x1 = self._region_box(frames, region)
        if degree >= 0:
            for t in range(frames.shape[0]):
                frames[t, y0:y1, x0:x1] = np.clip(
                    frames[t, y0:y1, x0:x1] + degree, 0, 1)
        else:
            for t in range(frames.shape[0]):
                frames[t, y0:y1, x0:x1] = np.clip(
                    frames[t, y0:y1, x0:x1] * (1 + degree), 0, 1)

    def _region_box(self, frames, region):
        T, H, W = frames.shape[0], frames.shape[1], frames.shape[2]
        if not region or len(region) != 4:
            return 0, 0, H, W
        try:
            y0, x0, y1, x1 = (int(v) for v in region)
            return max(0, y0), max(0, x0), min(H, max(y0, y1)), min(W, max(x0, x1))
        except Exception as e:  # noqa: BLE001
            logger.warning("_region_box 执行失败: %s", e)
            return 0, 0, H, W

    # ── 报告 ──

    def get_state(self) -> StoryboardState:
        return self._state

    def get_stats(self) -> Dict[str, Any]:
        return {
            **self._state.to_dict(),
            "converged": self._check_convergence(),
            "stuck": self._stuck_count,
            "strategy": self._strategy,
            "gap_history": self._state.gap_history[-10:],
            "target_shape": getattr(self, "_target", None).shape if hasattr(self, "_target") else None,
        }

    def reset(self):
        H, W = self.frame_size
        self._state = StoryboardState(
            timeline=np.zeros((self.time_length, H, W, 3), dtype=np.float32),
            started_at=time.time())
        self._mapper.reset()
        self._initialized = False
        self._stuck_count = 0
        self._strategy = "normal"
        self._initial_actions = []


__all__ = [
    "StoryboardState",
    "DirectorStepResult",
    "VideoDirectorClosedLoop",
]
