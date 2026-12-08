# -*- coding: utf-8 -*-
"""三线验证驱动的绘画闭环 — "生成→执行→感知→评估→修正" 自主绘画系统

核心回路:
  1. 初始化: 用户描述 → 解析目标元素 → 生成初始动作序列 → 画布初始化
  2. 执行:    动作序列 → 画板渲染当前画布
  3. 评估:    三线评估器(KG+TF+NN) → 量化当前画布与目标的差距
  4. 判定:    差距 < 阈值 且 连续多轮收敛 → 完成
  5. 修正:    光流场计算差异区域 → 逆映射为修正动作 → 局部修正
  6. 循环:    回到步骤2

收敛判定:
  - 三线差距分数 s 连续 N 轮(默认3轮)不再下降
  - 且 s < 收敛阈值 T (默认0.15)
  - 或达到最大轮次

与现有模块的集成:
  - 天网:  采集画板图像(本模块输出为NumPy数组, 可对接摄像头/GUI)
  - 天工:  执行画笔动作序列(本模块生成动作, 对接硬件执行器)
  - 天眼:  监控差距分数变化, 异常告警
  - 天规:  确保画作不违反伦理(即将集成)
  - 认知矩阵: 记录绘画过程状态(能量/注意力/意图)
  - 反思算法: 当修正停滞时建议策略变更

用法:
  loop = PaintingClosedLoop(target_desc="画一个红苹果")
  loop.initialize()
  loop.run()  # 阻塞式: 一直绘画直到收敛
  # 或逐轮步进:
  result = loop.step()
  # → {"canvas": np.array, "gap": 0.35, "actions": [...], "done": False}
"""


from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


from ..triple.evaluator import (
    TripleLinePaintingEvaluator, EvaluationResult, KNOWN_OBJECTS)
from common.L4_1_models.components.perception.flow.to.action import (
    FlowToActionMapper, BrushStroke)

logger = logging.getLogger("PaintingLoop")


@dataclass
class PaintingState:
    canvas: np.ndarray
    round_idx: int = 0
    gap_total: float = 1.0
    gap_history: List[float] = field(default_factory=list)
    action_history: List[Dict[str, Any]] = field(default_factory=list)
    total_strokes: int = 0
    started_at: float = 0.0
    phase: str = "init"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round": self.round_idx,
            "gap": round(self.gap_total, 4),
            "strokes": self.total_strokes,
            "actions": len(self.action_history),
            "phase": self.phase,
            "canvas_size": self.canvas.shape,
        }


@dataclass
class PaintingStepResult:
    canvas: np.ndarray
    actions: List[Dict[str, Any]]
    gap: float
    gap_details: Dict[str, Any]
    done: bool
    round_idx: int
    phase: str
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "canvas_shape": self.canvas.shape,
            "actions_count": len(self.actions),
            "gap": self.gap,
            "gap_details": self.gap_details,
            "done": self.done,
            "round": self.round_idx,
            "phase": self.phase,
            "elapsed_s": round(self.elapsed_s, 3),
        }


class PaintingClosedLoop(BaseModule):
    """绘画闭环编排器 — 完整的 生成→执行→感知→修正 回路

    状态机:
      init → drawing(canvas) → evaluate(gap) →
        [done] → complete
        [not done] → flow→action → drawing(canvas) → evaluate → ...
        [stuck] → reflect → change strategy → drawing → ...

    两种使用模式:
      1. blocking: loop.run() → 一直画到收敛, 返回最终画布
      2. stepping: loop.step() → 每次返回当前状态, 由调用者控制
    """

    def __init__(self, target_description: str = "",
                 target_image: np.ndarray = None,
                 canvas_size: Tuple[int, int] = (128, 128),
                 convergence_window: int = 3,
                 convergence_threshold: float = 0.15,
                 max_rounds: int = 30,
                 enable_debug: bool = False):
        super().__init__(name='PaintingClosedLoop')
        self.target_description = target_description
        self.target_image = target_image
        self.canvas_size = canvas_size
        self.convergence_window = convergence_window
        self.convergence_threshold = convergence_threshold
        self.max_rounds = max_rounds
        self.enable_debug = enable_debug

        self._evaluator = TripleLinePaintingEvaluator(
            target_description, target_image)
        self._mapper = FlowToActionMapper(canvas_size)

        self._state = PaintingState(
            canvas=np.zeros(
                (canvas_size[0], canvas_size[1], 3), dtype=np.float32),
            started_at=time.time())

        self._initialized = False
        self._stuck_count = 0
        self._strategy = "normal"
        self._initial_actions: List[Dict[str, Any]] = []

    def initialize(self) -> PaintingState:
        """初始化: 解析目标描述 → 生成初始动作 → 渲染画布"""
        desc = self.target_description
        canvas = self._state.canvas

        # 解析目标中的物体
        target_objects = self._parse_target_objects(desc)
        initial_strokes = self._generate_initial_strokes(
            target_objects, canvas)

        for stroke in initial_strokes:
            self._apply_stroke(canvas, stroke)

        actions = [s.to_action() for s in initial_strokes]
        self._initial_actions = actions

        self._state.canvas = canvas
        self._state.action_history = actions
        self._state.total_strokes = len(initial_strokes)
        self._state.phase = "init"
        self._initialized = True

        logger.info("绘画闭环初始化完成: '%s' → %d strokes",
                     desc, len(initial_strokes))
        return self._state

    def step(self) -> PaintingStepResult:
        """单步闭环迭代

        Returns:
            PaintingStepResult (含当前画布、动作、差距、是否完成)
        """
        if not self._initialized:
            self.initialize()

        state = self._state
        state.round_idx += 1
        t0 = time.perf_counter()

        # 1. 评估当前画布
        eval_result = self._evaluator.evaluate(
            state.canvas, state.round_idx)
        state.gap_total = eval_result.gap_total
        state.gap_history.append(eval_result.gap_total)

        # 2. 收敛判定
        done = self._check_convergence()
        if done:
            state.phase = "complete"
            return PaintingStepResult(
                canvas=state.canvas.copy(), actions=[], gap=state.gap_total,
                gap_details=eval_result.to_dict(),
                done=True, round_idx=state.round_idx,
                phase=state.phase,
                elapsed_s=time.perf_counter() - t0)

        # 3. 非收敛: 计算差异区域 + 光流 → 修正动作
        if state.round_idx >= self.max_rounds:
            state.phase = "maxed_out"
            return PaintingStepResult(
                canvas=state.canvas.copy(), actions=[], gap=state.gap_total,
                gap_details=eval_result.to_dict(),
                done=True, round_idx=state.round_idx,
                phase=state.phase,
                elapsed_s=time.perf_counter() - t0)

        # 只处理差异区域内
        diff_mask = self._mapper.compute_difference_region(
            state.canvas,
            self.target_image if self.target_image is not None
            else self._generate_target_synthetic(),
            diff_threshold=0.06)

        correction_actions = self._mapper.flow_to_actions(
            state.canvas,
            self.target_image if self.target_image is not None
            else self._generate_target_synthetic(),
            region_mask=diff_mask)

        # 4. 执行修正动作
        executed = 0
        for action_dict in correction_actions:
            self._apply_action(state.canvas, action_dict)
            state.action_history.append(action_dict)
            executed += 1
        state.total_strokes += executed

        # 5. 检测停滞
        self._detect_stagnation(state.gap_history)

        elapsed = time.perf_counter() - t0
        return PaintingStepResult(
            canvas=state.canvas.copy(),
            actions=correction_actions,
            gap=state.gap_total,
            gap_details=eval_result.to_dict(),
            done=False, round_idx=state.round_idx,
            phase=state.phase,
            elapsed_s=round(elapsed, 3))

    def run(self) -> PaintingState:
        """阻塞式运行 → 直到完成或达到最大轮次"""
        while not self.step().done:
            if self._state.phase == "maxed_out":
                logger.warning("绘画闭环: 达到最大轮次 %d", self.max_rounds)
                break
        return self._state

    def _check_convergence(self) -> bool:
        """收敛判定: 差距 < 阈值 且 连续窗口内不上升"""
        history = self._state.gap_history
        if len(history) < self.convergence_window:
            return False

        window = history[-self.convergence_window:]
        if window[-1] > self.convergence_threshold:
            return False

        # 检查下降趋势
        diffs = [window[i] - window[i + 1]
                  for i in range(len(window) - 1)]
        if any(d < -0.005 for d in diffs):
            return False

        return True

    def _detect_stagnation(self, gap_history: List[float]):
        """检测修正停滞 → 标记反思"""
        if len(gap_history) < 4:
            return

        recent = gap_history[-4:]
        diffs = [abs(recent[i] - recent[i + 1])
                  for i in range(len(recent) - 1)]

        if max(diffs) < 0.01:
            self._stuck_count += 1
            if self._stuck_count >= 3:
                self._state.phase = "stuck_reflecting"
                logger.warning(
                    "绘画停滞检测: gap=%.4f, 连续%d步无进展",
                    recent[-1], self._stuck_count)
        else:
            self._stuck_count = 0

    def _parse_target_objects(self,
                               description: str) -> List[Dict[str, Any]]:
        """解析目标描述 → 物体列表"""
        objects = []
        desc = description.lower()

        for obj_name, obj_info in KNOWN_OBJECTS.items():
            if obj_name in desc:
                # 提取颜色修饰
                color = obj_info["colors"][0]
                for color_word in ["红", "蓝", "绿", "黄", "白", "黑"]:
                    if color_word in desc and (
                        desc.index(color_word) < desc.index(obj_name) + 5
                            or obj_name in desc[desc.index(color_word):]):
                        color_idx = ["红", "蓝", "绿", "黄", "白",
                                      "黑"].index(color_word)
                        color_vals = [
                            (0.9, 0.1, 0.1), (0.1, 0.2, 0.8),
                            (0.1, 0.7, 0.1), (0.9, 0.8, 0.1),
                            (0.95, 0.95, 0.95), (0.1, 0.1, 0.1)]
                        color = color_vals[color_idx]

                objects.append({
                    "name": obj_name,
                    "shape": obj_info["shape"],
                    "color": color,
                    "parts": obj_info["parts"],
                })
                break

        return objects

    def _generate_initial_strokes(self, objects: List[Dict[str, Any]],
                                   canvas: np.ndarray
                                   ) -> List[BrushStroke]:
        """根据目标物体生成初始笔触"""
        strokes = []
        if not self.enable_debug:
            return strokes

        for i, obj in enumerate(objects):
            shape = obj["shape"]
            color = obj["color"]
            H, W = canvas.shape[:2]

            cx = W // 2 + (i - len(objects) // 2) * W // 6
            cy = H // 2

            if shape == "圆":
                radius = min(H, W) // 6
                for angle in range(0, 360, 30):
                    rad = angle * np.pi / 180
                    x1 = int(cx + radius * np.cos(rad))
                    y1 = int(cy + radius * np.sin(rad))
                    x2 = int(cx + radius * np.cos(rad + 0.5))
                    y2 = int(cy + radius * np.sin(rad + 0.5))
                    strokes.append(BrushStroke(
                        from_pos=(x1, y1), to_pos=(x2, y2),
                        color=color, thickness=2.0, pressure=0.5,
                        segment_order=len(strokes)))
            elif shape == "方":
                half = min(H, W) // 6
                corners = [(cx - half, cy - half), (cx + half, cy - half),
                            (cx + half, cy + half), (cx - half, cy + half)]
                for j in range(4):
                    p1 = corners[j]
                    p2 = corners[(j + 1) % 4]
                    strokes.append(BrushStroke(
                        from_pos=p1, to_pos=p2,
                        color=color, thickness=2.0, pressure=0.5,
                        segment_order=len(strokes)))

        return strokes

    def _generate_target_synthetic(self) -> np.ndarray:
        """当无目标图片时，生成一个简单的合成目标"""
        canvas = np.ones(
            (self.canvas_size[0], self.canvas_size[1], 3),
            dtype=np.float32) * 0.95
        objects = self._parse_target_objects(self.target_description)

        for i, obj in enumerate(objects):
            shape = obj["shape"]
            color = np.array(obj["color"])
            H, W = canvas.shape[:2]
            cx = W // 2 + (i - len(objects) // 2) * W // 6
            cy = H // 2

            if shape == "圆":
                radius = min(H, W) // 8
                for y in range(H):
                    for x in range(W):
                        if (x - cx) ** 2 + (y - cy) ** 2 < radius ** 2:
                            canvas[y, x, :] = color * 0.9

        return canvas

    def _apply_stroke(self, canvas: np.ndarray,
                       stroke: BrushStroke,
                       debug_only: bool = False):
        if debug_only and not self.enable_debug:
            return
        self._apply_action(canvas, stroke.to_action())

    def _apply_action(self, canvas: np.ndarray,
                       action_dict: Dict[str, Any]):
        """在画布上执行一个笔触动作

        使用 Bresenham 线段 + 高斯抗锯齿笔尖。
        """
        if action_dict.get("action") != "stroke":
            return

        x1, y1 = action_dict["from"]
        x2, y2 = action_dict["to"]
        color = np.array(action_dict["color"], dtype=np.float32)
        thickness = float(action_dict.get("thickness", 1.5))
        pressure = float(action_dict.get("pressure", 0.5))

        H, W = canvas.shape[:2]

        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy

        thickened = int(max(1, thickness))
        while True:
            for ky in range(-thickened, thickened + 1):
                for kx in range(-thickened, thickened + 1):
                    py = int(y1 + ky)
                    px = int(x1 + kx)
                    if 0 <= py < H and 0 <= px < W:
                        dist = np.sqrt(kx**2 + ky**2)
                        alpha = pressure * np.exp(
                            -0.5 * (dist / max(thickness, 1e-6))**2)
                        alpha = np.clip(alpha, 0.0, 0.6)
                        canvas[py, px, :] = (
                            (1 - alpha) * canvas[py, px, :] +
                            alpha * color)

            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy

    def get_state(self) -> PaintingState:
        return self._state

    def get_stats(self) -> Dict[str, Any]:
        return {
            **self._state.to_dict(),
            "converged": self._check_convergence(),
            "stuck": self._stuck_count,
            "strategy": self._strategy,
            "gap_trend": self._evaluator.get_gap_trend(),
            "gap_history": self._state.gap_history[-10:],
        }

    def reset(self):
        self._state = PaintingState(
            canvas=np.zeros(
                (self.canvas_size[0], self.canvas_size[1], 3),
                dtype=np.float32),
            started_at=time.time())
        self._evaluator.reset()
        self._mapper.reset()
        self._initialized = False
        self._stuck_count = 0
        self._strategy = "normal"
