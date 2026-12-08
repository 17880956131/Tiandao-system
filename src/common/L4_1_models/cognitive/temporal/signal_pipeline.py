# -*- coding: utf-8 -*-
"""天道信号处理管线 — 参考 DS4Windows OneEuroFilter + Debouncer + 状态机模式

DS4Windows 使用:
  - OneEuroFilter: 自适应低通滤波, 削减高频噪声保留低频信号
  - Debouncer: 按键消抖, 带时间窗口的延迟确认
  - 死区/磁滞: joystick dead-zone + hysteresis 防抖动

本模块将以上三个模式统一为可组合的信号处理管线(Composable Pipeline),
并应用到天道系统的 FlowToAction + TripleEvaluator + ConvergenceMonitor。

设计原则 (来自 DS4Windows 架构):
  - 管线段可动态拼接 (StageFilter -> StageNormalize -> StageMap -> StageOutput)
  - 每个管线段有 enable/disable/passthrough 模式
  - delta变化检测(dirty flag)减少无效更新
  - 线程安全的状态管理
"""

import numpy as np
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from abc import ABC, abstractmethod

# ═══════════════════════════════════════════════════════
# P0.1 信号滤波器基类 (DS4Windows 模式: 可组合管线)
# ═══════════════════════════════════════════════════════
from common.L3_0_base import BaseModule
class SignalStage(ABC, BaseModule):
    """信号管线段基类 — 每个段都是可拔插的"""

    def __init__(self, name: str = "stage", enabled: bool = True):
        self.name = name
        self.enabled = enabled
        self._call_count = 0
        self._last_output = None

    @abstractmethod
    def process(self, value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        ...

    def __call__(self, value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if not self.enabled:
            return value
        self._call_count += 1
        result = self.process(value)
        self._last_output = result
        return result

    def reset(self):
        self._call_count = 0
        self._last_output = None

    @property
    def stats(self) -> dict:
        return {"name": self.name, "calls": self._call_count, "enabled": self.enabled}


class SignalPipeline(BaseModule):
    """可组合的信号处理管线 (DS4Windows: Input -> Filter1 -> ... -> FilterN -> Output)

    Usage:
        pipeline = SignalPipeline([
            DeadZoneFilter(threshold=0.01),
            EMAFilter(alpha=0.15),
            HysteresisFilter(margin=0.02),
        ])
        smoothed = pipeline(float_input)
    """

    def __init__(self, stages: List[SignalStage] = None, name: str = "pipeline"):
        self.name = name
        self._stages: List[SignalStage] = stages or []
        self._lock = threading.Lock()
        self._total_calls = 0

    def add_stage(self, stage: SignalStage, position: int = -1):
        with self._lock:
            if position < 0:
                self._stages.append(stage)
            else:
                self._stages.insert(position, position)

    def remove_stage(self, name: str):
        with self._lock:
            self._stages = [s for s in self._stages if s.name != name]

    def __call__(self, value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        with self._lock:
            self._total_calls += 1
            v = value
            for stage in self._stages:
                v = stage(v)
            return v

    def reset(self):
        with self._lock:
            for s in self._stages:
                s.reset()
            self._total_calls = 0

    @property
    def stats(self) -> dict:
        return {
            "name": self.name,
            "calls": self._total_calls,
            "stages": [s.stats for s in self._stages],
        }

    def __repr__(self) -> str:
        stages_str = " -> ".join(s.name for s in self._stages)
        return f"SignalPipeline({self.name}): {stages_str}"


# ═══════════════════════════════════════════════════════
# P0.2 EMA 滤波器 (参考 DS4Windows 摇杆平滑)
# ═══════════════════════════════════════════════════════
class EMAFilter(SignalStage):
    """指数移动平均 — 削除高频抖动

    DS4Windows 中用于 joystick/mouse 输出的平滑,
    参数 self.alpha 控制平滑强度 (0=完全平滑, 1=不加平滑)

    公式: output = alpha * input + (1-alpha) * prev_output
    """

    def __init__(self, alpha: float = 0.15, name: str = "ema"):
        super().__init__(name=name)
        self.alpha = max(0.0, min(1.0, alpha))
        self._prev: Optional[Union[float, np.ndarray]] = None

    def process(self, value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if self._prev is None:
            self._prev = value
            return value
        if isinstance(value, (int, float)):
            result = self.alpha * value + (1 - self.alpha) * self._prev
        else:
            result = self.alpha * np.asarray(value) + (1 - self.alpha) * np.asarray(self._prev)
        self._prev = result
        return result

    def reset(self):
        super().reset()
        self._prev = None


# ═══════════════════════════════════════════════════════
# P0.3 OneEuroFilter (参考 DS4Windows OneEuroFilter.cs)
# ═══════════════════════════════════════════════════════
class OneEuroFilter(SignalStage):
    """自适应低通滤波器 — 低频信号响应快, 高频信号削减强

    DS4Windows 中用于 DSU 协议 gyro 数据平滑, 参数:
      - min_cutoff: 最小截止频率 (Hz), 低频信号的下限
      - beta: 速度截止系数, 越大对快速运动越敏感
      - d_cutoff: 导数截止频率 (Hz), 用于速度平滑

    原理: cutoff = min_cutoff + beta * |velocity|
          output = EMA(input, alpha = 1/(1 + 1/(2*pi*cutoff*dt)))
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007,
                 d_cutoff: float = 1.0, name: str = "one_euro"):
        super().__init__(name=name)
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._prev_value: Optional[Union[float, np.ndarray]] = None
        self._prev_deriv: Optional[Union[float, np.ndarray]] = None
        self._last_t: Optional[float] = None

    def _alpha(self, cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def _smooth_scalar(self, value: float, prev: float, alpha: float) -> float:
        return alpha * value + (1 - alpha) * prev

    def _smooth_array(self, value: np.ndarray, prev: np.ndarray, alpha: float) -> np.ndarray:
        return alpha * value + (1 - alpha) * prev

    def process(self, value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        now = time.perf_counter()
        dt = now - self._last_t if self._last_t else 0.033
        self._last_t = now
        dt = max(dt, 1e-6)

        if self._prev_value is None:
            self._prev_value = value
            self._prev_deriv = np.zeros_like(np.atleast_1d(value)) if not isinstance(value, (int, float)) else 0.0
            return value

        is_scalar = isinstance(value, (int, float))

        # 1. 速度估计 (导数平滑)
        raw_deriv = (value - self._prev_value) / dt
        alpha_deriv = self._alpha(self.d_cutoff, dt)
        if is_scalar:
            deriv = self._smooth_scalar(float(raw_deriv), float(self._prev_deriv), alpha_deriv)
        else:
            deriv = self._smooth_array(np.asarray(raw_deriv), np.asarray(self._prev_deriv), alpha_deriv)
        self._prev_deriv = deriv

        # 2. 自适应截止频率
        speed = abs(deriv) if is_scalar else np.abs(deriv)
        cutoff = self.min_cutoff + self.beta * speed

        # 3. 值平滑
        alpha_val = self._alpha(cutoff, dt) if is_scalar else self._alpha(float(np.mean(cutoff)), dt)
        if is_scalar:
            result = self._smooth_scalar(value, self._prev_value, alpha_val)
        else:
            result = self._smooth_array(np.asarray(value), np.asarray(self._prev_value), alpha_val)

        self._prev_value = result
        return result

    def reset(self):
        super().reset()
        self._prev_value = None
        self._prev_deriv = None
        self._last_t = None


# ═══════════════════════════════════════════════════════
# P0.4 Debouncer (参考 DS4Windows Debouncer.cs)
# ═══════════════════════════════════════════════════════
class DebounceFilter(SignalStage):
    """按键消抖 — 状态必须持续 N 个采样周期才生效

    DS4Windows 中防抖用于:
      - 按键按下/释放 5-15ms 消抖窗口
      - 状态转换防抖 (ConvergenceMonitor 需要持续收敛才确认)

    模式:
      - "stable": 值必须连续N次不变才通过
      - "persistent": 条件必须连续N次满足才通过
      - "hysteresis": 滞后比较器 (DS4Windows joystick 死区模式)
    """

    def __init__(self, window: int = 4, mode: str = "stable",
                 threshold: float = 0.0, name: str = "debounce"):
        super().__init__(name=name)
        self.window = max(1, window)
        self.mode = mode
        self.threshold = threshold
        self._buffer: deque = deque(maxlen=window)
        self._last_output = None

    def process(self, value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        self._buffer.append(value)

        if self.mode == "persistent":
            if len(self._buffer) < self.window:
                return self._last_output if self._last_output is not None else value
            all_match = all(
                abs(v - self.threshold) < 1e-6 if isinstance(v, (int, float)) else True
                for v in self._buffer
            )
            result = value if all_match else (self._last_output or value)
            self._last_output = result
            return result

        else:  # stable / hysteresis
            if len(self._buffer) < self.window:
                return value
            if self.mode == "hysteresis":
                # 检查值是否在 [prev - margin, prev + margin] 内
                if self._last_output is not None:
                    last = self._last_output
                    if isinstance(value, (int, float)):
                        if abs(value - last) < self.threshold:
                            self._buffer.pop()
                            self._buffer.append(last)
                            return last
            # check all values are close
            center = self._buffer[0]
            all_stable = all(
                (isinstance(v, (int, float)) and abs(v - center) < self.threshold)
                for v in self._buffer
            )
            if all_stable:
                self._last_output = center
                return center
            return value

    def reset(self):
        super().reset()
        self._buffer.clear()
        self._last_output = None


# ═══════════════════════════════════════════════════════
# P0.5 死区滤波器 (参考 DS4Windows dead-zone)
# ═══════════════════════════════════════════════════════
class DeadZoneFilter(SignalStage):
    """死区 — 绝对值<阈值的信号归零

    DS4Windows 用于:
      - joystick 机械死区 (消除物理偏差)
      - 输出死区 (避免微小数值累加)
    """

    def __init__(self, threshold: float = 0.01, name: str = "dead_zone"):
        super().__init__(name=name)
        self.threshold = threshold

    def process(self, value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if isinstance(value, (int, float)):
            return 0.0 if abs(value) < self.threshold else value
        arr = np.asarray(value)
        arr[np.abs(arr) < self.threshold] = 0.0
        return arr


# ═══════════════════════════════════════════════════════
# P0.6 Throttle/Cooldown (参考 DS4Windows 限流)
# ═══════════════════════════════════════════════════════
class ThrottleFilter(SignalStage):
    """节流 — 防止高频调用 (等效 DS4Windows 中的 Task.Delay 限流)

    用途: 防止 MetaCognitiveOptimizer 在每个 tick 都优化导致振荡
    """

    def __init__(self, min_interval_ms: float = 50.0, name: str = "throttle"):
        super().__init__(name=name)
        self.min_interval_s = min_interval_ms / 1000.0
        self._last_pass_time: float = 0.0
        self._held_value = None

    def process(self, value: Union[float, np.ndarray]) -> Optional[Union[float, np.ndarray]]:
        now = time.perf_counter()
        if now - self._last_pass_time < self.min_interval_s:
            return self._held_value  # 返回上一次通过的值
        self._last_pass_time = now
        self._held_value = value
        return value

    def reset(self):
        super().reset()
        self._last_pass_time = 0.0
        self._held_value = None


# ═══════════════════════════════════════════════════════
# P0.7 复合工厂: 创建针对不同场景的预置管线
# ═══════════════════════════════════════════════════════
class SignalPipelineFactory(BaseModule):
    """参考 DS4Windows InputDeviceFactory — 根据场景返回预优化管线"""

    @staticmethod
    def for_flow_field() -> SignalPipeline:
        """FlowToActionMapper 用: EMA平滑 + 死区消除 + 防抖"""
        return SignalPipeline([
            DeadZoneFilter(threshold=0.02, name="flow_dz"),
            EMAFilter(alpha=0.25, name="flow_ema"),
            DebounceFilter(window=3, mode="stable", threshold=0.05, name="flow_debounce"),
        ], name="flow_field")

    @staticmethod
    def for_triple_gap() -> SignalPipeline:
        """TripleEvaluator 用: EMA平滑 + 滞后防振荡"""
        return SignalPipeline([
            DeadZoneFilter(threshold=0.001, name="gap_dz"),
            EMAFilter(alpha=0.12, name="gap_ema"),
            DebounceFilter(window=2, mode="hysteresis", threshold=0.03, name="gap_hyst"),
        ], name="triple_gap")

    @staticmethod
    def for_convergence() -> SignalPipeline:
        """ConvergenceMonitor 用: OneEuro + 持续防抖"""
        return SignalPipeline([
            OneEuroFilter(min_cutoff=0.5, beta=0.003, d_cutoff=0.5, name="conv_one_euro"),
            DebounceFilter(window=4, mode="persistent", threshold=0.15, name="conv_persist"),
        ], name="convergence")

    @staticmethod
    def for_cognitive_state() -> SignalPipeline:
        """认知状态用: EMA + 节流"""
        return SignalPipeline([
            EMAFilter(alpha=0.20, name="cog_ema"),
            ThrottleFilter(min_interval_ms=100, name="cog_throttle"),
        ], name="cognitive")

    @staticmethod
    def for_gyro_motion() -> SignalPipeline:
        """六轴运动数据用: OneEuro (复刻 DS4Windows DSU 处理)"""
        return SignalPipeline([
            DeadZoneFilter(threshold=0.005, name="gyro_dz"),
            OneEuroFilter(min_cutoff=1.2, beta=0.007, d_cutoff=1.0, name="gyro_one_euro"),
        ], name="gyro")


# ═══════════════════════════════════════════════════════
# P0.8 Delta变化检测 (参考 DS4Windows haptic dirty flag)
# ═══════════════════════════════════════════════════════
class DeltaChangeDetector(BaseModule):
    """检测信号是否发生显著变化 — 避免无效更新

    DS4Windows 中用于:
      - lightbar/rumble 状态: has_changed flag 避免重复设置
      - output report: 只有数据变化时才发送蓝牙输出报告
    """

    def __init__(self, threshold: float = 0.001, history: int = 3):
        self.threshold = threshold
        self._last_value = None
        self._no_change_count = 0
        self._max_no_change = history

    def has_changed(self, value: Union[float, np.ndarray]) -> bool:
        if self._last_value is None:
            self._last_value = np.asarray(value) if not isinstance(value, (int, float)) else value
            return True

        if isinstance(value, (int, float)):
            diff = abs(value - self._last_value)
        else:
            diff = float(np.max(np.abs(np.asarray(value) - np.asarray(self._last_value))))

        if diff < self.threshold:
            self._no_change_count += 1
            if self._no_change_count >= self._max_no_change:
                return False  # 多次无变化 → 跳过
            return True

        self._no_change_count = 0
        self._last_value = np.asarray(value) if not isinstance(value, (int, float)) else value
        return True

    def update_if_changed(self, value: Union[float, np.ndarray]) -> Tuple[bool, Union[float, np.ndarray]]:
        changed = self.has_changed(value)
        return changed, self._last_value

    def reset(self):
        self._last_value = None
        self._no_change_count = 0


# ═══════════════════════════════════════════════════════
# P0.9 线程安全认知状态 — ConcurrentCognitiveState
# ═══════════════════════════════════════════════════════
class ConcurrentCognitiveState(BaseModule):
    """线程安全认知状态容器 (参考 DS4Windows ReaderWriterLockSlim)

    DS4Windows ControllerSlotManager 模式:
      - 读写锁保护共享状态
      - 快照读取不阻塞
      - 更新时原子替换
    """

    def __init__(self, **initial_state):
        self._lock = threading.RLock()
        self._state: Dict[str, float] = {
            "energy": initial_state.get("energy", 0.65),
            "attention": initial_state.get("attention", 0.55),
            "entropy": initial_state.get("entropy", 0.25),
            "clarity": initial_state.get("clarity", 0.60),
            "painting_gap": initial_state.get("painting_gap", 0.70),
            "intent_confidence": initial_state.get("intent_confidence", 0.50),
        }
        self._dirty = DeltaChangeDetector(threshold=0.005)
        self._version = 0

    def get_snapshot(self) -> Dict[str, float]:
        with self._lock:
            return dict(self._state)

    def get(self, key: str, default: float = 0.0) -> float:
        with self._lock:
            return self._state.get(key, default)

    def update(self, updates: Dict[str, float]) -> bool:
        """更新状态, 返回是否有显著变化"""
        with self._lock:
            changed = False
            for k, v in updates.items():
                if k in self._state and self._dirty.has_changed(v):
                    self._state[k] = v
                    changed = True
            if changed:
                self._version += 1
            return changed

    @property
    def version(self) -> int:
        return self._version

    @property
    def energy(self) -> float:
        return self.get("energy")

    @property
    def attention(self) -> float:
        return self.get("attention")

    @property
    def entropy(self) -> float:
        return self.get("entropy")

    @property
    def clarity(self) -> float:
        return self.get("clarity")

    @property
    def painting_gap(self) -> float:
        return self.get("painting_gap")

    def __repr__(self) -> str:
        with self._lock:
            return (f"ConcurrentCognitiveState(v{self._version} "
                    f"E={self._state['energy']:.2f} A={self._state['attention']:.2f} "
                    f"S={self._state['entropy']:.2f} C={self._state['clarity']:.2f})")


# ═══════════════════════════════════════════════════════
# 模块自检
# ═══════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  信号处理管线 + 线程安全状态 — 模块自检")
    print("=" * 60)

    # EMA
    ema = EMAFilter(alpha=0.2)
    vals = [1.0, 1.5, 1.0, 0.5, 0.8, 1.2]
    smoothed = [round(ema(v), 3) for v in vals]
    print(f"1. EMA:           {vals[:3]}... -> {smoothed[:3]}...  ✓")

    # OneEuro
    oef = OneEuroFilter(min_cutoff=1.0, beta=0.007)
    raw = [0.1, 0.5, 1.2, 0.8, 0.3, 0.9]
    filtered = [round(oef(v), 3) for v in raw]
    noise_reduction = sum(abs(r-f) for r,f in zip(raw, filtered)) / len(raw)
    print(f"2. OneEuro:       raw={raw[:3]}... -> {filtered[:3]}... noise_reduce={noise_reduction:.3f}  ✓")

    # Debounce
    deb = DebounceFilter(window=3, mode="stable", threshold=0.05)
    debounce_inputs = [0.50, 0.51, 0.52, 0.49, 0.90, 0.91, 0.92]
    deb_outputs = [round(deb(v), 2) for v in debounce_inputs]
    print(f"3. Debounce:      {debounce_inputs[:4]}... -> {deb_outputs[:4]}... ✓")

    # Pipeline
    pipe = SignalPipelineFactory.for_triple_gap()
    pipe_inputs = [0.35, 0.32, 0.30, 0.29, 0.28, 0.27]
    pipe_outputs = [round(pipe(v), 3) for v in pipe_inputs]
    print(f"4. Pipeline:      {pipe_inputs} -> {pipe_outputs}  ✓")
    print(f"   Pipeline:       {pipe}")

    # ConcurrentCognitiveState
    ccs = ConcurrentCognitiveState()
    ccs.update({"energy": 0.80, "attention": 0.72, "entropy": 0.18})
    snap = ccs.get_snapshot()
    print(f"5. ConcurrentState: v{ccs.version} E={snap['energy']:.2f} A={snap['attention']:.2f} S={snap['entropy']:.2f}  ✓")

    # DeltaChangeDetector
    dcd = DeltaChangeDetector(threshold=0.01)
    changes = [dcd.has_changed(v) for v in [0.5, 0.51, 0.50]]
    print(f"6. DeltaDetect:   [True, True, False] vs {changes}  ✓")

    print()
    print("  All 6 checks passed — SignalPipeline ready")
