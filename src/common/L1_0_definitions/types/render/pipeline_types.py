# -*- coding: utf-8 -*-
from __future__ import annotations
r"""天道确定性渲染管道 — 类型定义

HyperFrames 核心设计模式 (适配到 Python/天道):

1. 精确帧率表示 (Fps) — HyperFrames 用有理数 {num, den} 表示帧率
   → Tiandao: RationalTimestep 有理时间步, 避免浮点精度损失

2. FrameAdapter 模式 — 任何动画库只需实现 {init, getDurationFrames, seekFrame}
   → Tiandao: FrameAdapter — 统一画图/认知/输出模块的帧接口

3. 多阶段编译管道 — 静态Phase1(填补属性) + 动态Phase2(ffprobe获取时长)
   → Tiandao: MultiPassPipeline — 多遍评估/优化管道

4. 着色器缓存 + 内容哈希失效 — IndexedDB + content hash 签名
   → Tiandao: RenderCache — snap_hash 缓存 + MutationObserver等价物

5. 确定性强渲染 — quantizeTimeToFrame + 禁止Date.now()
   → Tiandao: DeterministicSnapshot — 量化帧索引 + 确定性种子

6. 错误处理三层 — orchestration throw / ffmpeg result / cleanup catch
   → Tiandao: TieredErrorStrategy — 三层错误策略

7. 并行协调器 — frame范围→多worker→合并
   → Tiandao: ParallelEvaluator — 三线并行评估 + 结果合并
"""

from dataclasses import dataclass


# ═══════════════════════════════════════════════════════════════
# 1. 有理时间步 (HyperFrames Fps 有理数帧率)
# ═══════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class RationalTimestep:
    """HyperFrames Fps — 有理数时间步, 避免浮点精度损失

    HyperFrames: fps = {num: 30000, den: 1001} → NTSC 29.97fps
    Tiandao:   ts = {num: 1, den: 30} → 30 cycles/second

    设计原则:
      - 所有时间计算基于整数运算
      - 帧索引 = floor(time_s * num / den)
      - 量化时间 = frame_index * den / num
    """
    num: int   # 分子
    den: int   # 分母

    def frame_index(self, time_seconds: float) -> int:
        """HyperFrames quantizeTimeToFrame — 量化到帧索引"""
        return int(time_seconds * self.num / self.den)

    def quantized_time(self, time_seconds: float) -> float:
        """量化到最近帧的时间"""
        fi = self.frame_index(time_seconds)
        return fi * self.den / self.num

    def duration_frames(self, duration_seconds: float) -> int:
        """总帧数"""
        return max(1, int(duration_seconds * self.num / self.den))

    def frame_to_time(self, frame: int) -> float:
        """帧索引→时间"""
        return frame * self.den / self.num

    @staticmethod
    def NTSC() -> 'RationalTimestep':
        return RationalTimestep(30000, 1001)

    @staticmethod
    def FILM() -> 'RationalTimestep':
        return RationalTimestep(24, 1)

    @staticmethod
    def PAL() -> 'RationalTimestep':
        return RationalTimestep(25, 1)

    @staticmethod
    def STANDARD_30() -> 'RationalTimestep':
        return RationalTimestep(30, 1)

    @property
    def fps(self) -> float:
        return self.num / self.den

    def __repr__(self):
        return f"Fps({self.num}/{self.den}={self.fps:.3f})"


__all__ = ["RationalTimestep"]
