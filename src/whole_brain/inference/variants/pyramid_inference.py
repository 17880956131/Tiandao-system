"""金字塔多尺度推理框架 — 从 ABot-World 提取并适配天道系统

提供多尺度（金字塔）推理能力，在不同尺度上逐步细化：
  - PyramidInferenceEngine: 金字塔推理引擎（粗到细的多阶段推理）
  - MultiScaleScheduler: 多尺度调度器（管理尺度比例和步数分配）

适用场景：
  - 图像/视频生成（低分辨率草图 → 高分辨率细节）
  - 音频生成（粗频谱 → 细波形）
  - 认知推理（粗粒度概念 → 细粒度细节）

来源: ABot-World-main/pipeline/causal_inference.py (Apache 2.0)
适配: 通用化接口，解耦特定模型，支持任意可微生成模型
"""

from typing import Callable, List, Optional, Tuple, Dict, Any
import torch
import torch.nn.functional as F


class MultiScaleScheduler:
    """多尺度调度器

    管理金字塔推理的尺度比例和每级步数分配。

    Args:
        num_levels: 金字塔层级数
        base_scale: 基础尺度（最粗层的比例）
        scale_factor: 每层放大倍数
        total_steps: 总推理步数
        allocation: 步数分配策略
            - 'uniform': 每层步数相同
            - 'pyramid': 细层步数多，粗层步数少
            - 'reverse_pyramid': 粗层步数多，细层步数少
            - 自定义列表: 每层步数列表
    """

    def __init__(
        self,
        num_levels: int = 3,
        base_scale: float = 0.25,
        scale_factor: float = 2.0,
        total_steps: int = 50,
        allocation: str = "pyramid",
    ):
        self.num_levels = num_levels
        self.base_scale = base_scale
        self.scale_factor = scale_factor
        self.total_steps = total_steps
        self.allocation = allocation

        self._scales = self._compute_scales()
        self._steps_per_level = self._allocate_steps()

    def _compute_scales(self) -> List[float]:
        """计算每层的尺度比例（从粗到细）"""
        scales = []
        current = self.base_scale
        for _ in range(self.num_levels):
            scales.append(min(current, 1.0))
            current *= self.scale_factor
        return scales

    def _allocate_steps(self) -> List[int]:
        """分配每层的步数"""
        if isinstance(self.allocation, list):
            if len(self.allocation) != self.num_levels:
                raise ValueError(
                    f"allocation 列表长度 ({len(self.allocation)}) "
                    f"必须等于 num_levels ({self.num_levels})"
                )
            return list(self.allocation)

        total = self.total_steps
        n = self.num_levels

        if self.allocation == "uniform":
            base = total // n
            rem = total % n
            steps = [base + (1 if i < rem else 0) for i in range(n)]
        elif self.allocation == "pyramid":
            # 细层步数多，粗层步数少
            weights = [(i + 1) for i in range(n)]
            total_weight = sum(weights)
            steps = [max(1, round(total * w / total_weight)) for w in weights]
            diff = total - sum(steps)
            steps[-1] += diff
        elif self.allocation == "reverse_pyramid":
            # 粗层步数多，细层步数少
            weights = [(n - i) for i in range(n)]
            total_weight = sum(weights)
            steps = [max(1, round(total * w / total_weight)) for w in weights]
            diff = total - sum(steps)
            steps[0] += diff
        else:
            raise ValueError(f"未知的分配策略: {self.allocation}")

        return steps

    @property
    def scales(self) -> List[float]:
        """每层尺度比例（从粗到细）"""
        return self._scales

    @property
    def steps_per_level(self) -> List[int]:
        """每层步数（从粗到细）"""
        return self._steps_per_level

    def scale_at(self, level: int) -> float:
        """获取指定层的尺度"""
        return self._scales[level]

    def steps_at(self, level: int) -> int:
        """获取指定层的步数"""
        return self._steps_per_level[level]

    def __len__(self) -> int:
        return self.num_levels


class PyramidInferenceEngine:
    """(P37 审计：项目共约100个Engine类。PyramidInferenceEngine是金字塔推理引擎，多尺度逐步推理，位于全脑推理层。)

    金字塔推理引擎

    从粗尺度到细尺度逐步推理，每级用当前级的输出作为下一级的初始条件。

    支持任意生成模型，只要模型满足：
      - 接受 noised_input + timestep
      - 输出 denoised 结果

    Args:
        model_fn: 模型推理函数 (noised_input, timestep, **kwargs) -> denoised
        add_noise_fn: 加噪函数 (x0, noise, timestep) -> xt
        scheduler: 多尺度调度器
    """

    def __init__(
        self,
        model_fn: Callable,
        add_noise_fn: Callable,
        scheduler: Optional[MultiScaleScheduler] = None,
    ):
        self.model_fn = model_fn
        self.add_noise_fn = add_noise_fn
        self.scheduler = scheduler or MultiScaleScheduler()

    def _resize(
        self,
        x: torch.Tensor,
        scale: float,
        mode: str = "nearest-exact",
    ) -> torch.Tensor:
        """调整张量的空间尺度

        支持 2D (B, C, H, W) 和 3D (B, C, D, H, W) 数据。

        Args:
            x: 输入张量
            scale: 缩放比例
            mode: 插值模式

        Returns:
            缩放后的张量
        """
        if scale == 1.0:
            return x

        ndim = x.ndim

        if ndim == 4:
            # 2D: (B, C, H, W)
            h, w = x.shape[-2:]
            new_h = max(1, int(h * scale))
            new_w = max(1, int(w * scale))
            return F.interpolate(x, size=(new_h, new_w), mode=mode)

        elif ndim == 5:
            # 3D: (B, C, D, H, W)
            d, h, w = x.shape[-3:]
            new_d = max(1, int(d * scale))
            new_h = max(1, int(h * scale))
            new_w = max(1, int(w * scale))
            return F.interpolate(x, size=(new_d, new_h, new_w), mode=mode)

        elif ndim == 3:
            # 1D: (B, C, L)
            l = x.shape[-1]
            new_l = max(1, int(l * scale))
            return F.interpolate(x, size=(new_l,), mode="nearest-exact")

        else:
            raise ValueError(f"不支持的张量维度: {ndim}")

    def _resize_cond(
        self,
        cond: Dict[str, Any],
        scale: float,
        cond_spatial_keys: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """调整条件中的空间张量尺度

        Args:
            cond: 条件字典
            scale: 缩放比例
            cond_spatial_keys: 需要缩放的条件键名列表

        Returns:
            缩放后的条件字典
        """
        if cond_spatial_keys is None:
            return cond

        new_cond = dict(cond)
        for key in cond_spatial_keys:
            if key in new_cond and new_cond[key] is not None:
                new_cond[key] = self._resize(new_cond[key], scale)

        return new_cond

    @torch.no_grad()
    def generate(
        self,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
        condition: Optional[Dict[str, Any]] = None,
        cond_spatial_keys: Optional[List[str]] = None,
        interpolation_mode: str = "nearest-exact",
        return_intermediate: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """执行金字塔推理

        Args:
            noise: 初始噪声（目标分辨率）
            timesteps: 去噪时间步列表
            condition: 条件字典
            cond_spatial_keys: 需要随尺度缩放的条件键
            interpolation_mode: 插值模式
            return_intermediate: 是否返回中间结果

        Returns:
            (最终输出, 各层中间结果列表（可选）)
        """
        intermediate = [] if return_intermediate else None
        current = noise

        for level in range(len(self.scheduler)):
            scale = self.scheduler.scale_at(level)
            num_steps = self.scheduler.steps_at(level)

            level_timesteps = self._select_timesteps(timesteps, num_steps)

            scaled_noise = self._resize(current, scale, mode=interpolation_mode)
            scaled_cond = self._resize_cond(condition or {}, scale, cond_spatial_keys)

            x = scaled_noise
            for i, t in enumerate(level_timesteps):
                t_batch = torch.full(
                    (x.shape[0],), t, device=x.device, dtype=torch.long
                )
                denoised = self.model_fn(x, t_batch, **scaled_cond)

                if i < len(level_timesteps) - 1:
                    next_t = level_timesteps[i + 1]
                    next_t_batch = torch.full(
                        (x.shape[0],), next_t, device=x.device, dtype=torch.long
                    )
                    x = self.add_noise_fn(
                        denoised,
                        torch.randn_like(denoised),
                        next_t_batch,
                    )
                else:
                    x = denoised

            current = self._resize(x, 1.0 / scale, mode=interpolation_mode)

            if return_intermediate and intermediate is not None:
                intermediate.append(current.clone())

        return current, intermediate

    def _select_timesteps(
        self,
        timesteps: torch.Tensor,
        num_steps: int,
    ) -> torch.Tensor:
        """从完整时间步中均匀采样指定数量的步

        Args:
            timesteps: 完整时间步列表
            num_steps: 需要的步数

        Returns:
            采样后的时间步
        """
        if num_steps >= len(timesteps):
            return timesteps

        indices = torch.linspace(0, len(timesteps) - 1, num_steps).long()
        return timesteps[indices]
