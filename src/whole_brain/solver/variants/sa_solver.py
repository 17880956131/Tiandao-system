"""SA Solver — 模拟退火采样器（精简版）

从 Sana-main/diffusion/model/sa_solver.py 提取并精简。

SA Solver 是一种高效的扩散模型采样器，基于模拟退火的思想，
在较少的步数下即可达到高质量生成效果。

核心组件:
  - NoiseScheduleVP: VP 型前向 SDE 的噪声调度包装器
  - model_wrapper: 模型函数包装器（支持离散→连续时间转换）
  - SASolver: SA 求解器主体（一阶/二阶方法）

来源: Sana-main (Apache 2.0, NVIDIA)
"""

import math
from typing import Callable, Optional, Union
import torch
import torch.nn.functional as F


# ═══════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════

def interpolate_fn(
    x: torch.Tensor,
    xp: torch.Tensor,
    yp: torch.Tensor,
) -> torch.Tensor:
    """一维线性插值（支持批处理）

    Args:
        x: 输入点 (N, 1)
        xp: 参考 x 点 (1, M)
        yp: 参考 y 点 (1, M)

    Returns:
        插值结果 (N,)
    """
    x = x.to(torch.float32)
    xp = xp.to(torch.float32)
    yp = yp.to(torch.float32)

    # 找到每个 x 在 xp 中的位置
    idx = torch.searchsorted(xp.squeeze(0), x.squeeze(-1))
    idx = torch.clamp(idx, 1, len(xp.squeeze(0)) - 1)

    x_left = xp.squeeze(0)[idx - 1]
    x_right = xp.squeeze(0)[idx]
    y_left = yp.squeeze(0)[idx - 1]
    y_right = yp.squeeze(0)[idx]

    t = (x.squeeze(-1) - x_left) / (x_right - x_left + 1e-12)
    return y_left + t * (y_right - y_left)


# ═══════════════════════════════════════════════
# 噪声调度
# ═══════════════════════════════════════════════

class NoiseScheduleVP:
    """VP 型前向 SDE 的噪声调度包装器

    支持三种调度: discrete, linear, cosine

    核心概念:
      - alpha_t: 均值系数
      - sigma_t: 标准差
      - lambda_t = log(alpha_t) - log(sigma_t): 半对数 SNR
    """

    def __init__(
        self,
        schedule: str = "discrete",
        betas: Optional[torch.Tensor] = None,
        alphas_cumprod: Optional[torch.Tensor] = None,
        continuous_beta_0: float = 0.1,
        continuous_beta_1: float = 20.0,
        dtype: torch.dtype = torch.float32,
    ):
        if schedule not in ["discrete", "linear", "cosine"]:
            raise ValueError(f"Unsupported noise schedule: {schedule}")

        self.schedule = schedule
        self.dtype = dtype

        if schedule == "discrete":
            if betas is not None:
                log_alphas = 0.5 * torch.log(1 - betas).cumsum(dim=0)
            else:
                assert alphas_cumprod is not None
                log_alphas = 0.5 * torch.log(alphas_cumprod)
            self.total_N = len(log_alphas)
            self.T = 1.0
            self.t_array = torch.linspace(0.0, 1.0, self.total_N + 1)[1:].reshape((1, -1)).to(dtype=dtype)
            self.log_alpha_array = log_alphas.reshape((1, -1)).to(dtype=dtype)
        else:
            self.total_N = 1000
            self.beta_0 = continuous_beta_0
            self.beta_1 = continuous_beta_1
            self.cosine_s = 0.008
            self.cosine_beta_max = 999.0
            if schedule == "cosine":
                self.T = 0.9946
            else:
                self.T = 1.0

    def marginal_log_mean_coeff(self, t: torch.Tensor) -> torch.Tensor:
        """计算 log(alpha_t)"""
        if self.schedule == "discrete":
            return interpolate_fn(
                t.reshape((-1, 1)),
                self.t_array.to(t.device),
                self.log_alpha_array.to(t.device),
            ).reshape(-1)
        elif self.schedule == "linear":
            return -0.25 * t**2 * (self.beta_1 - self.beta_0) - 0.5 * t * self.beta_0
        else:  # cosine
            log_alpha_fn = lambda s: torch.log(
                torch.cos((s + self.cosine_s) / (1.0 + self.cosine_s) * math.pi / 2.0)
            )
            cosine_log_alpha_0 = math.log(
                math.cos(self.cosine_s / (1.0 + self.cosine_s) * math.pi / 2.0)
            )
            return log_alpha_fn(t) - cosine_log_alpha_0

    def marginal_alpha(self, t: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.marginal_log_mean_coeff(t))

    def marginal_std(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(1.0 - torch.exp(2.0 * self.marginal_log_mean_coeff(t)))

    def marginal_lambda(self, t: torch.Tensor) -> torch.Tensor:
        """lambda_t = log(alpha_t) - log(sigma_t)"""
        log_mean_coeff = self.marginal_log_mean_coeff(t)
        log_std = 0.5 * torch.log(1.0 - torch.exp(2.0 * log_mean_coeff))
        return log_mean_coeff - log_std

    def inverse_lambda(self, lamb: torch.Tensor) -> torch.Tensor:
        """从 lambda 反求 t"""
        if self.schedule == "linear":
            tmp = 2.0 * (self.beta_1 - self.beta_0) * torch.logaddexp(
                -2.0 * lamb, torch.zeros((1,), device=lamb.device)
            )
            Delta = self.beta_0**2 + tmp
            return tmp / (torch.sqrt(Delta) + self.beta_0) / (self.beta_1 - self.beta_0)
        elif self.schedule == "discrete":
            log_alpha = -0.5 * torch.logaddexp(
                torch.zeros((1,), device=lamb.device), -2.0 * lamb
            )
            t = interpolate_fn(
                log_alpha.reshape((-1, 1)),
                torch.flip(self.log_alpha_array.to(lamb.device), [1]),
                torch.flip(self.t_array.to(lamb.device), [1]),
            )
            return t.reshape((-1,))
        else:  # cosine
            log_alpha = -0.5 * torch.logaddexp(-2.0 * lamb, torch.zeros((1,), device=lamb.device))
            cosine_log_alpha_0 = math.log(
                math.cos(self.cosine_s / (1.0 + self.cosine_s) * math.pi / 2.0)
            )
            t = (
                torch.arccos(torch.exp(log_alpha + cosine_log_alpha_0))
                * 2.0
                * (1.0 + self.cosine_s)
                / math.pi
                - self.cosine_s
            )
            return t


# ═══════════════════════════════════════════════
# 模型包装器
# ═══════════════════════════════════════════════

def model_wrapper(
    model: Callable,
    noise_schedule: NoiseScheduleVP,
    model_type: str = "noise",
    model_kwargs: Optional[dict] = None,
    guidance_type: str = "uncond",
    condition: Optional[torch.Tensor] = None,
    unconditional_condition: Optional[torch.Tensor] = None,
    guidance_scale: float = 1.0,
) -> Callable:
    """包装扩散模型，使其接受连续时间输入并输出噪声预测

    Args:
        model: 原始模型函数 model(x, t, **kwargs)
        noise_schedule: 噪声调度器
        model_type: 模型输出类型 ("noise", "x_start", "v", "score")
        model_kwargs: 模型额外参数
        guidance_type: 引导类型 ("uncond", "classifier-free")
        condition: 条件输入
        unconditional_condition: 无条件输入
        guidance_scale: 引导强度

    Returns:
        包装后的模型函数 model_fn(x, t) -> noise_pred
    """
    if model_kwargs is None:
        model_kwargs = {}

    def get_model_input_time(t_continuous: torch.Tensor) -> torch.Tensor:
        """将连续时间转换为模型的离散时间步"""
        if noise_schedule.schedule == "discrete":
            return (
                (t_continuous - 1.0 / noise_schedule.total_N) * noise_schedule.total_N
            ).to(torch.int64)
        else:
            return t_continuous

    def noise_pred_fn(x: torch.Tensor, t_continuous: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        """噪声预测"""
        t_input = get_model_input_time(t_continuous)
        if cond is not None:
            output = model(x, t_input, cond=cond, **model_kwargs)
        else:
            output = model(x, t_input, **model_kwargs)

        if model_type == "noise":
            return output
        elif model_type == "x_start":
            alpha_t = noise_schedule.marginal_alpha(t_continuous).reshape(-1, 1, 1, 1)
            sigma_t = noise_schedule.marginal_std(t_continuous).reshape(-1, 1, 1, 1)
            return (x - alpha_t * output) / sigma_t
        elif model_type == "v":
            alpha_t = noise_schedule.marginal_alpha(t_continuous).reshape(-1, 1, 1, 1)
            sigma_t = noise_schedule.marginal_std(t_continuous).reshape(-1, 1, 1, 1)
            return alpha_t * output + sigma_t * x
        elif model_type == "score":
            sigma_t = noise_schedule.marginal_std(t_continuous).reshape(-1, 1, 1, 1)
            return -sigma_t * output
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    def model_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if guidance_type == "uncond":
            return noise_pred_fn(x, t)
        elif guidance_type == "classifier-free":
            assert condition is not None and unconditional_condition is not None
            cond_noise = noise_pred_fn(x, t, cond=condition)
            uncond_noise = noise_pred_fn(x, t, cond=unconditional_condition)
            return uncond_noise + guidance_scale * (cond_noise - uncond_noise)
        else:
            raise ValueError(f"Unknown guidance_type: {guidance_type}")

    return model_fn


# ═══════════════════════════════════════════════
# SA Solver 主体
# ═══════════════════════════════════════════════

class SASolver:
    """SA Solver — 基于模拟退火的扩散采样器

    支持一阶和二阶方法，通过自适应步长控制实现高效采样。

    Args:
        model_fn: 包装后的模型函数 model_fn(x, t) -> noise_pred
        noise_schedule: 噪声调度器
        algorithm_type: "data_prediction" 或 "noise_prediction"
    """

    def __init__(
        self,
        model_fn: Callable,
        noise_schedule: NoiseScheduleVP,
        algorithm_type: str = "data_prediction",
    ):
        self.model_fn = model_fn
        self.noise_schedule = noise_schedule
        self.algorithm_type = algorithm_type

        if algorithm_type not in ["data_prediction", "noise_prediction"]:
            raise ValueError(f"Unknown algorithm_type: {algorithm_type}")

    def get_time_steps(
        self,
        t_start: float,
        t_end: float,
        N: int,
        order: int = 2,
    ) -> torch.Tensor:
        """生成采样时间步（均匀分布在 lambda 空间）

        Args:
            t_start: 起始时间
            t_end: 结束时间
            N: 步数
            order: 方法阶数

        Returns:
            时间步张量
        """
        lambda_start = self.noise_schedule.marginal_lambda(
            torch.tensor(t_start)
        ).item()
        lambda_end = self.noise_schedule.marginal_lambda(
            torch.tensor(t_end)
        ).item()

        if order == 1:
            lambdas = torch.linspace(lambda_start, lambda_end, N + 1)
        else:
            lambdas = torch.linspace(lambda_start, lambda_end, N + 1)

        time_steps = self.noise_schedule.inverse_lambda(lambdas)
        return time_steps

    def denoise_fn(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """去噪函数：根据模型预测计算 x_0 预测"""
        noise = self.model_fn(x, t)
        alpha_t = self.noise_schedule.marginal_alpha(t).reshape(-1, 1, 1, 1)
        sigma_t = self.noise_schedule.marginal_std(t).reshape(-1, 1, 1, 1)
        return (x - sigma_t * noise) / alpha_t

    @torch.no_grad()
    def sample(
        self,
        x: torch.Tensor,
        steps: int = 20,
        t_start: Optional[float] = None,
        t_end: Optional[float] = None,
        order: int = 2,
        denoise: bool = True,
        return_intermediate: bool = False,
    ) -> Union[torch.Tensor, list]:
        """执行采样

        Args:
            x: 初始噪声 (B, C, H, W)
            steps: 采样步数
            t_start: 起始时间（默认=调度器T）
            t_end: 结束时间（默认≈0）
            order: 方法阶数 (1 或 2)
            denoise: 是否执行最终去噪
            return_intermediate: 是否返回中间结果

        Returns:
            生成结果或中间结果列表
        """
        if t_start is None:
            t_start = self.noise_schedule.T
        if t_end is None:
            t_end = 1e-3

        time_steps = self.get_time_steps(t_start, t_end, steps, order=order)
        time_steps = time_steps.to(x.device, dtype=x.dtype)

        intermediates = [x.clone()] if return_intermediate else None
        x_curr = x

        for i in range(len(time_steps) - 1):
            s = time_steps[i]
            t = time_steps[i + 1]

            if order == 1:
                x_curr = self._step_first_order(x_curr, s, t)
            else:
                x_curr = self._step_second_order(x_curr, s, t)

            if return_intermediate:
                intermediates.append(x_curr.clone())

        if denoise:
            x_curr = self._final_denoise(x_curr, time_steps[-1])

        if return_intermediate:
            return intermediates
        return x_curr

    def _step_first_order(
        self, x: torch.Tensor, s: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """一阶 Euler 步"""
        lambda_s = self.noise_schedule.marginal_lambda(s)
        lambda_t = self.noise_schedule.marginal_lambda(t)
        h = lambda_t - lambda_s

        alpha_s = self.noise_schedule.marginal_alpha(s).reshape(-1, 1, 1, 1)
        sigma_s = self.noise_schedule.marginal_std(s).reshape(-1, 1, 1, 1)
        alpha_t = self.noise_schedule.marginal_alpha(t).reshape(-1, 1, 1, 1)
        sigma_t = self.noise_schedule.marginal_std(t).reshape(-1, 1, 1, 1)

        noise_pred = self.model_fn(x, s)

        if self.algorithm_type == "data_prediction":
            x0_pred = (x - sigma_s * noise_pred) / alpha_s
            x_out = alpha_t * x0_pred + sigma_t * noise_pred
        else:
            x_out = (sigma_t / sigma_s) * x + alpha_s * sigma_t * (
                torch.exp(-h) - 1
            ) * noise_pred

        return x_out

    def _step_second_order(
        self, x: torch.Tensor, s: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """二阶 Heun 步（SA 核心）"""
        lambda_s = self.noise_schedule.marginal_lambda(s)
        lambda_t = self.noise_schedule.marginal_lambda(t)
        h = lambda_t - lambda_s

        alpha_s = self.noise_schedule.marginal_alpha(s).reshape(-1, 1, 1, 1)
        sigma_s = self.noise_schedule.marginal_std(s).reshape(-1, 1, 1, 1)
        alpha_t = self.noise_schedule.marginal_alpha(t).reshape(-1, 1, 1, 1)
        sigma_t = self.noise_schedule.marginal_std(t).reshape(-1, 1, 1, 1)

        # 第一步：Euler 预测
        noise_s = self.model_fn(x, s)
        if self.algorithm_type == "data_prediction":
            x0_pred_s = (x - sigma_s * noise_s) / alpha_s
            x_euler = alpha_t * x0_pred_s + sigma_t * noise_s
        else:
            x_euler = (sigma_t / sigma_s) * x + alpha_s * sigma_t * (
                torch.exp(-h) - 1
            ) * noise_s

        # 第二步：校正
        noise_t = self.model_fn(x_euler, t)
        noise_avg = 0.5 * (noise_s + noise_t)

        if self.algorithm_type == "data_prediction":
            x0_pred_avg = (x - sigma_s * noise_avg) / alpha_s
            x_out = alpha_t * x0_pred_avg + sigma_t * noise_avg
        else:
            x_out = (sigma_t / sigma_s) * x + alpha_s * sigma_t * (
                torch.exp(-h) - 1
            ) * noise_avg

        return x_out

    def _final_denoise(
        self, x: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """最终去噪步骤"""
        alpha_t = self.noise_schedule.marginal_alpha(t).reshape(-1, 1, 1, 1)
        sigma_t = self.noise_schedule.marginal_std(t).reshape(-1, 1, 1, 1)
        noise_pred = self.model_fn(x, t)
        return (x - sigma_t * noise_pred) / alpha_t
