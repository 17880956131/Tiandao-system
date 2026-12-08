"""训练调度器 — 从 ABot-World 提取的 Flow Matching 调度器

Flow Matching 是扩散模型的最新一代调度范式，统一了训练和推理的噪声调度。
相比 DDPM/DDIM，Flow Matching 使用线性速度场插值，训练更稳定。

来源: ABot-World-main/utils/scheduler.py (Apache 2.0)
"""

from abc import abstractmethod, ABC
import torch


class SchedulerInterface(ABC):
    """扩散噪声调度器基类"""

    alphas_cumprod: torch.Tensor

    @abstractmethod
    def add_noise(
        self, clean_latent: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor
    ):
        """前向扩散加噪: clean_latent + noise → corrupted latent"""
        pass

    def convert_x0_to_noise(
        self, x0: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        """将网络预测的 x0 转换为噪声预测
        noise = (xt - sqrt(alpha_t) * x0) / sqrt(beta_t)
        """
        original_dtype = x0.dtype
        x0, xt, alphas = map(
            lambda x: x.double().to(x0.device), [x0, xt, self.alphas_cumprod]
        )
        alpha_t = alphas[timestep].reshape(-1, 1, 1, 1)
        beta_t = 1 - alpha_t
        noise_pred = (xt - alpha_t**0.5 * x0) / beta_t**0.5
        return noise_pred.to(original_dtype)

    def convert_noise_to_x0(
        self, noise: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        """将网络预测的噪声转换为 x0
        x0 = (xt - sqrt(beta_t) * noise) / sqrt(alpha_t)
        """
        original_dtype = noise.dtype
        noise, xt, alphas = map(
            lambda x: x.double().to(noise.device), [noise, xt, self.alphas_cumprod]
        )
        alpha_t = alphas[timestep].reshape(-1, 1, 1, 1)
        beta_t = 1 - alpha_t
        x0_pred = (xt - beta_t**0.5 * noise) / alpha_t**0.5
        return x0_pred.to(original_dtype)

    def convert_velocity_to_x0(
        self, velocity: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        """将网络预测的 velocity 转换为 x0
        v = sqrt(alpha_t) * noise - sqrt(beta_t) * x0
        x0 = sqrt(alpha_t) * xt - sqrt(beta_t) * v
        """
        original_dtype = velocity.dtype
        velocity, xt, alphas = map(
            lambda x: x.double().to(velocity.device),
            [velocity, xt, self.alphas_cumprod],
        )
        alpha_t = alphas[timestep].reshape(-1, 1, 1, 1)
        beta_t = 1 - alpha_t
        x0_pred = alpha_t**0.5 * xt - beta_t**0.5 * velocity
        return x0_pred.to(original_dtype)


class FlowMatchScheduler:
    """Flow Matching 调度器

    用于训练和推理的标准 Flow Matching 噪声调度。
    支持 shift、time weighting、inverse timesteps 等高级选项。

    参数:
        num_inference_steps: 推理步数（默认100）
        num_train_timesteps: 训练时间步数（默认1000）
        shift: 时间偏移因子（默认3.0，用于高分辨率生成）
        sigma_max/sigma_min: 噪声范围边界
    """

    def __init__(
        self,
        num_inference_steps: int = 100,
        num_train_timesteps: int = 1000,
        shift: float = 3.0,
        sigma_max: float = 1.0,
        sigma_min: float = 0.003 / 1.002,
        inverse_timesteps: bool = False,
        extra_one_step: bool = False,
        reverse_sigmas: bool = False,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.inverse_timesteps = inverse_timesteps
        self.extra_one_step = extra_one_step
        self.reverse_sigmas = reverse_sigmas
        self.set_timesteps(num_inference_steps)

    def set_timesteps(
        self, num_inference_steps: int = 100, denoising_strength: float = 1.0, training: bool = False
    ):
        """设置/重置时间步

        Args:
            num_inference_steps: 推理步数
            denoising_strength: 去噪强度（1.0 = 从头开始）
            training: 是否为训练模式（会计算 time weighting）
        """
        sigma_start = self.sigma_min + (self.sigma_max - self.sigma_min) * denoising_strength
        if self.extra_one_step:
            self.sigmas = torch.linspace(sigma_start, self.sigma_min, num_inference_steps + 1)[:-1]
        else:
            self.sigmas = torch.linspace(sigma_start, self.sigma_min, num_inference_steps)

        if self.inverse_timesteps:
            self.sigmas = torch.flip(self.sigmas, dims=[0])

        self.sigmas = self.shift * self.sigmas / (1 + (self.shift - 1) * self.sigmas)

        if self.reverse_sigmas:
            self.sigmas = 1 - self.sigmas

        self.timesteps = self.sigmas * self.num_train_timesteps

        if training:
            x = self.timesteps
            y = torch.exp(-2 * ((x - num_inference_steps / 2) / num_inference_steps) ** 2)
            y_shifted = y - y.min()
            bsmntw_weighing = y_shifted * (num_inference_steps / y_shifted.sum())
            self.linear_timesteps_weights = bsmntw_weighing

    def step(self, model_output: torch.Tensor, timestep: torch.Tensor, sample: torch.Tensor, to_final: bool = False):
        """执行一步推理去噪

        Args:
            model_output: 网络预测（velocity 模式）
            timestep: 当前时间步 [B] 或 [B, 1]
            sample: 当前带噪样本
            to_final: 是否为最后一步
        Returns:
            去噪后的样本
        """
        if timestep.ndim == 2:
            timestep = timestep.flatten(0, 1)
        self.sigmas = self.sigmas.to(model_output.device)
        self.timesteps = self.timesteps.to(model_output.device)
        timestep_id = torch.argmin(
            (self.timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1
        )
        sigma = self.sigmas[timestep_id].reshape(-1, 1, 1, 1)

        if to_final or (timestep_id + 1 >= len(self.timesteps)).any():
            sigma_ = 1 if (self.inverse_timesteps or self.reverse_sigmas) else 0
        else:
            sigma_ = self.sigmas[timestep_id + 1].reshape(-1, 1, 1, 1)

        prev_sample = sample + model_output * (sigma_ - sigma)
        return prev_sample

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor):
        """前向扩散加噪

        Args:
            original_samples: clean latent [B*T, C, H, W]
            noise: [B*T, C, H, W]
            timestep: [B*T]
        Returns:
            corrupted latent
        """
        if timestep.ndim == 2:
            timestep = timestep.flatten(0, 1)
        self.sigmas = self.sigmas.to(noise.device)
        self.timesteps = self.timesteps.to(noise.device)
        timestep_id = torch.argmin(
            (self.timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1
        )
        sigma = self.sigmas[timestep_id].reshape(-1, 1, 1, 1)
        sample = (1 - sigma) * original_samples + sigma * noise
        return sample.type_as(noise)

    def training_target(self, sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor):
        """训练目标 = noise - sample (velocity prediction)"""
        return noise - sample

    def training_weight(self, timestep: torch.Tensor):
        """训练时间步权重"""
        if timestep.ndim == 2:
            timestep = timestep.flatten(0, 1)
        self.linear_timesteps_weights = self.linear_timesteps_weights.to(timestep.device)
        timestep_id = torch.argmin(
            (self.timesteps.unsqueeze(1) - timestep.unsqueeze(0)).abs(), dim=0
        )
        return self.linear_timesteps_weights[timestep_id]
