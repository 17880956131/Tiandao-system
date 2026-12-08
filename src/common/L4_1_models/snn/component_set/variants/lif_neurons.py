import torch
import torch.nn as nn


# ═════════════════════════════════════════════════════════════════════════════
# Surrogate Gradient — 使阶跃函数在反向传播时可微
# ═════════════════════════════════════════════════════════════════════════════
class SpikeFunction(torch.autograd.Function):
    """
    替代梯度阶跃函数。

    Forward:  y = H(u - theta)   (硬阈值, 0/1)
    Backward: dy/du ≈ 1 / (1 + |u - theta|)^2   (fast sigmoid surrogate)

    这是 SNN 训练的标准做法：正向保持离散脉冲，反向使用平滑梯度近似。
    """

    @staticmethod
    def forward(ctx, membrane_potential, threshold):
        ctx.save_for_backward(membrane_potential, threshold)
        return (membrane_potential >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output):
        membrane_potential, threshold = ctx.saved_tensors
        # Fast sigmoid surrogate gradient
        # surrogate = 1 / (1 + |u - theta|)^2
        diff = membrane_potential - threshold
        surrogate = 1.0 / (1.0 + diff.abs()) ** 2
        grad_input = grad_output * surrogate
        # threshold 不需要梯度
        return grad_input, None


def _spike(membrane_potential, threshold):
    """带替代梯度的脉冲发放函数（模块级快捷调用）"""
    return SpikeFunction.apply(membrane_potential, threshold)


class LIFNeuronArray(nn.Module):

    def __init__(self, num_neurons=100, tau=20.0, threshold=1.0, reset=0.0, dt=1.0, refractory_period=5.0):
        super().__init__()
        self.num_neurons = num_neurons
        self.tau = tau
        self.threshold = threshold
        self.reset = reset
        self.dt = dt
        self.refractory_period = refractory_period
        self.membrane_potential = None
        self.refractory_counter = None

    def forward(self, input_spikes):
        batch_size = input_spikes.shape[0]
        time_steps = input_spikes.shape[-1]
        if self.membrane_potential is None:
            self.membrane_potential = torch.zeros(
                batch_size, self.num_neurons).to(input_spikes.device)
        if self.refractory_counter is None:
            self.refractory_counter = torch.zeros(
                batch_size, self.num_neurons).to(input_spikes.device)
        output_spikes = []
        membrane_potentials = []
        for t in range(time_steps):
            input_t = input_spikes[..., t]
            refractory_mask = (self.refractory_counter <= 0).float()
            decay_factor = torch.exp(
                torch.tensor(-self.dt / self.tau, device=input_t.device))
            self.membrane_potential = self.membrane_potential * \
                decay_factor + input_t * refractory_mask
            spikes = _spike(
                self.membrane_potential,
                torch.tensor(self.threshold, device=self.membrane_potential.device)
            )
            self.membrane_potential = self.membrane_potential * \
                (1 - spikes) + self.reset * spikes
            self.refractory_counter = self.refractory_counter - self.dt
            self.refractory_counter = torch.maximum(
                self.refractory_counter, torch.zeros_like(self.refractory_counter))
            self.refractory_counter += spikes * self.refractory_period
            output_spikes.append(spikes.unsqueeze(-1))
            membrane_potentials.append(self.membrane_potential.unsqueeze(-1))
        output_spikes = torch.cat(output_spikes, dim=-1)
        membrane_potentials = torch.cat(membrane_potentials, dim=-1)
        return output_spikes, membrane_potentials

    def reset_state(self):
        self.membrane_potential = None
        self.refractory_counter = None

    def extra_repr(self):
        return f'num_neurons={self.num_neurons}, tau={self.tau}, threshold={self.threshold}, reset={self.reset}, dt={self.dt}, refractory_period={self.refractory_period}'


class AdaptiveLIFNeuron(nn.Module):

    def __init__(self, tau=20.0, threshold=1.0, reset=0.0, dt=1.0, refractory_period=5.0, adaptive_threshold=True):
        super().__init__()
        self.tau = tau
        self.base_threshold = threshold
        self.current_threshold = threshold
        self.reset = reset
        self.dt = dt
        self.refractory_period = refractory_period
        self.adaptive_threshold = adaptive_threshold
        self.membrane_potential = None
        self.refractory_counter = None
        self.firing_history = []

    def forward(self, input_spikes):
        batch_size = input_spikes.shape[0]
        time_steps = input_spikes.shape[-1]
        if self.membrane_potential is None:
            self.membrane_potential = torch.zeros(
                batch_size, input_spikes.shape[1]).to(input_spikes.device)
        if self.refractory_counter is None:
            self.refractory_counter = torch.zeros(
                batch_size, input_spikes.shape[1]).to(input_spikes.device)
        output_spikes = []
        for t in range(time_steps):
            input_t = input_spikes[..., t]
            if self.adaptive_threshold:
                self._adapt_threshold(t)
            refractory_mask = (self.refractory_counter <= 0).float()
            decay_factor = torch.exp(
                torch.tensor(-self.dt / self.tau, device=input_t.device))
            self.membrane_potential = self.membrane_potential * \
                decay_factor + input_t * refractory_mask
            spikes = _spike(
                self.membrane_potential,
                torch.tensor(self.current_threshold, device=self.membrane_potential.device)
            )
            self.membrane_potential = self.membrane_potential * \
                (1 - spikes) + self.reset * spikes
            self.refractory_counter = self.refractory_counter - self.dt
            self.refractory_counter = torch.maximum(
                self.refractory_counter, torch.zeros_like(self.refractory_counter))
            self.refractory_counter += spikes * self.refractory_period
            self.firing_history.append(spikes.mean().item())
            if len(self.firing_history) > 100:
                self.firing_history.pop(0)
            output_spikes.append(spikes.unsqueeze(-1))
        output_spikes = torch.cat(output_spikes, dim=-1)
        return output_spikes

    def _adapt_threshold(self, time_step):
        if len(self.firing_history) > 10:
            avg_firing_rate = sum(self.firing_history[-10:]) / 10
            if avg_firing_rate > 0.2:
                self.current_threshold = min(
                    self.base_threshold * 1.2, self.current_threshold * 1.1)
            elif avg_firing_rate < 0.05:
                self.current_threshold = max(
                    self.base_threshold * 0.8, self.current_threshold * 0.9)

    def reset_state(self):
        self.membrane_potential = None
        self.refractory_counter = None
        self.current_threshold = self.base_threshold
        self.firing_history.clear()

    def extra_repr(self):
        return f'tau={self.tau}, threshold={self.current_threshold}, reset={self.reset}, dt={self.dt}, refractory_period={self.refractory_period}'


# DEPRECATED: LIFNeuron 类未继承 BaseLIFNeuron 基类，与 resource/based/snn.py / numpy_snn.py 形成 LIF 概念变体膨胀。
# 优化决策：SNN 接线图优化（LIF 神经元至少4份 — 前三个核心逻辑相同）
# 新代码请使用 `from common.L3_0_base import BaseLIFNeuron` 并继承实现 forward() 方法。
# 注意：本文件中的 AdaptiveLIFNeuron（自适应阈值）和 LIFNeuronArray（数组化）是真正算法变体，保留。
# 计划删除时间：v5.0.0 之后评估移除
class LIFNeuron(nn.Module):

    def __init__(self, tau=20.0, threshold=1.0, reset=0.0, dt=1.0):
        super().__init__()
        self.tau = tau
        self.threshold = threshold
        self.reset = reset
        self.dt = dt
        self.membrane_potential = None

    def forward(self, input_spikes):
        batch_size = input_spikes.shape[0]
        time_steps = input_spikes.shape[-1]
        if self.membrane_potential is None:
            self.membrane_potential = torch.zeros(
                batch_size, input_spikes.shape[1]).to(input_spikes.device)
        output_spikes = []
        for t in range(time_steps):
            input_t = input_spikes[..., t]
            decay_factor = torch.exp(
                torch.tensor(-self.dt / self.tau, device=input_t.device))
            self.membrane_potential = self.membrane_potential * decay_factor + input_t
            spikes = _spike(
                self.membrane_potential,
                torch.tensor(self.threshold, device=self.membrane_potential.device)
            )
            self.membrane_potential = self.membrane_potential * \
                (1 - spikes) + self.reset * spikes
            output_spikes.append(spikes.unsqueeze(-1))
        output_spikes = torch.cat(output_spikes, dim=-1)
        return output_spikes

    def reset_state(self):
        self.membrane_potential = None

    def extra_repr(self):
        return f'tau={self.tau}, threshold={self.threshold}, reset={self.reset}, dt={self.dt}'


class LIFLayer(nn.Module):

    def __init__(self, in_features, out_features, tau=20.0, threshold=1.0, reset=0.0, dt=1.0, adaptive=False):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        if adaptive:
            self.lif_neuron = AdaptiveLIFNeuron(tau, threshold, reset, dt)
        else:
            self.lif_neuron = LIFNeuron(tau, threshold, reset, dt)

    def forward(self, input_spikes):
        batch_size, in_features, time_steps = input_spikes.shape
        input_reshaped = input_spikes.permute(0, 2, 1).reshape(-1, in_features)
        linear_output = self.linear(input_reshaped)
        linear_output = linear_output.reshape(
            batch_size, time_steps, -1).permute(0, 2, 1)
        output_spikes = self.lif_neuron(linear_output)
        return output_spikes

    def reset_state(self):
        self.lif_neuron.reset_state()
