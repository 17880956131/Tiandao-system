import numpy as np
from common.L3_0_base import BaseModule



# DEPRECATED: NumPyLIFNeuron 与 BaseLIFNeuron / LIFNeuron(resource) / LIFNeuron(snn/variants) 核心逻辑相同，
# 仅后端不同（NumPy vs PyTorch）。属于 LIF 概念变体膨胀（4份中第3份）。
# 优化决策：SNN 接线图优化（LIF 神经元至少4份 — 前三个核心逻辑相同）
# 新代码请使用 `from common.L3_0_base import BaseLIFNeuron` 并按需实现 NumPy 后端。
# 注意：本文件中的 NumPySNN / NumPyTemporalFusionSNN 是更高层组合，保留。
# 计划删除时间：v5.0.0 之后评估移除
class NumPyLIFNeuron(BaseModule):
    """纯NumPy实现的LIF神经元 - 专为CPU高速运行优化"""

    def __init__(self, n_neurons, tau=20.0, v_thresh=1.0, v_reset=0.0, dt=1.0, refractory_period=5.0):
        self.n = n_neurons
        self.tau = tau
        self.v_thresh = v_thresh
        self.v_reset = v_reset
        self.dt = dt
        self.refractory_period = refractory_period
        self.v = np.zeros(n_neurons, dtype=np.float32)
        self.refractory = np.zeros(n_neurons, dtype=np.float32)
        self.spikes = np.zeros(n_neurons, dtype=np.float32)
        self._decay = np.exp(-dt / tau)

    def step(self, input_current):
        """单步更新 - 专为高速设计"""
        self.refractory = np.maximum(self.refractory - self.dt, 0.0)
        mask = (self.refractory <= 0).astype(np.float32)
        self.v = self.v * self._decay + input_current * mask
        self.spikes = (self.v >= self.v_thresh).astype(np.float32)
        self.v = self.v * (1 - self.spikes) + self.v_reset * self.spikes
        self.refractory += self.spikes * self.refractory_period
        return self.spikes

    def reset(self):
        """重置神经元状态"""
        self.v.fill(0.0)
        self.refractory.fill(0.0)
        self.spikes.fill(0.0)


class NumPyLIFLayer(BaseModule):
    """纯NumPy实现的LIF层 - 支持权重矩阵"""

    def __init__(self, in_features, out_features, tau=20.0, v_thresh=1.0, v_reset=0.0, dt=1.0,
                 refractory_period=5.0, weights=None):
        self.in_features = in_features
        self.out_features = out_features
        self.neurons = NumPyLIFNeuron(
            out_features, tau, v_thresh, v_reset, dt, refractory_period
        )
        if weights is not None:
            self.weights = weights.astype(np.float32)
        else:
            scale = np.sqrt(2.0 / in_features)
            self.weights = np.random.randn(out_features, in_features).astype(np.float32) * scale

    def forward(self, input_data):
        """前向传播"""
        if input_data.ndim == 1:
            input_data = input_data.reshape(1, -1)
        elif input_data.ndim == 2 and input_data.shape[0] != 1:
            input_data = input_data.mean(axis=0, keepdims=True)

        current = np.dot(self.weights, input_data.flatten())
        return self.neurons.step(current)

    def reset(self):
        """重置状态"""
        self.neurons.reset()


class NumPySNN(BaseModule):
    """纯NumPy实现的脉冲神经网络 - 专为CPU动作生成设计"""

    def __init__(self, layer_dims, tau=20.0, v_thresh=1.0, v_reset=0.0, dt=1.0,
                 refractory_period=5.0):
        super().__init__(name='NumPySNN')
        self.layers = []
        self.layer_dims = layer_dims
        self.tau = tau
        self.v_thresh = v_thresh
        self.v_reset = v_reset
        self.dt = dt
        self.refractory_period = refractory_period

        for i in range(len(layer_dims) - 1):
            self.layers.append(NumPyLIFLayer(
                layer_dims[i], layer_dims[i + 1],
                tau=tau[i] if isinstance(tau, (list, tuple)) else tau,
                v_thresh=v_thresh,
                v_reset=v_reset,
                dt=dt,
                refractory_period=refractory_period
            ))

    def forward(self, input_data, reset_state=True):
        """前向传播"""
        if reset_state:
            self.reset()

        output = input_data.astype(np.float32)
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def reset(self):
        """重置所有层状态"""
        for layer in self.layers:
            layer.reset()


class NumPyTemporalFusionSNN(BaseModule):
    """时间融合优化的NumPy SNN - 大幅提升CPU性能"""

    def __init__(self, input_dim, hidden_dim, output_dim, time_steps=10,
                 tau=20.0, v_thresh=1.0):
        super().__init__(name='NumPyTemporalFusionSNN')
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.time_steps = time_steps
        self.tau = tau
        self.v_thresh = v_thresh

        scale_in = np.sqrt(2.0 / input_dim)
        scale_hidden = np.sqrt(2.0 / hidden_dim)

        self.w1 = np.random.randn(hidden_dim, input_dim).astype(np.float32) * scale_in
        self.w2 = np.random.randn(output_dim, hidden_dim).astype(np.float32) * scale_hidden

        self.v_hidden = np.zeros(hidden_dim, dtype=np.float32)
        self.v_output = np.zeros(output_dim, dtype=np.float32)
        self._decay = np.exp(-1.0 / tau)

    def forward(self, inputs):
        """时间融合前向传播 - 一次性处理所有时间步"""
        if inputs.ndim == 1:
            inputs = inputs.reshape(1, -1)

        T, D = inputs.shape if inputs.ndim == 2 else (1, inputs.shape[0])
        if inputs.ndim == 1:
            T = self.time_steps
            len(inputs)
            inputs = np.tile(inputs.reshape(1, -1), (T, 1))

        v_hidden = np.zeros((T, self.hidden_dim), dtype=np.float32)
        spikes_hidden = np.zeros((T, self.hidden_dim), dtype=np.float32)
        v_output = np.zeros((T, self.output_dim), dtype=np.float32)
        spikes_output = np.zeros((T, self.output_dim), dtype=np.float32)

        for t in range(T):
            if t == 0:
                v_hidden[t] = self._decay * self.v_hidden + np.dot(self.w1, inputs[t])
            else:
                v_hidden[t] = v_hidden[t-1] * self._decay + np.dot(self.w1, inputs[t])

            spikes_hidden[t] = (v_hidden[t] >= self.v_thresh).astype(np.float32)
            v_hidden[t] = v_hidden[t] * (1 - spikes_hidden[t])

            v_output[t] = self._decay * v_output[t-1] + np.dot(self.w2, spikes_hidden[t]) if t > 0 else np.dot(self.w2, spikes_hidden[t])
            spikes_output[t] = (v_output[t] >= self.v_thresh).astype(np.float32)
            v_output[t] = v_output[t] * (1 - spikes_output[t])

        self.v_hidden = v_hidden[-1]
        self.v_output = v_output[-1]

        return spikes_output

    def reset(self):
        """重置状态"""
        self.v_hidden.fill(0.0)
        self.v_output.fill(0.0)
