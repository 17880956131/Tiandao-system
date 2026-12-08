import numpy as np


from common.L3_0_base import BaseModule
import logging
_logger = logging.getLogger(__name__)
try:
    from numba import jit, prange
    _HAS_NUMBA = True
except ImportError as e:
    _logger.debug("numba_snn 执行失败: %s", e)
    _HAS_NUMBA = False
    def jit(f):
        return f
    prange = range


if _HAS_NUMBA:
    @jit(nopython=True, parallel=True, fastmath=True)
    def _numba_lif_fused_batch(inputs, weights, tau, v_thresh, v_reset, dt, T):
        """Numba JIT编译的时间融合LIF - 自动并行利用14核CPU"""
        N = weights.shape[0]
        v = np.zeros((T, N), dtype=np.float32)
        spikes = np.zeros((T, N), dtype=np.float32)
        decay = np.exp(-dt / tau)

        for t in prange(1, T):
            current = np.dot(weights, inputs[t])
            v[t] = v[t-1] * decay + current
            spikes[t] = (v[t] >= v_thresh).astype(np.float32)
            v[t] = v[t] * (1 - spikes[t]) + v_reset * spikes[t]

        return spikes


class NumbaAcceleratedSNN(BaseModule):
    """Numba JIT加速的SNN - 专为Ultra5 14核CPU优化"""

    def __init__(self, input_dim, hidden_dim, output_dim, tau=20.0, v_thresh=1.0,
                 v_reset=0.0, dt=1.0, time_steps=10):
        super().__init__(name='NumbaAcceleratedSNN')
        if not _HAS_NUMBA:
            raise ImportError("Numba not installed. Install with: pip install numba")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.tau = tau
        self.v_thresh = v_thresh
        self.v_reset = v_reset
        self.dt = dt
        self.time_steps = time_steps

        scale_in = np.sqrt(2.0 / input_dim)
        scale_hidden = np.sqrt(2.0 / hidden_dim)

        self.w1 = np.random.randn(hidden_dim, input_dim).astype(np.float32) * scale_in
        self.w2 = np.random.randn(output_dim, hidden_dim).astype(np.float32) * scale_hidden

        self.v_hidden = np.zeros(hidden_dim, dtype=np.float32)
        self.v_output = np.zeros(output_dim, dtype=np.float32)

    def forward(self, input_data):
        """前向传播 - 使用Numba JIT加速"""
        if input_data.ndim == 1:
            inputs = np.tile(input_data.reshape(1, -1), (self.time_steps, 1)).astype(np.float32)
        else:
            inputs = input_data.astype(np.float32)

        hidden_spikes = _numba_lif_fused_batch(
            inputs, self.w1, self.tau, self.v_thresh,
            self.v_reset, self.dt, self.time_steps
        )

        output_spikes = _numba_lif_fused_batch(
            hidden_spikes, self.w2, self.tau, self.v_thresh,
            self.v_reset, self.dt, self.time_steps
        )

        return output_spikes[-1]

    def reset(self):
        """重置状态"""
        self.v_hidden.fill(0.0)
        self.v_output.fill(0.0)
