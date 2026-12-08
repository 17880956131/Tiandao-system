"""NumPy 数学后端实现（P714 数学内核解耦专项）。

本文件允许 import numpy。
所有数值统一使用 float32，softmax / cross_entropy 手写以和 PyTorch 后端
对齐到 1e-5。

作者：徐源泽（17880） + AI 辅助
创建日期：2026-10-15
"""

from typing import Any, Optional

import numpy as np

from common.L5_0_core.math.backend_base import MathBackend


_DTYPE_MAP = {
    "float32": np.float32,
    "float64": np.float64,
    "int64": np.int64,
    "int32": np.int32,
}


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """手写 log_softmax（数值稳定：减 max）。"""
    x_max = np.max(x, axis=axis, keepdims=True)
    shifted = x - x_max
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


class _NumpyParam:
    """NumPy 后端的可训练参数包装对象。

    持有 ``.data`` (np.float32) 与 ``.grad`` (np.float32 零矩阵)。
    实现 ``__array__`` 使实例可直接参与 np.matmul / np.add 等运算。
    """

    def __init__(self, data: Any) -> None:
        self.data = np.asarray(data, dtype=np.float32).copy()
        self.grad = np.zeros_like(self.data, dtype=np.float32)

    def __array__(self, dtype=None):
        if dtype is None:
            return self.data
        return self.data.astype(dtype)

    @property
    def shape(self):
        return self.data.shape


class NumpyBackend(MathBackend):
    """基于 NumPy 的数学后端（CPU only，无需 GPU）。"""

    # 中心有限差分步长。
    # float32 下 eps=1e-4 会因 loss~2.7 的舍入误差导致梯度误差 ~2e-3；
    # eps=1e-3 平衡截断误差 O(eps^2) 与舍入误差 O(machine_eps/eps)，
    # 实测梯度对齐误差 < 5e-4。
    _FD_EPS = 1e-3

    def __init__(self) -> None:
        # 优化器参数组：[(params_list, lr), ...]
        self._param_groups = []

    # ------------------------------------------------------------------
    # autograd（数值梯度：中心有限差分）
    # ------------------------------------------------------------------
    def make_parameter(self, data: Any, requires_grad: bool = True) -> Any:
        return _NumpyParam(data)

    def backward(self, loss: Any, loss_fn: Optional[callable] = None) -> None:
        if loss_fn is None:
            raise ValueError(
                "NumpyBackend.backward() requires loss_fn callable "
                "for numerical gradient (no autograd graph)."
            )
        eps = self._FD_EPS
        # 遍历所有 group 里的每个 param，逐元素打差分
        for params, _lr in self._param_groups:
            for p in params:
                # 先清零梯度
                p.grad[:] = 0.0
                it = np.nditer(p.data, flags=["multi_index"])
                while not it.finished:
                    idx = it.multi_index
                    orig = p.data[idx]
                    p.data[idx] = orig + eps
                    loss_plus = float(loss_fn())
                    p.data[idx] = orig - eps
                    loss_minus = float(loss_fn())
                    p.data[idx] = orig
                    p.grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
                    it.iternext()

    def zero_grad(self) -> None:
        for params, _lr in self._param_groups:
            for p in params:
                p.grad[:] = 0.0

    # ------------------------------------------------------------------
    # 优化器
    # ------------------------------------------------------------------
    def add_param_group(self, params: list, lr: float) -> None:
        self._param_groups.append((list(params), float(lr)))

    def step(self) -> None:
        for params, lr in self._param_groups:
            for p in params:
                p.data -= lr * p.grad

    # ------------------------------------------------------------------
    # 设备
    # ------------------------------------------------------------------
    def to_device(self, tensor: Any, device: str) -> Any:
        # NumPy 永远 CPU，忽略 device 参数
        return tensor

    def get_device(self) -> str:
        return "cpu"

    # ------------------------------------------------------------------
    # 矩阵
    # ------------------------------------------------------------------
    def matmul(self, a: Any, b: Any) -> Any:
        return np.matmul(a, b)

    def add(self, a: Any, b: Any) -> Any:
        return np.add(a, b)

    def mul(self, a: Any, b: Any) -> Any:
        return np.multiply(a, b)

    def transpose(self, a: Any, dim0: int = -1, dim1: int = -2) -> Any:
        # 归一化负索引
        ndim = a.ndim
        d0 = dim0 if dim0 >= 0 else ndim + dim0
        d1 = dim1 if dim1 >= 0 else ndim + dim1
        return np.swapaxes(a, d0, d1)

    def reshape(self, a: Any, shape: tuple) -> Any:
        return np.reshape(a, shape)

    # ------------------------------------------------------------------
    # 激活
    # ------------------------------------------------------------------
    def relu(self, x: Any) -> Any:
        return np.maximum(x, 0)

    def sigmoid(self, x: Any) -> Any:
        return 1.0 / (1.0 + np.exp(-x))

    def softmax(self, x: Any, axis: int = -1) -> Any:
        x_max = np.max(x, axis=axis, keepdims=True)
        shifted = x - x_max
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

    def tanh(self, x: Any) -> Any:
        return np.tanh(x)

    # ------------------------------------------------------------------
    # 损失
    # ------------------------------------------------------------------
    def cross_entropy(self, pred: Any, target: Any) -> Any:
        """交叉熵：log_softmax + nll_loss（和 PyTorch 口径一致）。

        pred: (batch, classes) logits (np.ndarray, float32)
        target: (batch,) class indices (np.ndarray / list of int)
        """
        pred = np.asarray(pred, dtype=np.float32)
        target = np.asarray(target)
        log_prob = _log_softmax(pred, axis=-1)
        # 取 target 对应位置的 log 概率，求负均值
        n = pred.shape[0]
        chosen = log_prob[np.arange(n), target.astype(np.int64)]
        return np.mean(-chosen)

    def mse(self, pred: Any, target: Any) -> Any:
        return np.mean((pred - target) ** 2)

    def l1(self, pred: Any, target: Any) -> Any:
        return np.mean(np.abs(pred - target))

    # ------------------------------------------------------------------
    # 张量转换
    # ------------------------------------------------------------------
    def to_tensor(self, x: Any, dtype: Optional[str] = "float32") -> Any:
        np_dtype = _DTYPE_MAP.get(dtype, np.float32)
        return np.asarray(x, dtype=np_dtype)

    def from_tensor(self, x: Any) -> Any:
        return np.asarray(x)

    def get_backend_name(self) -> str:
        return "numpy"
