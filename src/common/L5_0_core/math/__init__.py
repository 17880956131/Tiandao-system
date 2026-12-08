"""数学内核解耦层（P714 数学内核解耦专项）。

本包对外暴露：
    - MathBackend: 抽象基类（纯接口，不依赖 torch / numpy）
    - PyTorchBackend / NumpyBackend: 两个具体后端
    - get_math_backend(name): 工厂函数，按名字返回后端实例（配置化）
    - list_available_backends(): 列出当前启用的后端名

接口层（本文件 + backend_base.py / matrix.py / activation.py / loss.py / factory.py）
**绝对不允许 import torch / numpy**，所有具体依赖都下沉到 backends/ 子包。
工厂从 ``configs/model/math_backends.yaml`` 动态加载后端类，
不再在代码里硬编码 if/elif 分支。

作者：徐源泽（17880） + AI 辅助
创建日期：2026-10-15
"""

from common.L5_0_core.math.backend_base import MathBackend
from common.L5_0_core.math.matrix import MatrixOps
from common.L5_0_core.math.activation import ActivationOps
from common.L5_0_core.math.loss import LossOps
from common.L5_0_core.math.factory import (
    get_math_backend,
    list_available_backends,
)


__all__ = [
    "MathBackend",
    "MatrixOps",
    "ActivationOps",
    "LossOps",
    "get_math_backend",
    "list_available_backends",
]
