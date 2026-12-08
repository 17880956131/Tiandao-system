# -*- coding: utf-8 -*-
"""P603 探测逻辑统一化单元测试。

覆盖 capabilities 权威层 helper（is_gpu_available / normalize_device）与
trunk_utils.resolve_device 的 "gpu" 语义归一化（P598 同源问题回归）。

说明：本机为 Intel Arc XPU（Windows），cuda/mps 恒 False——
分支测试用构造的 HardwareCapability 快照验证，不依赖真实硬件。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))

from common.L3_0_base.hardware.capabilities import (  # noqa: E402
    HardwareCapability,
    is_gpu_available,
    normalize_device,
)
from common.L2_0_tools.training.trunk_utils import resolve_device  # noqa: E402


def _cap(xpu=False, cuda=False, mps=False, cuda_count=0):
    cap = HardwareCapability()
    cap.xpu_available = xpu
    cap.cuda_available = cuda
    cap.cuda_device_count = cuda_count
    cap.mps_available = mps
    return cap


class TestIsGpuAvailable(unittest.TestCase):
    def test_xpu_only(self):
        """Arc XPU 场景：仅 xpu 可用 → GPU=True（P598 根因回归）。"""
        self.assertTrue(is_gpu_available(_cap(xpu=True)))

    def test_cuda_only(self):
        self.assertTrue(is_gpu_available(_cap(cuda=True, cuda_count=1)))

    def test_mps_only(self):
        self.assertTrue(is_gpu_available(_cap(mps=True)))

    def test_cuda_zero_count(self):
        """cuda_available 但设备数为 0 → 不算 GPU（防御）。"""
        self.assertFalse(is_gpu_available(_cap(cuda=True, cuda_count=0)))

    def test_no_gpu(self):
        self.assertFalse(is_gpu_available(_cap()))

    def test_no_snapshot_auto_scan(self):
        """无快照时自动 scan_hardware()（不抛异常、返回 bool）。"""
        with patch(
            "common.L3_0_base.hardware.capabilities.get_capability",
            return_value=None,
        ):
            result = is_gpu_available()
        self.assertIsInstance(result, bool)


class TestNormalizeDevice(unittest.TestCase):
    def test_gpu_to_xpu(self):
        """OSAL 通用语义 'gpu' → 按可用后端解析（Arc=XPU）。"""
        with patch(
            "common.L3_0_base.hardware.capabilities.get_capability",
            return_value=_cap(xpu=True),
        ):
            self.assertEqual(normalize_device("gpu"), "xpu")

    def test_gpu_to_cuda(self):
        with patch(
            "common.L3_0_base.hardware.capabilities.get_capability",
            return_value=_cap(cuda=True, cuda_count=1),
        ):
            self.assertEqual(normalize_device("gpu"), "cuda")

    def test_gpu_no_gpu(self):
        with patch(
            "common.L3_0_base.hardware.capabilities.get_capability",
            return_value=_cap(),
        ):
            self.assertEqual(normalize_device("gpu"), "cpu")

    def test_passthrough(self):
        self.assertEqual(normalize_device("xpu"), "xpu")
        self.assertEqual(normalize_device("cuda"), "cuda")
        self.assertEqual(normalize_device("cpu"), "cpu")

    def test_unknown_to_cpu(self):
        self.assertEqual(normalize_device("nonsense"), "cpu")
        self.assertEqual(normalize_device(""), "cpu")
        self.assertEqual(normalize_device(None), "cpu")

    def test_index_stripped(self):
        self.assertEqual(normalize_device("xpu:0"), "xpu")


class TestResolveDeviceGpuSemantic(unittest.TestCase):
    """trunk_utils.resolve_device：'gpu' 语义 cuda-only → 权威归一化（回归）。
    注：normalize_device 在 resolve_device 函数内导入，无法从模块外 patch——
    改为 patch capabilities 快照，走真实归一化链路。
    """

    def test_gpu_xpu_machine(self):
        with patch(
            "common.L3_0_base.hardware.capabilities.get_capability",
            return_value=_cap(xpu=True),
        ):
            self.assertEqual(resolve_device("gpu"), "xpu")

    def test_gpu_cuda_machine(self):
        with patch(
            "common.L3_0_base.hardware.capabilities.get_capability",
            return_value=_cap(cuda=True, cuda_count=1),
        ):
            self.assertEqual(resolve_device("gpu"), "cuda")

    def test_cuda_direct(self):
        with patch(
            "common.L3_0_base.hardware.capabilities.get_capability",
            return_value=_cap(cuda=True, cuda_count=1),
        ):
            self.assertEqual(resolve_device("cuda"), "cuda")

    def test_gpu_no_gpu_machine(self):
        with patch(
            "common.L3_0_base.hardware.capabilities.get_capability",
            return_value=_cap(),
        ):
            self.assertEqual(resolve_device("gpu"), "cpu")

    def test_xpu_auto(self):
        with patch(
            "common.L3_0_base.hardware.capabilities.get_capability",
            return_value=_cap(xpu=True),
        ):
            self.assertEqual(resolve_device("xpu"), "xpu")
            self.assertEqual(resolve_device("auto"), "xpu")


if __name__ == "__main__":
    unittest.main(verbosity=2)
