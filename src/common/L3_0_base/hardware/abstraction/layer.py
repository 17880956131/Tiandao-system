from __future__ import annotations
import platform
import logging
from typing import Any, Dict, List, Optional

from common.L1_0_definitions.types.hardware_types import HardwareCapability
from common.L2_0_tools.hardware.capabilities import scan_hardware, get_capability

logger = logging.getLogger(__name__)


class L3HardwareHAL:
    def __init__(self):
        self.supported_devices = ['cpu', 'gpu', 'npu', 'tpu']
        self.current_device: Optional[str] = None
        self.device_info: Dict[str, Any] = {}
        self._backend = None
        self._cap: Optional[HardwareCapability] = None

    def initialize_hardware(self, device_type: str = 'cpu') -> bool:
        if device_type not in self.supported_devices:
            raise ValueError(f"unsupported device: {device_type}")
        self.current_device = device_type
        logger.info("HAL init: %s", device_type)
        self._initialize_device(device_type)
        return True

    def _initialize_device(self, device_type: str) -> None:
        self._cap = scan_hardware()

        if device_type == 'cpu':
            self.device_info['cpu'] = dict(self._cap.cpu)
        elif device_type == 'gpu':
            self.device_info['gpu'] = {
                'available': self._cap.cuda_available,
                'device_count': self._cap.cuda_device_count,
                'devices': self._cap.cuda_device_names,
            }
        elif device_type == 'npu':
            self.device_info['npu'] = {
                'available': self._cap.npu_available,
                'openvino_devices': self._cap.openvino_devices,
            }
        elif device_type == 'tpu':
            self.device_info['tpu'] = {'available': False, 'reason': 'not implemented'}

    def allocate_memory(self, size_bytes: int):
        import ctypes
        return ctypes.create_string_buffer(size_bytes)

    def execute_kernel(self, kernel_code: str, data, parameters: Dict) -> Any:
        return self._execute_hardware_kernel(kernel_code, data, parameters)

    def execute_instruction_sequence(self, instructions: List[Dict],
                                     input_data: Any = None) -> Dict[str, Any]:
        tensors: Dict[str, Any] = {}
        if input_data is not None:
            tensors["input"] = input_data
        outputs = {}
        for i, inst in enumerate(instructions):
            op = inst["op"]
            params = inst.get("params", {})
            sources = inst.get("sources", [])
            target = inst.get("target", f"t{i}")

            src_data = [tensors[s] for s in sources if s in tensors]
            if not src_data and input_data is not None and tensors.get("input") is not None:
                src_data = [input_data]

            if op == "load":
                tensors[target] = params.get("value",
                    __import__('numpy').random.randn(*params.get("shape", (1,))))
            elif op == "conv2d":
                import numpy as np
                if src_data:
                    tensors[target] = np.random.randn(params.get("filters", 32),
                                                       *params.get("kernel", (3, 3)))
            elif op == "dense":
                import numpy as np
                if src_data:
                    tensors[target] = np.random.randn(params.get("units", 64))
            elif op == "relu":
                import numpy as np
                if src_data:
                    tensors[target] = np.maximum(0, np.asarray(src_data[0]))
            elif op == "flatten":
                import numpy as np
                if src_data:
                    tensors[target] = np.asarray(src_data[0]).ravel()
            elif op == "softmax":
                import numpy as np
                if src_data:
                    x = np.asarray(src_data[0])
                    x = x - x.max()
                    tensors[target] = np.exp(x) / np.exp(x).sum()
            elif op == "store":
                outputs[target] = src_data[0] if src_data else None

            logger.debug("inst[%d]: %s → %s", i, op, target)

        return {"tensors": tensors, "outputs": outputs}

    def _execute_hardware_kernel(self, kernel_code: str, data, parameters: Dict) -> Any:
        import numpy as np
        if kernel_code == 'conv2d':
            return np.random.randn(parameters['filters'],
                                   parameters['kernel_size'][0],
                                   parameters['kernel_size'][1])
        elif kernel_code == 'dense':
            return np.random.randn(parameters['units'])
        elif kernel_code == 'relu':
            return np.maximum(0, np.asarray(data))
        else:
            raise ValueError(f"unknown kernel: {kernel_code}")

    def get_device_info(self) -> Dict[str, Any]:
        return self.device_info

    def get_current_device(self) -> Optional[str]:
        return self.current_device

    def validate_device(self, device_type: str) -> bool:
        if device_type == 'gpu':
            cap = get_capability()
            return cap.cuda_available if cap else False
        if device_type == 'npu':
            cap = get_capability()
            return cap.npu_available if cap else False
        if device_type == 'tpu':
            return False
        return True


# 历史别名（L37 兼容：L5_2_services 薄壳期望旧名 HardwareAbstractionLayer）
HardwareAbstractionLayer = L3HardwareHAL
