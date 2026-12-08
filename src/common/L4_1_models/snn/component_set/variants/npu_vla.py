import numpy as np
import torch
import torch.nn as nn
import logging
from typing import Optional, List, Dict, Any

from .numpy_snn import NumPySNN
from .numba_snn import NumbaAcceleratedSNN, _HAS_NUMBA

from common.L3_0_base import BaseModule
from common.L3_0_base.models_neural.module_builder import ModuleBuilder

logger = logging.getLogger("HybridVLASystem")
_HAS_NPU = False
try:
    import openvino as ov
    _HAS_NPU = True
except ImportError as e:
    logger.debug("npu_vla 执行失败: %s", e)
    ov = None


def get_hardware_info():
    """获取硬件加速信息"""
    info = {
        'numba_available': _HAS_NUMBA,
        'openvino_available': _HAS_NPU,
        'npu_devices': [],
        'recommended_config': 'CPU'
    }

    if _HAS_NPU:
        try:
            core = ov.Core()
            info['npu_devices'] = core.available_devices
            if 'NPU' in core.available_devices:
                info['recommended_config'] = 'NPU'
            elif _HAS_NUMBA:
                info['recommended_config'] = 'CPU+Numba'
        except Exception as e:
            logger.warning("get_hardware_info 执行失败: %s", e)
    elif _HAS_NUMBA:
        info['recommended_config'] = 'CPU+Numba'

    return info


class NPUSNNWrapper(BaseModule):
    """NPU加速的SNN包装器 - 使用Intel AI Boost (13 TOPS)"""

    def __init__(self, snn_model, input_shape, device="NPU"):
        super().__init__(name='NPUSNNWrapper')
        if not _HAS_NPU:
            raise ImportError("OpenVINO not installed. Install with: pip install openvino")

        self.snn_model = snn_model
        self.input_shape = input_shape
        self.device = device
        self.compiled_model = None
        self.core = ov.Core()

        self._compile_to_npu()

    def _compile_to_npu(self):
        """将模型编译到NPU"""
        import io
        import torch

        if hasattr(self.snn_model, 'state_dict'):
            dummy_input = torch.randn(self.input_shape)

            if hasattr(self.snn_model, 'reset_state'):
                self.snn_model.reset_state()

            buf = io.BytesIO()
            torch.onnx.export(self.snn_model, dummy_input, buf,
                            export_params=True, opset_version=11)
            buf.seek(0)

            model = self.core.read_model(buf)
            self.compiled_model = self.core.compile_model(model, self.device)
        else:
            print("Warning: Model type not supported for NPU compilation")

    def forward(self, input_data):
        """NPU加速前向传播"""
        if self.compiled_model is None:
            if hasattr(self.snn_model, 'forward'):
                return self.snn_model.forward(input_data)
            return input_data

        input_tensor = input_data.astype(np.float32)
        result = self.compiled_model(input_tensor)
        return next(iter(result.values()))

    def get_available_devices(self):
        """获取可用设备列表"""
        if _HAS_NPU:
            return self.core.available_devices
        return []


class HybridVLASystemNpuVla(nn.Module, BaseModule):
    """混合VLA系统 - 云端视觉理解 + NPU/CPU SNN动作生成

    专为Ultra5-225H优化：
    - 云端API: 视觉理解（每3-5秒调用）
    - NPU: SNN动作生成（13 TOPS算力）
    - CPU: 截图捕获 + 鼠标控制（14核并行）
    """

    def __init__(self, input_dim=512, hidden_dim=256, output_dim=5,
                 use_npu=True, use_numba=True,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='HybridVLASystem')
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.device = "CPU"
        self.snn = None

        # 配置驱动的可学习层构建
        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入配置")
        
        ModuleBuilder.build_layers(
            self,
            layer_config,
            context={
                'input_dim': input_dim,
                'hidden_dim': hidden_dim,
                'output_dim': output_dim
            }
        )

        if use_npu and _HAS_NPU:
            try:
                base_snn = NumPySNN([input_dim, hidden_dim, output_dim])
                self.snn = NPUSNNWrapper(base_snn, (1, input_dim, 10))
                self.device = "NPU"
                print("✓ NPU加速已启用（Intel AI Boost 13 TOPS）")
            except Exception as e:
                print(f"⚠ NPU初始化失败: {e}，回退到CPU模式")
                use_npu = False

        if not use_npu and use_numba:
            try:
                from .numba_snn import _HAS_NUMBA
                if _HAS_NUMBA:
                    self.snn = NumbaAcceleratedSNN(input_dim, hidden_dim, output_dim)
                    self.device = "CPU+Numba"
                    print("✓ Numba JIT加速已启用（14核并行）")
                else:
                    use_numba = False
            except Exception as e:
                print(f"⚠ Numba初始化失败: {e}，回退到纯CPU模式")
                use_numba = False

        if self.snn is None:
            self.snn = NumPySNN([input_dim, hidden_dim, output_dim])
            self.device = "CPU"
            print("✓ 纯CPU模式运行")

        self.action_map = {
            0: "click",
            1: "up",
            2: "down",
            3: "left",
            4: "right"
        }

    def decode_action(self, spikes):
        """解码脉冲为动作"""
        if spikes.ndim > 1:
            spikes = spikes[-1] if spikes.ndim == 2 else spikes

        spike_rates = spikes.mean(axis=0) if spikes.ndim > 1 else spikes
        action_idx = int(np.argmax(spike_rates))
        action_type = self.action_map.get(action_idx, "click")
        confidence = float(spike_rates[action_idx] if spike_rates.ndim > 0 else spike_rates)

        return action_idx, action_type, confidence

    def run_step(self, visual_features):
        """运行一步推理"""
        spikes = self.snn.forward(visual_features)
        action_idx, action_type, confidence = self.decode_action(spikes)
        return {
            'action_idx': action_idx,
            'action_type': action_type,
            'confidence': confidence,
            'device': self.device,
            'spikes': spikes
        }
    
    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        """默认层配置 — VLA 动作投影头"""
        return [
            {
                'name': 'visual_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${input_dim}',
                    'out_features': '${hidden_dim}'
                }
            },
            {
                'name': 'action_head',
                'type': 'Linear',
                'args': {
                    'in_features': '${hidden_dim}',
                    'out_features': '${output_dim}'
                }
            },
            {
                'name': 'vla_norm',
                'type': 'LayerNorm',
                'args': {
                    'normalized_shape': '${hidden_dim}'
                }
            }
        ]
    
    def forward(self, x):
        """PyTorch 前向传播: 视觉特征 → 动作logits"""
        projected = self.visual_projection(x)
        normalized = self.vla_norm(projected)
        actions = self.action_head(normalized)
        return actions
