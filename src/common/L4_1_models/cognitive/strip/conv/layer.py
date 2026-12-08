
from __future__ import annotations

from common.L3_0_base import BaseModule

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from common.L1_0_definitions.types.cognitive.strip_conv_types import StripSize

logger = logging.getLogger(__name__)


STRIP_PRESETS: Dict[StripSize, Dict[str, Any]] = {
    StripSize.XS:   {"scale":  7, "dilation": 1, "receptive_field":    49, "params_k": 344},
    StripSize.SM:   {"scale": 11, "dilation": 1, "receptive_field":   121, "params_k": 540},
    StripSize.MD:   {"scale": 17, "dilation": 1, "receptive_field":   289, "params_k": 835},
    StripSize.LG:   {"scale": 23, "dilation": 1, "receptive_field":   529, "params_k": 1130},
    StripSize.XL:   {"scale": 31, "dilation": 1, "receptive_field":   961, "params_k": 1523},
    StripSize.XXL:  {"scale": 41, "dilation": 1, "receptive_field":  1681, "params_k": 2013},
    StripSize.HUGE: {"scale": 51, "dilation": 1, "receptive_field":  2601, "params_k": 2503},
}


@dataclass
class StripConvDescriptor:
    conv_id: str = ""
    in_channels: int = 64
    out_channels: int = 128
    strip_size: int = 31
    horizontal_first: bool = True
    stride: int = 1
    padding: int = 0
    groups: int = 1
    use_depthwise: bool = False
    aspect_enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def receptive_field(self) -> int:
        return self.strip_size * self.strip_size

    def to_dict(self) -> Dict:
        return {
            "id": self.conv_id[:12],
            "in": self.in_channels, "out": self.out_channels,
            "strip": self.strip_size,
            "rf": self.receptive_field,
            "order": "H→V" if self.horizontal_first else "V→H",
            "stride": self.stride,
            "depthwise": self.use_depthwise,
        }


@dataclass
class StripConvOutput:
    conv_id: str = ""
    output_width: int = 0
    output_height: int = 0
    aspect_ratio: float = 1.0
    strip_size_used: int = 31
    horizontal_response: Optional[np.ndarray] = None
    vertical_response: Optional[np.ndarray] = None
    fused_response: Optional[np.ndarray] = None
    compute_ms: float = 0.0

    def to_dict(self) -> Dict:
        h_mean = float(np.mean(self.horizontal_response)) if self.horizontal_response is not None else 0
        v_mean = float(np.mean(self.vertical_response)) if self.vertical_response is not None else 0
        f_mean = float(np.mean(self.fused_response)) if self.fused_response is not None else 0
        return {
            "id": self.conv_id[:12],
            "w×h": f"{self.output_width}×{self.output_height}",
            "ar": round(self.aspect_ratio, 2),
            "strip": self.strip_size_used,
            "h_resp": round(h_mean, 4),
            "v_resp": round(v_mean, 4),
            "fused": round(f_mean, 4),
            "ms": round(self.compute_ms, 2),
        }


class StripConvLayer(BaseModule):

    STRIP_KERNEL_SIZES: List[int] = [7, 11, 17, 23, 31, 41, 51]

    def __init__(self, in_channels: int = 64,
                   out_channels: int = 128,
                   default_strip_size: int = 31,
                   use_depthwise: bool = False,
                   horizontal_first: bool = True,
                   adaptive_strip: bool = True):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.default_strip_size = default_strip_size
        self.use_depthwise = use_depthwise
        self.horizontal_first = horizontal_first
        self.adaptive_strip = adaptive_strip

        self._conv_id_counter = 0

    def compute_strip_response(self, input_data: np.ndarray,
                                  strip_size: int = None,
                                  conv_id: str = "",
                                  input_aspect_ratio: float = None) -> StripConvOutput:
        self._conv_id_counter += 1
        cid = conv_id or f"strip_{self._conv_id_counter}"
        size = strip_size or self.default_strip_size

        h, w = input_data.shape[:2] if len(input_data.shape) >= 2 else (input_data.shape[0], 1)
        ar = input_aspect_ratio or w / max(h, 1)

        if self.adaptive_strip and input_aspect_ratio:
            size = self._adaptive_strip_size(ar, size)

        size = min(size, max(w, h) * 3 // 4, 51)
        size = max(3, size)

        h_kernel_size = min(size, w)
        v_kernel_size = min(size, h)

        horizontal_kernel = np.ones(h_kernel_size) / h_kernel_size
        vertical_kernel = np.ones(v_kernel_size) / v_kernel_size

        if len(input_data.shape) > 2:
            feature_axis = 2
            h_response = np.zeros((h, w))
            v_response = np.zeros((h, w))
            for c in range(min(input_data.shape[feature_axis], 8)):
                channel = input_data[:, :, c] if feature_axis == 2 else input_data[c, :, :]
                for i in range(h):
                    v_response[i, :] += np.convolve(
                        channel[i, :], horizontal_kernel, mode="same",
                    ) / 8.0
                for j in range(w):
                    h_response[:, j] += np.convolve(
                        channel[:, j], vertical_kernel, mode="same",
                    ) / 8.0
        elif len(input_data.shape) == 2:
            h_response = np.zeros((h, w))
            v_response = np.zeros((h, w))
            for i in range(h):
                v_response[i, :] = np.convolve(
                    input_data[i, :], horizontal_kernel, mode="same",
                )
            for j in range(w):
                h_response[:, j] = np.convolve(
                    input_data[:, j], vertical_kernel, mode="same",
                )
        else:
            response = np.convolve(input_data, horizontal_kernel, mode="same")
            return StripConvOutput(
                conv_id=cid, output_width=len(response),
                output_height=1, aspect_ratio=ar,
                strip_size_used=size,
                horizontal_response=response,
                fused_response=response,
            )

        if self.horizontal_first:
            fused = (h_response + v_response) / 2
        else:
            fused = (v_response + h_response) / 2

        return StripConvOutput(
            conv_id=cid,
            output_width=w, output_height=h,
            aspect_ratio=ar,
            strip_size_used=size,
            horizontal_response=h_response,
            vertical_response=v_response,
            fused_response=fused,
        )

    def _adaptive_strip_size(self, aspect_ratio: float,
                                fallback: int) -> int:
        if aspect_ratio > 5:
            return 51
        if aspect_ratio > 3:
            return 41
        if aspect_ratio > 2:
            return 31
        if aspect_ratio > 1.5:
            return 23
        if aspect_ratio > 1.2:
            return 17
        return 11

    def build_strip_block_kernel(self, strip_size: int,
                                    groups: int = 1) -> Dict[str, np.ndarray]:
        return {
            "horizontal": np.random.randn(
                self.in_channels, self.out_channels // groups,
                1, strip_size,
            ) * 0.02,
            "vertical": np.random.randn(
                self.in_channels, self.out_channels // groups,
                strip_size, 1,
            ) * 0.02,
            "depthwise_h": np.random.randn(
                self.out_channels, 1, 1, strip_size,
            ) * 0.02 if self.use_depthwise else np.eye(1),
            "depthwise_v": np.random.randn(
                self.out_channels, 1, strip_size, 1,
            ) * 0.02 if self.use_depthwise else np.eye(1),
        }

    def estimate_flops(self, input_h: int, input_w: int,
                         strip_size: int = None) -> Dict[str, float]:
        size = strip_size or self.default_strip_size
        n_elements = input_h * input_w

        flops_h = (
            n_elements * size * self.in_channels * self.out_channels +
            n_elements * self.out_channels
        )
        flops_v = (
            n_elements * size * self.in_channels * self.out_channels +
            n_elements * self.out_channels
        )

        square_flops = (
            n_elements * (size * size) * self.in_channels * self.out_channels
        )

        total = flops_h + flops_v
        reduction = 1 - total / max(square_flops, 1)

        return {
            "horizontal": flops_h,
            "vertical": flops_v,
            "total": total,
            "square_equivalent": square_flops,
            "reduction_vs_square": round(reduction * 100, 1),
            "strip_size": size,
            "receptive_field": size * size,
        }

    def get_preset_kernels(self) -> Dict[str, Dict]:
        return {
            s.name: {
                "size": s.value,
                **STRIP_PRESETS[s],
            }
            for s in StripSize
        }

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "default_strip_size": self.default_strip_size,
            "horizontal_first": self.horizontal_first,
            "adaptive_strip": self.adaptive_strip,
            "depthwise": self.use_depthwise,
            "kernel_presets": self.get_preset_kernels(),
            "conv_id_counter": self._conv_id_counter,
        }


__all__ = [
    "StripConvLayer",
    "StripConvDescriptor",
    "StripConvOutput",
    "StripSize",
    "STRIP_PRESETS",
]
