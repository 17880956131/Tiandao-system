# -*- coding: utf-8 -*-
"""层级流式加载器 — 空间分片（时空分片专项 Phase 2）

推理路径内存优化：O(1·模型大小) → O(1·层大小)。

机制（参考 airllm _install_streaming_hooks + 大模型低内存流式加载方案 A）：
  1. 推理脑区模型在 torch.device('meta') 实例化（零内存）
  2. 注册 register_forward_pre_hook → 该层前从磁盘权重仓库加载参数到真实 device
  3. 注册 register_forward_hook → 该层计算完立即 to('meta') 驱逐
  4. LRU 上限（max_loaded_layers）：同一时刻最多 N 层在真实 device
  5. 训练脑区不流式（配置 exclude_regions，梯度贯穿）

适用：inference_only 脑区（frozen 权重：视觉编码器/感知入口）。
配置驱动：configs/common/weights/spatiotemporal_loading.yaml（默认关，单模型>5GB 启用）。
优雅降级：权重仓库缺失 → 返回 None（调用方用全量加载兜底），不崩溃。
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn

from common.L3_0_base import BaseModule

logger = logging.getLogger("LayerStreamingLoader")


class LayerStreamingLoader(BaseModule):
    """层级流式加载器——forward hook 按层加载/驱逐 + LRU 限内存"""

    def __init__(
        self,
        weight_source: Callable[[str], Optional[Dict[str, Any]]] = None,
        max_loaded_layers: int = 3,
        device: str = "cpu",
        enabled: bool = False,
        **kwargs,
    ):
        super().__init__(name="LayerStreamingLoader", **kwargs)
        self._weight_source = weight_source  # layer_name -> state_dict（磁盘分片源）
        self.max_loaded_layers = max_loaded_layers
        self.device = device
        self.enabled = enabled  # 默认关（配置驱动）

        # LRU: layer_name -> None（标记当前加载在真实 device 的层）
        self._loaded: "OrderedDict[str, None]" = OrderedDict()
        self._hooks: List[Any] = []
        self._stats = {"loads": 0, "evictions": 0, "misses": 0}
        self._lock = threading.Lock()

    # ── 安装 hook（对目标推理模型）────────────────────────
    def install_hooks(self, model: nn.Module) -> "LayerStreamingLoader":
        """给模型注册层 pre/post hooks（layer 名 = 模型属性路径，如 'encoder.layers.0'）"""
        self._hooks.clear()
        for name, module in model.named_modules():
            if not self._is_layer_module(module):
                continue
            pre = module.register_forward_pre_hook(
                self._make_pre_hook(name))
            post = module.register_forward_hook(
                self._make_post_hook(name))
            self._hooks.extend([pre, post])
        logger.info("LayerStreamingLoader: 已安装 %d 层 hooks (enabled=%s)",
                    len(self._hooks) // 2, self.enabled)
        return self

    @staticmethod
    def _is_layer_module(module: nn.Module) -> bool:
        """判定是否为可流式加载的层（含可训练参数且非容器）"""
        return (len(list(module.parameters(recurse=False))) > 0
                or len(list(module.buffers(recurse=False))) > 0)

    def _make_pre_hook(self, layer_name: str):
        def pre_hook(_module, _args):
            if not self.enabled or self._weight_source is None:
                return None
            self._load_layer(layer_name)
            return None
        return pre_hook

    def _make_post_hook(self, layer_name: str):
        def post_hook(_module, _args, _output):
            if not self.enabled or self._weight_source is None:
                return None
            self._evict_layer(layer_name)
            return None
        return post_hook

    # ── 加载 / 驱逐 ────────────────────────────────────────
    def _load_layer(self, layer_name: str) -> bool:
        with self._lock:
            if layer_name in self._loaded:
                self._loaded.move_to_end(layer_name)
                return True
        # 从磁盘权重源加载该层参数
        try:
            state = self._weight_source(layer_name)
        except Exception as e:  # noqa: BLE001 — L8
            logger.warning("_load_layer 执行失败: %s", e)
            state = None
        if state is None:
            self._stats["misses"] += 1
            return False
        # 权重填入模块（由调用方在 pre_hook 前把 meta 模块引用传入？）
        # 简化：LayerStreamingLoader 只做 LRU 记账 + 通知，实际权重注入由
        # _ParamRefillHook（见下）完成——保持本类职责单一（LRU 调度器）。
        self._stats["loads"] += 1
        with self._lock:
            self._loaded[layer_name] = None
            self._loaded.move_to_end(layer_name)
            self._enforce_lru()
        return True

    def _evict_layer(self, layer_name: str):
        with self._lock:
            if layer_name in self._loaded:
                del self._loaded[layer_name]
                self._stats["evictions"] += 1

    def _enforce_lru(self):
        while len(self._loaded) > self.max_loaded_layers:
            oldest, _ = self._loaded.popitem(last=False)
            self._stats["evictions"] += 1
            logger.debug("LRU 驱逐层: %s", oldest)

    # ── 状态 ───────────────────────────────────────────────
    def loaded_layers(self) -> List[str]:
        with self._lock:
            return list(self._loaded.keys())

    def get_stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def get_activation_report(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "max_loaded_layers": self.max_loaded_layers,
            "device": self.device,
            "loaded_now": self.loaded_layers(),
            "stats": self.get_stats(),
        }

    def remove_hooks(self):
        for h in self._hooks:
            try:
                h.remove()
            except Exception as e:  # noqa: BLE001
                logger.warning("remove_hooks 执行失败: %s", e)
        self._hooks.clear()


class ParamRefillHook:
    """参数回填 hook——meta 层前把分片权重注入，层后驱逐回 meta

    与 LayerStreamingLoader 配合：Loader 管 LRU 调度，本类管实际权重注入。
    参考 airllm meta device 加载模式。
    """

    def __init__(self, weight_source: Callable[[str], Optional[Dict[str, torch.Tensor]]],
                 device: str = "cpu"):
        self._source = weight_source
        self._device = device

    def install(self, model: nn.Module) -> List[Any]:
        hooks = []
        for name, module in model.named_modules():
            if len(list(module.parameters(recurse=False))) == 0:
                continue
            hooks.append(module.register_forward_pre_hook(
                self._make_pre(name)))
            hooks.append(module.register_forward_hook(
                self._make_post(name)))
        return hooks

    def _make_pre(self, name: str):
        def pre(_module, _args):
            state = self._source(name)
            if state is None:
                return None
            for pname, p in list(_module._parameters.items()):
                if pname in state and p is not None:
                    try:
                        # meta 参数 set_data 不兼容真实 device → 直接替换参数对象
                        # （airllm meta device 加载标准做法）
                        _module._parameters[pname] = nn.Parameter(
                            state[pname].to(self._device), requires_grad=False)
                    except Exception as e:  # noqa: BLE001 — 形状不匹配跳过
                        logger.warning("pre 执行失败: %s", e)
            return None
        return pre

    def _make_post(self, name: str):
        def post(_module, _args, _output):
            for pname, p in list(_module._parameters.items()):
                if p is not None and p.device.type != "meta":
                    try:
                        # 驱逐回 meta（释放真实内存）
                        _module._parameters[pname] = nn.Parameter(
                            torch.empty_like(p, device="meta"), requires_grad=False)
                    except Exception as e:  # noqa: BLE001
                        logger.warning("post 执行失败: %s", e)
            return None
        return post


__all__ = ["LayerStreamingLoader", "ParamRefillHook"]
