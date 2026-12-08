# -*- coding: utf-8 -*-
"""[P1038-S29] concept_decoder 前缀状态缓存宿主桥接 Mixin（方案乙）。

背景：阶段二把 brain_serving whole_brain 请求路径接到前缀状态复用。缓存条目表
与指纹实现下沉 L2 工具层（concept_prefix_state_cache），本 Mixin 仅提供宿主侧
配置读取、缓存挂载与统计出口，供系统宿主在 generate 前桥接；解码器侧通过 L2
懒挂载，不反向 import 本层。

方法契约：
- _p1038_prefix_cache_cfg() -> dict：配置兜底快照；
- _p1038_ensure_prefix_cache(decoder) -> Optional[PrefixStateCache]：懒挂载；
- _p1038_prefix_cache_stats(decoder) -> Optional[dict]：命中率观测出口。

边界：开关关闭/未命中/异常一律回退原全量生成；不改 (token_ids, last_logits)
返回契约；TF 变体与 state_context=False 的 freq_prob 不产生可缓存态。

创建时间：2026-11-19
依赖：L2 concept_prefix_state_cache；不构造张量、无独立 optimizer/backward。
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class ConceptPrefixStateP1038Mixin:
    """前缀状态缓存宿主桥接；只读消费配置与解码器实例，无跨步自管状态。"""

    def _p1038_prefix_cache_cfg(self) -> Dict[str, Any]:
        """配置兜底快照（enabled/max_entries/default_ttl/eviction）。"""
        from common.L2_0_tools.concept_prefix_state_cache import (
            read_prefix_cache_config)
        return read_prefix_cache_config()

    def _p1038_ensure_prefix_cache(
        self, decoder: Any,
    ) -> Optional[Any]:
        """懒挂载前缀缓存到解码器实例；不可用时返回 None。"""
        from common.L2_0_tools.concept_prefix_state_cache import (
            ensure_prefix_cache)
        return ensure_prefix_cache(decoder)

    def _p1038_prefix_cache_stats(self, decoder: Any) -> Optional[Dict[str, Any]]:
        """读取解码器缓存统计；无缓存返回 None。"""
        cache = getattr(decoder, "_p1038_prefix_cache", None)
        if cache is None:
            return None
        try:
            return cache.get_stats()
        except Exception:  # noqa: BLE001 — 观测失败不阻断服务
            return None
