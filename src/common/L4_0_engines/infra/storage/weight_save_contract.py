# -*- coding: utf-8 -*-
"""权重存储契约（P1050）— 训练权重唯一保存/加载入口。

强制口径：
  - 训练闭环（统一计算图/参数共享/参数统一）产出的唯一 state_dict，只能经本模块
    落盘，底层一律走 WeightSharder 的 .nshard + manifest，并在 StorageLayer 登记；
  - 组件与引擎禁止自行 open/write/torch.save 权重文件，禁止再产生 part_*.pt；
  - 唯一权重根 = data/weights（.nshard 位于 data/weights/shards/<model_key>/）。

本模块只做薄封装，真实读写在 StorageLayer / WeightSharder，便于调用方引用稳定路径。
"""
from __future__ import annotations

from typing import Any, Dict, Optional


def save_contract_state_dict(
    model_key: str,
    state_dict: Dict[str, Any],
    *,
    step: Optional[int] = None,
    loss: Optional[float] = None,
    arch: Optional[str] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """保存训练 state_dict 到唯一 .nshard 路径，返回落盘证据。"""
    from common.L4_0_engines.infra.storage.layer import StorageLayer

    return StorageLayer().save_contract_shard(
        model_key,
        state_dict,
        step=step,
        loss=loss,
        arch=arch,
        extra_meta=extra_meta,
    )


def load_contract_state_dict(
    model_key: str,
    *,
    as_torch: bool = True,
) -> Dict[str, Any]:
    """从唯一 .nshard 路径重新加载 state_dict。"""
    from common.L4_0_engines.infra.storage.layer import StorageLayer

    return StorageLayer().load_contract_shard(model_key, as_torch=as_torch)


def verify_contract_state_dict(model_key: str):
    """逐 chunk SHA256 校验契约分片完整性。"""
    from common.L4_0_engines.infra.storage.layer import StorageLayer

    return StorageLayer().verify_contract_shard(model_key)


__all__ = [
    "save_contract_state_dict",
    "load_contract_state_dict",
    "verify_contract_state_dict",
]
