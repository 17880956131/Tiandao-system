# -*- coding: utf-8 -*-
"""
概念剪枝纯函数（P1035 §13 首条单点迁移）。

背景：
  原实现 src/common/L4_0_engines/cognitive/consciousness/variants/daemon.py:428-443
  `_loop_concept_growth`：n=len(hub._concepts)；n>80 时按 activation_count 降序
  保留前 40 条（name=="自我" 不删）→ del 其余。

本模块把剪枝算法单点化为无副作用纯函数：
  - 只做 dict 剪枝，不碰锁、不写 metrics、不打日志、不做 IO；
  - 禁止 import torch / numpy，可在无 torch 环境离线等价验证；
  - 返回删除个数，供 daemon 外层决定是否更新 metrics。

调用约定：
  prune_concepts(hub, max_concepts=80, keep_top=40, protect=("自我",)) -> int
"""
from __future__ import annotations

from typing import Any, Iterable, Set


def prune_concepts(
    hub: Any,
    max_concepts: int = 80,
    keep_top: int = 40,
    protect: Iterable[str] = ("自我",),
) -> int:
    """按 activation_count 降序保留前 keep_top，删除其余（protect 名单内不删）。

    与原 daemon.py:428-443 语义一致：
      1. 仅当 len(hub._concepts) > max_concepts 才剪枝；
      2. 按 activation_count 降序全量排序（Python sorted 稳定，平局保持插入序）；
      3. 排名前 keep_top 一律保留；
      4. 排名 keep_top 之后的条目，name 落在 protect 集合内者保留，其余 del。

    Args:
        hub: 具备 `_concepts` dict（name -> 带 name/activation_count 属性的对象）的对象。
        max_concepts: 概念数阈值，超过才剪枝（原 80）。
        keep_top: 保留的高频条目数（原 40）。
        protect: 受保护的概念名集合，永不删除（原仅 "自我"）。

    Returns:
        实际删除的条目数。hub 为 None 或无 _concepts 时返回 0。
    """
    concepts = getattr(hub, "_concepts", None)
    if concepts is None:
        return 0

    n = len(concepts)
    if n <= max_concepts:
        return 0

    protect_set: Set[str] = set(protect) if protect else set()

    # 原逻辑：sorted(values, key=activation_count, reverse=True)
    ordered = sorted(
        concepts.values(),
        key=lambda c: getattr(c, "activation_count", 0),
        reverse=True,
    )

    pruned = 0
    # 原逻辑：concepts[40:] 中 c.name != "自我" 者删除
    for c in ordered[keep_top:]:
        name = getattr(c, "name", None)
        if name is not None and name in protect_set:
            continue
        # 以 name 为 dict key 删除（原 del self.hub._concepts[c.name]）
        if name in concepts:
            del concepts[name]
            pruned += 1

    return pruned
