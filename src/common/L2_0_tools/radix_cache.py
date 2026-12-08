# -*- coding: utf-8 -*-
"""P0 记忆复用 radix+双货币 — 前缀树缓存 & 独立驱逐

对齐 FreeToken 的 radix_cache / hybrid_radix_cache:
  - 前缀树共享匹配 (prefix reuse)
  - KV 缓存 + 线性状态 双货币独立预算与驱逐
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple


class _Node:
    """前缀树节点

    每个节点对应一个 token。子节点为 children[token]。
    ref_count 统计经过该前缀的序列数，用于前缀共享判定。
    kv / linear_state 分别承载 KV 缓存与线性状态，二者独立预算。
    """

    __slots__ = (
        "token", "children", "ref_count",
        "kv", "linear_state",
        "kv_cost", "linear_cost", "access_ts",
    )

    def __init__(self, token: Optional[int] = None):
        self.token = token
        self.children: Dict[int, "_Node"] = {}
        self.ref_count = 0
        self.kv: Optional[Any] = None
        self.linear_state: Optional[Any] = None
        self.kv_cost = 0
        self.linear_cost = 0
        self.access_ts = 0.0


class RadixCache:
    """前缀树缓存的 KV / 线性状态双货币实现。

    Args:
        max_kv_currency: KV 货币预算上限
        max_linear_currency: 线性状态货币预算上限
    """

    def __init__(self, max_kv_currency: int = 1024, max_linear_currency: int = 1024):
        self._root = _Node()
        self.max_kv_currency = max_kv_currency
        self.max_linear_currency = max_linear_currency
        self._kv_used = 0
        self._linear_used = 0
        self._kv_evictions = 0
        self._linear_evictions = 0
        self._node_count = 0
        self._root_included = False  # 根节点惰性计入，清空后归零
        # [P456] 命中率可观测：前缀查询 / KV 命中 / 复用 token 统计
        self._prefix_queries = 0
        self._kv_hits = 0
        self._matched_tokens = 0
        self._query_tokens = 0

    # ------------------------------------------------------------------ 写入
    def insert(
        self,
        tokens: List[int],
        kv: Optional[Any] = None,
        linear_state: Optional[Any] = None,
        kv_cost: float = 0,
        linear_cost: float = 0,
        access_ts: Optional[float] = None,
    ) -> _Node:
        """插入一条序列，返回终端节点。

        若序列前缀已存在则复用同一链（不重复建节点）。
        终端节点上的 KV / 线性状态写到对应节点并计入货币。
        """
        ts = access_ts if access_ts is not None else time.time()
        node = self._root
        terminal = node
        if tokens and not self._root_included:
            self._node_count += 1  # 首次写入时计入根节点
            self._root_included = True
        self._bump_ref(node)
        for tok in tokens:
            child = node.children.get(tok)
            if child is None:
                child = _Node(tok)
                node.children[tok] = child
                self._node_count += 1
            node = child
            terminal = node
            self._bump_ref(node)

        if kv is not None:
            if node.kv is None:
                self._kv_used += kv_cost
            node.kv = kv
            node.kv_cost = kv_cost
        if linear_state is not None:
            if node.linear_state is None:
                self._linear_used += linear_cost
            node.linear_state = linear_state
            node.linear_cost = linear_cost
        node.access_ts = ts

        self._maybe_evict()
        return terminal

    # ------------------------------------------------------------------ 读取
    def get(self, tokens: List[int], currency: str = "kv") -> Optional[Any]:
        """按序列取出对应货币的缓存，未命中返回 None。"""
        node = self._root
        for tok in tokens:
            node = node.children.get(tok)
            if node is None:
                return None
        if currency == "linear":
            return node.linear_state
        return node.kv

    def longest_prefix_match(self, tokens: List[int]) -> Tuple[int, Optional[Any]]:
        """[P418] 沿前缀树找最长匹配前缀，返回 (匹配长度, 末端节点 KV)

        跨轮对话复用：轮 2 输入 = 轮 1 历史 + 新问题，用本方法一次遍历
        找到最长公共前缀，命中则从该位置起增量计算（跳过历史重算）。

        Returns:
            (match_len, kv)：match_len 为命中前缀长度；kv 为该前缀末节点缓存
            的 KV（无缓存时 kv=None，但仍可提供 match_len 指示）。
        """
        node = self._root
        match_len = 0
        last_payload = None
        last_payload_len = 0
        for tok in tokens:
            child = node.children.get(tok)
            if child is None:
                break
            node = child
            match_len += 1
            if node.kv is not None:
                last_payload = node.kv
                last_payload_len = match_len
        # [P456] 运行期命中统计（hit_rate / reuse_ratio）
        self._prefix_queries += 1
        self._query_tokens += len(tokens)
        if last_payload_len > 0:
            self._kv_hits += 1
            self._matched_tokens += last_payload_len
        return last_payload_len, last_payload

    # ------------------------------------------------------------------ 管理
    def clear(self) -> None:
        self._root = _Node()
        self._node_count = 0
        self._root_included = False
        self._kv_used = 0
        self._linear_used = 0
        self._prefix_queries = 0
        self._kv_hits = 0
        self._matched_tokens = 0
        self._query_tokens = 0

    def get_stats(self) -> Dict[str, Any]:
        return {
            "kv_used": self._kv_used,
            "kv_evictions": self._kv_evictions,
            "linear_used": self._linear_used,
            "linear_evictions": self._linear_evictions,
            "prefix_queries": self._prefix_queries,
            "kv_hits": self._kv_hits,
            "matched_tokens": self._matched_tokens,
            "query_tokens": self._query_tokens,
            "hit_rate": (self._kv_hits / self._prefix_queries)
                if self._prefix_queries else 0.0,
            "reuse_ratio": (self._matched_tokens / self._query_tokens)
                if self._query_tokens else 0.0,
        }

    def __len__(self) -> int:
        return self._node_count

    # ------------------------------------------------------------------ 内部
    @staticmethod
    def _bump_ref(node: _Node) -> None:
        node.ref_count += 1

    def _maybe_evict(self) -> None:
        if self._kv_used > self.max_kv_currency:
            self._evict_currency("kv")
        if self._linear_used > self.max_linear_currency:
            self._evict_currency("linear")

    def _evict_currency(self, currency: str) -> None:
        candidates: List[_Node] = []
        self._collect_payload_nodes(self._root, currency, candidates)
        candidates.sort(key=lambda n: n.access_ts)
        limit = (self.max_kv_currency if currency == "kv"
                 else self.max_linear_currency)
        used = (self._kv_used if currency == "kv"
                else self._linear_used)
        for node in candidates:
            if used <= limit:
                break
            if currency == "kv" and node.kv is not None:
                used -= node.kv_cost
                node.kv = None
                node.kv_cost = 0
                self._kv_evictions += 1
            elif currency == "linear" and node.linear_state is not None:
                used -= node.linear_cost
                node.linear_state = None
                node.linear_cost = 0
                self._linear_evictions += 1
        if currency == "kv":
            self._kv_used = used
        else:
            self._linear_used = used

    @classmethod
    def _collect_payload_nodes(cls, node: _Node, currency: str, out: List[_Node]) -> None:
        if currency == "kv" and node.kv is not None:
            out.append(node)
        elif currency == "linear" and node.linear_state is not None:
            out.append(node)
        for child in node.children.values():
            cls._collect_payload_nodes(child, currency, out)


class RadixKvCacheAdapter:
    """Radix 前缀树适配器，对接 create_kv_cache 的统一入口。

    提供与 KVCacheKvCache 相似的 update / clear / seq_len 接口，
    并额外暴露 reuse 以支持前缀复用判定。
    """

    def __init__(self, max_kv_currency: int = 1024, max_linear_currency: int = 1024):
        self._radix = RadixCache(max_kv_currency, max_linear_currency)
        self._last_k: Optional[Any] = None
        self._last_v: Optional[Any] = None
        self._last_seq_len = 0
        self._quantized = False
        self.quant_bits = 8
        self._quant_dtype: Any = None  # 记录 KV 计算精度（反量化用）
        self._asym: Optional[dict] = None  # [L1b] 非对称量化门控（None=旧对称）

    # ─────────────────────────────────────────────────────────────
    # [P453] 前缀缓存 KV 量化（对齐 vLLM/Gemini KV 量化方向）
    # 插入时量化 KV 为 INT8 存储（省显存），读取时反量化回计算精度。
    # 量化 KV 用 ("Q8", kq, ks, vq, vs) 结构标记，dtype 在首次量化时记录。
    # ─────────────────────────────────────────────────────────────
    def enable_quantization(self, bits: int = 8, asym_cfg: Optional[dict] = None) -> None:
        self.quant_bits = int(bits)
        self._quantized = True
        # [L1b] asym_cfg=None 或 enabled=false → 旧对称 5-tuple 路径（零回归）；
        # enabled=true → 非对称位宽(K/V 不同 bits) + zero-point + V 的 WHT 高斯化。
        self._asym = (asym_cfg
                      if (isinstance(asym_cfg, dict) and asym_cfg.get("enabled"))
                      else None)

    def _q(self, kv):
        """递归量化 KV 结构：真实模型为 [[(k,v),...](layer)](loop) 的 list，
        也兼容 dict([loop][layer]->(k,v)) 与 (k,v) 二元组。"""
        import torch
        from common.L2_0_tools.kv_cache import quantize_kv
        if isinstance(kv, list):
            return [self._q(v) for v in kv]
        if isinstance(kv, dict):
            return {kk: self._q(vv) for kk, vv in kv.items()}
        if isinstance(kv, tuple) and len(kv) == 2 and all(isinstance(x, torch.Tensor) for x in kv):
            if self._quant_dtype is None:
                self._quant_dtype = kv[0].dtype
            if self._asym is None:
                # 旧对称路径：k/v 同 bits，Q8 5-tuple（字节级零回归）
                kq, ks, vq, vs, _, _, _ = quantize_kv(kv[0], kv[1], self.quant_bits)
                return ("Q8", kq, ks, vq, vs)
            # [L1b] 非对称位宽(K/V 不同 bits) + zero-point + V 的 WHT 高斯化 → 8-tuple
            kq, ks, vq, vs, kzp, vzp, vwht = quantize_kv(
                kv[0], kv[1], self.quant_bits,
                k_bits=self._asym.get("k_bits"),
                v_bits=self._asym.get("v_bits"),
                asymmetric=self._asym.get("asymmetric", False),
                wht=self._asym.get("wht_rotate", False),
            )
            return ("Q8", kq, ks, vq, vs, kzp, vzp, vwht)
        return kv

    def _dq(self, qkv):
        """递归反量化量化 KV 结构（list / dict / Q8 标记；5-tuple 旧对称 / 8-tuple L1b 非对称）。"""
        import torch
        from common.L2_0_tools.kv_cache import dequantize_tensor, wht_inverse
        if isinstance(qkv, list):
            return [self._dq(v) for v in qkv]
        if isinstance(qkv, tuple) and len(qkv) == 5 and qkv[0] == "Q8":
            _, kq, ks, vq, vs = qkv
            dtype = self._quant_dtype or torch.bfloat16
            return (dequantize_tensor(kq, ks, dtype),
                    dequantize_tensor(vq, vs, dtype))
        if isinstance(qkv, tuple) and len(qkv) == 8 and qkv[0] == "Q8":
            _, kq, ks, vq, vs, kzp, vzp, vwht = qkv
            dtype = self._quant_dtype or torch.bfloat16
            k = dequantize_tensor(kq, ks, dtype, zp=kzp)
            v = dequantize_tensor(vq, vs, dtype, zp=vzp)
            if vwht is not None:
                v = wht_inverse(v, vwht)
            return (k, v)
        if isinstance(qkv, dict):
            return {kk: self._dq(vv) for kk, vv in qkv.items()}
        return qkv

    def update(self, new_k, new_v, prefix: Optional[List[int]] = None):
        if prefix is None:
            prefix = []
        prefix_list = list(prefix)
        kv = (new_k, new_v)
        if self._quantized:
            kv = self._q(kv)
        self._radix.insert(prefix_list, kv=kv, kv_cost=1)
        self._last_k = new_k
        self._last_v = new_v
        try:
            self._last_seq_len = new_k.shape[-2]
        except Exception:
            self._last_seq_len = 0
        return new_k, new_v

    def insert_kv(self, prefix: List[int], kv: Any) -> None:
        """[P418] 直接存入完整 KV 结构（增量 KV 为 [loop][layer]->(k,v)，不走 (k,v) 二元组包装）

        generate 结束整段 KV 存入，供下一轮 longest_prefix_match 取回复用。
        """
        if self._quantized:
            kv = self._q(kv)
        self._radix.insert(list(prefix), kv=kv, kv_cost=1)

    def clear(self) -> None:
        self._radix.clear()
        self._last_k = None
        self._last_v = None
        self._last_seq_len = 0

    @property
    def seq_len(self) -> int:
        return self._last_seq_len

    def reuse(self, prefix: List[int]) -> bool:
        return self._radix.get(list(prefix), currency="kv") is not None

    def get_kv(self, prefix: List[int]) -> Optional[Tuple[Any, Any]]:
        """[P418] 取出前缀对应的 KV 缓存（命中返回 (k, v)，未命中返回 None）

        与 reuse() 搭配：reuse 判定命中后，用本方法实际取回 KV 作为增量起点。
        KV 结构：[(loop_idx, layer_idx) -> (k, v)]，由调用方（four_head forward）约定。
        """
        raw = self._radix.get(list(prefix), currency="kv")
        if raw is None:
            return None
        if self._quantized:
            return self._dq(raw)
        return raw

    def longest_prefix_match(self, tokens: List[int]) -> Tuple[int, Optional[Any]]:
        """[P418] 沿前缀树找最长匹配前缀，返回 (匹配长度, 末端节点 KV)

        跨轮对话复用：轮 2 输入 = 轮 1 历史 + 新问题，用本方法一次遍历
        找到最长公共前缀，命中则从该位置起增量计算（跳过历史重算）。

        Returns:
            (match_len, kv)：match_len 为命中前缀长度；kv 为该前缀末节点缓存
            的 KV（无缓存时 kv=None，但仍可提供 match_len 指示）。
        """
        match_len, kv = self._radix.longest_prefix_match(list(tokens))
        if kv is not None and self._quantized:
            kv = self._dq(kv)
        return match_len, kv


class ExplicitCacheLayer:
    """[P454] 显式上下文缓存层（对齐 Gemini CachedContent）

    在 radix 隐式前缀缓存之上提供"命名缓存条目"管理：调用方显式声明要缓存
    的内容（cache_name + token 前缀 + TTL），输入以该前缀开头即命中，命中时
    返回匹配长度与 KV，调用方从命中处增量计算（跳过历史重算）。带命中统计
    （queries/hits/saved_tokens），供命中率可观测（P456 接入 console）。
    """

    def __init__(self, radix_adapter: Optional[RadixKvCacheAdapter] = None,
                 max_entries: int = 64, default_ttl: float = 3600.0):
        self._radix = radix_adapter or RadixKvCacheAdapter()
        self._max_entries = int(max_entries)
        self._default_ttl = float(default_ttl)
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._stats = {"queries": 0, "hits": 0, "saved_tokens": 0}

    def register(self, name: str, tokens: List[int],
                 kv: Optional[Any] = None,
                 ttl: Optional[float] = None) -> None:
        """显式注册缓存条目：name + token 前缀 + TTL（默认 default_ttl）。

        tokens 预插入 radix 前缀树（kv 可选），之后输入以该前缀开头即命中。
        """
        if not name or not tokens:
            return
        self._drop_expired()
        if len(self._entries) >= self._max_entries:
            # 满则驱逐最早注册的条目（最简 LRU）
            oldest = min(self._entries, key=lambda k: self._entries[k]["ts"])
            self.invalidate(oldest)
        ttl = float(ttl) if ttl is not None else self._default_ttl
        if kv is not None:
            self._radix.insert_kv(list(tokens), kv)
        else:
            self._radix._radix.insert(list(tokens))  # 仅建前缀，不占 KV 货币
        self._entries[name] = {
            "prefix": list(tokens), "ts": time.time(), "ttl": ttl,
        }

    def match(self, tokens: List[int]) -> Tuple[Optional[str], int, Optional[Any]]:
        """输入与命名缓存条目前缀匹配，返回 (cache_name, match_len, kv)。

        未命中返回 (None, 0, None)。命中时 match_len 个 token 可跳过重算。
        """
        self._stats["queries"] += 1
        self._drop_expired()
        best_name, best_len, best_kv = None, 0, None
        for name, ent in self._entries.items():
            prefix = ent["prefix"]
            n = len(prefix)
            if n <= best_len:
                continue
            if tokens[:n] == prefix:
                best_name, best_len = name, n
                best_kv = self._radix.get_kv(prefix)
        if best_name is not None:
            self._stats["hits"] += 1
            self._stats["saved_tokens"] += best_len
        return best_name, best_len, best_kv

    def invalidate(self, name: str) -> None:
        """显式失效命名缓存条目。"""
        self._entries.pop(name, None)

    def clear(self) -> None:
        self._entries.clear()
        self._stats = {"queries": 0, "hits": 0, "saved_tokens": 0}

    def get_stats(self) -> Dict[str, Any]:
        self._drop_expired()
        s = dict(self._stats)
        s["entries"] = len(self._entries)
        s["hit_rate"] = (s["hits"] / s["queries"]) if s["queries"] else 0.0
        s["radix"] = self._radix._radix.get_stats()
        return s

    def _drop_expired(self) -> None:
        now = time.time()
        expired = [k for k, e in self._entries.items()
                   if now - e["ts"] > e["ttl"]]
        for k in expired:
            self.invalidate(k)


# [P456] 显式缓存默认实例（console 命中率观测读取源）
_DEFAULT_LAYER: Optional[ExplicitCacheLayer] = None


def get_default_layer() -> ExplicitCacheLayer:
    """获取全局默认显式缓存层（懒创建，供运行/观测共用）。"""
    global _DEFAULT_LAYER
    if _DEFAULT_LAYER is None:
        _DEFAULT_LAYER = ExplicitCacheLayer()
    return _DEFAULT_LAYER
