# -*- coding: utf-8 -*-
"""
通用装载池（配置驱动）— P494 四十九轮扩展

问题：全脑 + 智能体系统 144 处 torch.load（95 文件），多路径重复 torch.load
      同一大文件（如 checkpoint 1.3GB×5），浪费文件 IO 与解析。
方案：配置驱动通用装载池——声明哪些装载点池化（configs/common/infra/loading_pool.yaml），
      统一吞吐：首次装载入池，后续命中复用，各调用方仅消费。

接入方式（调用方 loader 处）：
    from common.L5_0_core.loading_pool import load_via_pool
    ckpt = load_via_pool(path, lambda p: torch.load(p, map_location="cpu", weights_only=True),
                         pool_key="checkpoint")

规则（loading_pool.yaml）：
    pools.<name>.enabled        是否启用该池
    pools.<name>.max_entries    池内缓存条目上限（保留数量）
    pools.<name>.evict_after_consume  注入后即剔除（one-shot，默认 false）
    pools.<name>.include_paths  命中这些路径片段才池化（其余直载）

不建独立模块：此为 L5_0_core 核心工具（path_canon 同级），非业务模块/训练器。
[2026-10-04 创建] P494 配置化装载池扩展
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, Optional

_logger = logging.getLogger(__name__)


class _LoadingPool:
    """单个命名池：命中 include 前缀且 enabled 才缓存，线程安全"""

    def __init__(self, name: str, cfg: Dict[str, Any]):
        self._name = name
        self._enabled = bool(cfg.get("enabled", True))
        self._max = int(cfg.get("max_entries", 64))
        # [C4-02 治理] 注入后即剔除（one-shot）：命中 include 的装载结果不驻留池内，
        # 避免组件参数一份 + 池内反序列化 dict 一份的双份常驻。默认 False 保留原
        # 复用语义；确有重复装载复用需求的池保持 False，由 max_entries 限制保留数量。
        self._evict_after_consume = bool(cfg.get("evict_after_consume", False))
        self._include = [str(p).replace("\\", "/") for p in cfg.get("include_paths", [])]
        self._cache: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def _should_pool(self, path: str) -> bool:
        if not self._enabled:
            return False
        ap = path.replace("\\", "/")
        # 宽松子串匹配：相对/绝对路径均命中声明片段（如 "data/checkpoints/"）
        return any(inc in ap for inc in self._include if inc)

    def get(self, path: str, loader_fn: Callable[[str], Any]) -> Any:
        if not self._should_pool(path):
            return loader_fn(path)
        with self._lock:
            if path in self._cache:
                return self._cache[path]
        obj = loader_fn(path)  # 锁外加载，避免持锁长载
        with self._lock:
            # [C4-02 治理] one-shot 池：新鲜装载结果不入池，注入完成后不驻留副本。
            if not self._evict_after_consume \
                    and path not in self._cache and len(self._cache) < self._max:
                self._cache[path] = obj
            return self._cache.get(path, obj)

    def discard(self, path: str) -> None:
        """剔除单条池内条目（注入完成后释放中间副本）。"""
        with self._lock:
            self._cache.pop(path, None)

    def stats(self) -> Dict[str, Any]:
        """只读 introspection：条目数与键列表（不返回张量本体）。"""
        with self._lock:
            return {"entries": len(self._cache), "keys": list(self._cache.keys())}

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


_pools: Dict[str, _LoadingPool] = {}
_pools_lock = threading.Lock()
_config_cache: Optional[Dict[str, Any]] = None


def _get_config() -> Dict[str, Any]:
    """读取装载池配置：config_router 优先，失败降级直接读 yaml"""
    global _config_cache
    if _config_cache is not None:
        return _config_cache
    cfg: Dict[str, Any] = {}
    try:
        from common.L2_0_tools.config.config_router import load_yaml_config
        _c = load_yaml_config("loading_pool")
        if isinstance(_c, dict) and _c:
            cfg = _c
    except Exception as e:
        _logger.debug("_get_config 操作失败: %s", e)
    if not cfg:
        import os
        import yaml
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "..", "configs",
                         "common", "infra", "loading_pool.yaml")
        try:
            with open(p, encoding="utf-8") as f:
                _c = yaml.safe_load(f) or {}
            if isinstance(_c, dict):
                cfg = _c
        except Exception as e:
            _logger.debug("_get_config 操作失败: %s", e)
    _config_cache = cfg
    return cfg


def load_via_pool(path: str,
                  loader_fn: Callable[[str], Any],
                  pool_key: str = "default") -> Any:
    """统一吞吐入口：命中配置池规则 → 池缓存复用；否则直接 loader_fn"""
    cfg = _get_config()
    pools_cfg = (cfg or {}).get("pools", {}) or {}
    with _pools_lock:
        pool = _pools.get(pool_key)
        if pool is None:
            pool = _LoadingPool(pool_key, pools_cfg.get(pool_key, {}) or {})
            _pools[pool_key] = pool
    return pool.get(path, loader_fn)


def clear_pool(pool_key: Optional[str] = None) -> None:
    """清空池缓存（运行时重载/测试）"""
    with _pools_lock:
        if pool_key is None:
            _pools.clear()
        elif pool_key in _pools:
            _pools[pool_key].clear()


def discard_entry(pool_key: str, path: str) -> None:
    """剔除指定池内单条条目（注入完成后释放中间副本；无条目时静默）。"""
    with _pools_lock:
        pool = _pools.get(pool_key)
    if pool is not None:
        pool.discard(path)


def inspect_pools() -> Dict[str, Dict[str, Any]]:
    """只读 introspection：各池条目数与键列表，供治理/测试核对驻留规模。"""
    with _pools_lock:
        keys = list(_pools.keys())
    return {key: _pools[key].stats() for key in keys}


def _reload_config() -> None:
    """强制重读配置（配置热改后调用）"""
    global _config_cache
    _config_cache = None
    _get_config()
