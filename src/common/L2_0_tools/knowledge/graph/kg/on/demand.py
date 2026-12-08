r"""
按需知识图谱获取器

查询 KG 未命中时自动从 OwnThink API 拉取并缓存。
缓存位置: data/knowledge/on_demand_cache.json

使用方式:
  from common.L5_0_core.kg_on_demand import query_entity
  triples = query_entity("任意实体名")  # 自动下载+缓存
"""
from __future__ import annotations

import json, os, time, threading, urllib.request, logging
from common.L1_0_definitions.brand import get_logger

_logger = get_logger("kg_ondemand")

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))), "data", "knowledge")
CACHE_FILE = os.path.join(CACHE_DIR, "on_demand_cache.json")

_async_lock = threading.Lock()
_PREFETCH_QUEUE: list = []
_rate_limit_window: float = 60.0
_max_requests_per_window: int = 20
_request_timestamps: list = []


def _check_rate_limit() -> bool:
    global _request_timestamps
    now = time.time()
    _request_timestamps = [t for t in _request_timestamps if now - t < _rate_limit_window]
    if len(_request_timestamps) >= _max_requests_per_window:
        return False
    _request_timestamps.append(now)
    return True


def _load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            _logger.debug("_load_cache 操作失败: %s", e)
    return {"entities": {}, "triples": []}


def _save_cache(cache: dict):
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def _fetch_ownthink(entity: str) -> dict:
    url = "https://api.ownthink.com/kg/knowledge?entity=" + urllib.request.quote(entity)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read().decode())
        if data.get("message") == "success" and isinstance(data.get("data"), dict):
            return data["data"]
    except Exception as e:
        _logger.debug("OwnThink fetch '%s' failed: %s", entity, e)
    return {}


def _data_to_triples(data: dict, entity: str) -> list:
    triples = []
    desc = data.get("desc", "")
    if desc:
        triples.append({"subject": entity, "predicate": "描述", "object": desc[:150],
                        "confidence": 0.8, "source": "ownthink_ondemand"})
    for tag in data.get("tag", []):
        triples.append({"subject": entity, "predicate": "类别", "object": tag,
                        "confidence": 0.75, "source": "ownthink_ondemand"})
    for attr, val in data.get("avp", []):
        if val and len(str(val)) < 200:
            triples.append({"subject": entity, "predicate": attr, "object": str(val),
                            "confidence": 0.8, "source": "ownthink_ondemand"})
    return triples


def query_entity(entity: str, force_refresh: bool = False) -> list:
    """查询实体 → 缓存命中直接返回, 未命中自动从 OwnThink 下载"""
    with _async_lock:
        cache = _load_cache()

        if not force_refresh and entity in cache["entities"]:
            _logger.debug("KG缓存命中: %s", entity)
            return cache["entities"][entity]

        if not _check_rate_limit():
            _logger.warning("KG按需下载频率限制: %s", entity)
            return []

        _logger.info("KG按需下载: %s", entity)
        data = _fetch_ownthink(entity)
        if not data:
            cache["entities"][entity] = []
            _save_cache(cache)
            return []

        shortened = entity.split("[")[0].strip()
        triples = _data_to_triples(data, entity)

        cache["entities"][entity] = triples
        cache["triples"].extend(triples)
        _save_cache(cache)
        return triples


def prefetch_async(entity: str):
    """异步预取, 不阻塞当前请求"""
    _PREFETCH_QUEUE.append(entity)


def process_prefetch_queue():
    """后台处理预取队列"""
    while _PREFETCH_QUEUE:
        entity = _PREFETCH_QUEUE.pop(0)
        try:
            query_entity(entity)
        except Exception as e:
            _logger.debug("process_prefetch_queue 操作失败: %s", e)


def get_cache_stats() -> dict:
    cache = _load_cache()
    return {"cached_entities": len(cache["entities"]),
            "cached_triples": len(cache["triples"]),
            "entities": sorted(cache["entities"].keys())[:20]}
