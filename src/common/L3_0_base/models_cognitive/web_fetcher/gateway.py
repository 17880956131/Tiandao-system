# -*- coding: utf-8 -*-
"""
全局联网网关 — 统一管理所有联网请求 (YAML 驱动, 非硬编码)

设计原则 (与 device_manager.yaml / hardware_registry.yaml 一致):
  1. 所有联网参数从 configs/services/web_gateway.yaml 读取, 不硬编码
  2. 配置文件路径通过 system.yaml → paths.web_gateway 注册
  3. 环境自适应: 通过 switch_profile() 切换 default/learning/low_traffic/offline
  4. 单例模式: 全局唯一实例, 所有联网入口共享限流计数器

核心功能:
  1. 全局唯一实例, 所有联网请求走此入口
  2. 共享缓存 + 全局限流 (避免多入口各自独立消耗流量)
  3. 请求去重 (短时间内相同查询只发一次)
  4. gzip 压缩传输
  5. 结果严格裁剪 (控制返回数据大小)
  6. 流量统计与预算控制
"""
import time
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化
import os
import threading
import logging
from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
from typing import Dict, Any, Optional, Callable
from collections import OrderedDict

logger = get_logger("webgateway")

# ── YAML 配置加载 (参考 camera/config.py 的 read_camera_device_index) ──

_CONFIG_CACHE: Optional[Dict[str, Any]] = None


def _get_project_root() -> str:
    """获取项目根目录"""
    p = os.path.abspath(__file__)
    for _ in range(10):
        if os.path.isdir(os.path.join(p, "configs")):
            return p
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return os.path.dirname(os.path.abspath(__file__))


def _find_system_yaml(root: str) -> str:
    """P327 路由优先：优先从配置路由获取 system 路径，失败回退旧路径（L8 降级）。"""
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _routed = _get_cfg("system", required=False)
        if _routed and os.path.exists(_routed):
            return str(_routed)
    except Exception as e:
        logger.debug("_find_system_yaml 操作失败: %s", e)
    for rel in (os.path.join("configs", "runtime", "system.yaml"),
                os.path.join("configs", "system.yaml")):
        candidate = os.path.join(root, rel)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(root, "configs", "runtime", "system.yaml")


def _find_config_path() -> str:
    """
    查找 web_gateway.yaml 配置文件路径

    优先级:
      0. 配置路由层 (config_router 黄页统一路由)
      1. system.yaml → paths.web_gateway (动态路径注册)
      2. configs/services/web_gateway.yaml (默认位置)
    """
    root = _get_project_root()

    # 优先级 0: 配置路由层 (黄页)
    try:
        from common.L3_0_base.config.config_router import get_config_path as _get_cfg
        _routed = _get_cfg("web_gateway", required=False)
        if _routed and os.path.exists(_routed):
            return str(_routed)
    except Exception as e:
        logger.debug("_find_config_path 操作失败: %s", e)

    # 优先级 1: 从 system.yaml 读取路径
    try:
        import yaml
        system_yaml = _find_system_yaml(root)
        if os.path.exists(system_yaml):
            with open(system_yaml, "r", encoding="utf-8") as f:
                sys_cfg = yaml.safe_load(f) or {}
            paths = sys_cfg.get("paths", {})
            if "web_gateway" in paths:
                p = paths["web_gateway"]
                if not os.path.isabs(p):
                    p = os.path.join(root, p)
                if os.path.exists(p):
                    return p
    except Exception as e:
        logger.debug("_find_config_path 操作失败: %s", e)

    # 优先级 2: 默认位置
    default_path = os.path.join(root, "configs", "web_gateway.yaml")
    return default_path


def load_gateway_config(reload: bool = False) -> Dict[str, Any]:
    """
    加载 web_gateway.yaml 配置 (带缓存)

    参考: camera/config.py 的 read_camera_device_index() — 同样的 YAML 加载 + 缓存模式
    """
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and not reload:
        return _CONFIG_CACHE

    config_path = _find_config_path()
    try:
        import yaml
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                _CONFIG_CACHE = yaml.safe_load(f) or {}
            logger.info("联网网关配置已加载: %s", config_path)
            return _CONFIG_CACHE
    except Exception as e:
        logger.warning("联网网关配置加载失败: %s, 使用兜底默认值", e)

    # 兜底: 返回最小默认配置 (仅在 YAML 不可用时)
    _CONFIG_CACHE = {}
    return _CONFIG_CACHE


class WebFetchGateway:
    """
    全局联网网关 (单例, YAML 驱动)

    所有联网请求应通过 WebFetchGateway.get_instance().fetch() 发起,
    而非各自直接调用 urllib / DDGS / requests。

    配置来源: configs/services/web_gateway.yaml
    路径注册: configs/common/runtime/system.yaml → paths.web_gateway
    """

    _instance: Optional['WebFetchGateway'] = None
    _lock = threading.Lock()

    # ── 兜底默认值 (仅在 YAML 配置不可用时使用) ──
    _FALLBACK = {
        "rate_limit_per_min": 6,
        "daily_budget_bytes": 5_000_000,
        "dedup_window": 30.0,
        "cache_ttl": 7200,
        "max_cache_size": 500,
        "use_gzip": True,
        "max_summary_len": 500,
        "max_snippets": 2,
        "max_snippet_len": 150,
        "max_urls": 3,
    }

    def __init__(self):
        # 加载 YAML 配置
        cfg = load_gateway_config()
        gw_cfg = cfg.get("gateway", {})
        trim_cfg = cfg.get("result_trimming", {})

        # 从配置读取, 不可用时用兜底值
        self._rate_limit = gw_cfg.get("rate_limit_per_min", self._FALLBACK["rate_limit_per_min"])
        self._daily_budget = gw_cfg.get("daily_budget_bytes", self._FALLBACK["daily_budget_bytes"])
        self._dedup_window = gw_cfg.get("dedup_window", self._FALLBACK["dedup_window"])
        self._cache_ttl = gw_cfg.get("cache_ttl", self._FALLBACK["cache_ttl"])
        self._max_cache_size = gw_cfg.get("max_cache_size", self._FALLBACK["max_cache_size"])
        self._use_gzip = gw_cfg.get("use_gzip", self._FALLBACK["use_gzip"])

        self._max_summary_len = trim_cfg.get("max_summary_len", self._FALLBACK["max_summary_len"])
        self._max_snippets = trim_cfg.get("max_snippets", self._FALLBACK["max_snippets"])
        self._max_snippet_len = trim_cfg.get("max_snippet_len", self._FALLBACK["max_snippet_len"])
        self._max_urls = trim_cfg.get("max_urls", self._FALLBACK["max_urls"])

        # 当前剖面
        self._active_profile = "default"

        # 运行时状态
        self._cache: OrderedDict[str, tuple] = OrderedDict()
        self._request_timestamps: list = []
        self._recent_queries: Dict[str, float] = {}

        # 缓存分类配置 (从 YAML 读取)
        cc_cfg = cfg.get("cache_classification", {})
        self._cache_classification_enabled = cc_cfg.get("enabled", True)
        self._semantic_dedup_enabled = cc_cfg.get("semantic_dedup", True)
        self._stopwords = cc_cfg.get("stopwords", [])
        self._cache_categories = cc_cfg.get("categories", {})
        # 分类命中统计
        self._category_stats: Dict[str, int] = {}
        self._semantic_dedup_hits = 0

        # 流量统计
        self._total_bytes_sent = 0
        self._total_bytes_received = 0
        self._daily_bytes_received = 0
        self._daily_reset_time = time.time()

        self._total_requests = 0
        self._cache_hits = 0
        self._dedup_hits = 0
        self._rate_limited_count = 0
        self._budget_exceeded_count = 0

        # [2026-08-21 流量监控] 统计持久化（跨会话审计，L8 失败跳过）
        _stats_cfg = gw_cfg.get("stats_path")
        self._stats_path = str(PROJECT_ROOT / (_stats_cfg or "data/cache/web_gateway_stats.jsonl"))
        self._hist_base: Dict[str, int] = {}
        self._load_stats_base()

        # 联网后端 (可注入, 默认懒加载 RealWebFetcher)
        self._fetch_backend: Optional[Callable[[str], Dict[str, Any]]] = None

    def _load_stats_base(self) -> None:
        """启动时读取历史统计快照作为跨会话 base（L8：文件缺失/损坏跳过）"""
        try:
            import json as _json
            last = None
            with open(self._stats_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        last = _json.loads(line)
            if last:
                _keys = ("total_requests", "cache_hits", "dedup_hits",
                         "semantic_dedup_hits", "rate_limited_count",
                         "budget_exceeded_count", "total_bytes_sent",
                         "total_bytes_received")
                self._hist_base = {k: int(last.get(k, 0) or 0) for k in _keys}
        except Exception:  # noqa: BLE001 — L8
            self._hist_base = {}

    def persist_stats(self) -> None:
        """统计快照落盘（JSONL 追加，跨会话审计；L8：失败仅跳过不阻断）"""
        try:
            import json as _json
            import os
            _d = os.path.dirname(self._stats_path)
            if _d:
                os.makedirs(_d, exist_ok=True)
            snap = {
                "ts": round(time.time(), 3),
                "total_requests": self._total_requests,
                "cache_hits": self._cache_hits,
                "dedup_hits": self._dedup_hits,
                "semantic_dedup_hits": self._semantic_dedup_hits,
                "rate_limited_count": self._rate_limited_count,
                "budget_exceeded_count": self._budget_exceeded_count,
                "total_bytes_sent": self._total_bytes_sent,
                "total_bytes_received": self._total_bytes_received,
                "daily_bytes_received": self._daily_bytes_received,
            }
            with open(self._stats_path, "a", encoding="utf-8") as f:
                f.write(_json.dumps(snap, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.debug("persist_stats 操作失败: %s", e)

    @classmethod
    def get_instance(cls) -> 'WebFetchGateway':
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def set_fetch_backend(self, fn: Callable[[str], Dict[str, Any]]):
        """注入实际联网后端 (通常是 RealWebFetcher.fetch)"""
        self._fetch_backend = fn

    def fetch(self, query_text: str) -> Dict[str, Any]:
        """
        统一联网入口

        流程:
          1. 检查去重 (dedup_window 秒内相同查询直接返回上次结果)
          2. 检查缓存 (cache_ttl 秒内命中缓存)
          3. 检查全局限流 (rate_limit_per_min 次/分钟)
          4. 检查每日流量预算 (daily_budget_bytes)
          5. 调用后端获取数据
          6. 裁剪结果 (控制返回大小)
          7. 更新缓存 + 流量统计
        """
        # 离线模式直接返回空
        if self._rate_limit == 0:
            return {
                "urls": [], "summary": "", "length": 0,
                "duration_ms": 0.0, "pub_time": time.time(),
                "source": "offline", "from_cache": False,
            }

        # [P74] 防断网护栏：系统级流量超日限额 → 拦截自主联网（本地控制永不停）
        try:
            from common.L4_0_engines.cognitive.resource_meter import ResourceMeter
            _rm = ResourceMeter.get_instance()
            if _rm is not None and getattr(_rm, "ok", False):
                _g = _rm.network_gate_blocked()
                if _g.get("blocked") and _g.get("stop_web_gateway"):
                    return {
                        "urls": [], "summary": "", "length": 0,
                        "duration_ms": 0.0, "pub_time": time.time(),
                        "source": "network_gate_blocked", "from_cache": False,
                        "reason": _g.get("reason", "流量超限，自主联网已停"),
                    }
        except Exception as e:
            logger.debug("fetch 操作失败: %s", e)

        self._total_requests += 1
        now = time.time()

        # 语义去重: 提取核心实体, "苹果是什么" → "苹果"
        query_key, category = self._normalize_query(query_text)

        # 每日预算重置
        if now - self._daily_reset_time > 86400:
            self._daily_bytes_received = 0
            self._daily_reset_time = now

        # 1. 去重 (基于归一化后的 key)
        if query_key in self._recent_queries:
            if now - self._recent_queries[query_key] < self._dedup_window:
                self._dedup_hits += 1
                if query_key in self._cache:
                    cached_time, cached_result = self._cache[query_key]
                    result = dict(cached_result)
                    result["from_cache"] = True
                    result["from_dedup"] = True
                    self.persist_stats()  # [2026-08-21] 统计落盘
                    return result

        # 2. 缓存 (使用分类特定的 TTL)
        if query_key in self._cache:
            cached_time, cached_result = self._cache[query_key]
            ttl = self._get_category_ttl(category)
            if now - cached_time < ttl:
                self._cache_hits += 1
                self._category_stats[category] = self._category_stats.get(category, 0) + 1
                result = dict(cached_result)
                result["from_cache"] = True
                result["cache_category"] = category
                self.persist_stats()  # [2026-08-21] 统计落盘
                return result
            else:
                del self._cache[query_key]

        # 3. 全局限流
        self._prune_old_requests(now)
        if len(self._request_timestamps) >= self._rate_limit:
            self._rate_limited_count += 1
            logger.info("全局限流: 每分钟 %d 次已达上限", self._rate_limit)
            self.persist_stats()  # [2026-08-21] 统计落盘
            return {
                "urls": [], "summary": "", "length": 0,
                "duration_ms": 0.0, "pub_time": now,
                "source": "rate_limited", "from_cache": False,
            }

        # 4. 每日流量预算
        if self._daily_bytes_received >= self._daily_budget:
            self._budget_exceeded_count += 1
            logger.warning("每日流量预算耗尽: %d/%d bytes",
                           self._daily_bytes_received, self._daily_budget)
            self.persist_stats()  # [2026-08-21] 统计落盘
            return {
                "urls": [], "summary": "", "length": 0,
                "duration_ms": 0.0, "pub_time": now,
                "source": "budget_exceeded", "from_cache": False,
            }

        # 5. 记录 + 调用后端
        self._recent_queries[query_key] = now
        self._request_timestamps.append(now)

        if self._fetch_backend is None:
            self._init_default_backend()

        try:
            raw_result = self._fetch_backend(query_text) if self._fetch_backend else {}
        except Exception as e:
            logger.debug("联网后端异常: %s", e)
            raw_result = {}

        # 6. 裁剪结果
        result = self._trim_result(raw_result, now)
        result["cache_category"] = category

        # 7. 流量统计 + 缓存
        result_bytes = len(result.get("summary", "").encode("utf-8"))
        self._total_bytes_received += result_bytes
        self._daily_bytes_received += result_bytes
        self._total_bytes_sent += len(query_text.encode("utf-8"))
        # [P74] 天道自身流量记账（护栏口径，L8 降级）
        try:
            from common.L4_0_engines.cognitive.resource_meter import ResourceMeter
            _rm2 = ResourceMeter.get_instance()
            if _rm2 is not None and getattr(_rm2, "ok", False):
                _rm2.record("traffic", bytes=result_bytes)
        except Exception as e:
            logger.debug("fetch 操作失败: %s", e)
        self._put_cache(query_key, result)
        self.persist_stats()  # [2026-08-21] 统计落盘

        return result

    # ── 缓存分类 + 语义去重 ──────────────────────────────────────

    def _normalize_query(self, query_text: str) -> tuple:
        """
        语义去重: 将查询归一化为核心实体, 并自动分类

        示例:
          "苹果是什么"    → ("苹果", "entity")
          "苹果的特征"    → ("苹果", "concept_attribute")
          "苹果 最新数据" → ("苹果 最新数据", "fact")  # 含"最新"但不裁剪
          "量子计算"      → ("量子计算", "default")

        返回: (归一化缓存键, 分类名称)
        """
        query = query_text.strip().lower()

        # 语义去重: 去除停用词, 提取核心实体
        if self._semantic_dedup_enabled:
            original = query
            for sw in sorted(self._stopwords, key=len, reverse=True):
                if sw in query:
                    query = query.replace(sw, "")
            query = query.strip()
            if not query:
                query = original  # 去除停用词后为空, 用原文
            if query != original:
                self._semantic_dedup_hits += 1
                logger.debug("语义去重: '%s' → '%s'", original[:30], query[:30])

        # 自动分类
        category = self._classify_query(query_text)

        return query, category

    def _classify_query(self, query_text: str) -> str:
        """
        根据查询内容自动分类, 返回分类名

        分类规则 (从 YAML 读取):
          - entity:            实体知识 (是什么/是谁/定义)
          - concept_attribute: 概念属性 (特征/属性/功能)
          - fact:              事实信息 (最新/数据/统计)
          - news:              新闻资讯 (新闻/热点/最近)
          - default:           通用
        """
        if not self._cache_classification_enabled:
            return "default"

        query_lower = query_text.lower()

        for cat_name, cat_cfg in self._cache_categories.items():
            if cat_name == "default":
                continue
            keywords = cat_cfg.get("keywords", [])
            for kw in keywords:
                if kw in query_lower:
                    return cat_name

        return "default"

    def _get_category_ttl(self, category: str) -> float:
        """获取分类特定的缓存 TTL (秒)"""
        if not self._cache_classification_enabled:
            return self._cache_ttl

        cat_cfg = self._cache_categories.get(category, {})
        return cat_cfg.get("ttl", self._cache_ttl)

    def _trim_result(self, raw: Dict[str, Any], now: float) -> Dict[str, Any]:
        """严格裁剪联网结果 (参数全部来自 YAML 配置)"""
        summary = raw.get("summary", "")
        if len(summary) > self._max_summary_len:
            summary = summary[:self._max_summary_len]

        snippets = raw.get("snippets", [])
        trimmed_snippets = []
        for s in snippets[:self._max_snippets]:
            trimmed_snippets.append(str(s)[:self._max_snippet_len])

        urls = raw.get("urls", [])[:self._max_urls]

        return {
            "urls": urls,
            "snippets": trimmed_snippets,
            "summary": summary,
            "length": len(summary),
            "duration_ms": raw.get("duration_ms", 0.0),
            "pub_time": raw.get("pub_time", now),
            "source": raw.get("source", "unknown"),
            "from_cache": False,
        }

    def _init_default_backend(self):
        """懒加载默认联网后端 (参数从 YAML 读取)"""
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.real import RealWebFetcher
            cfg = load_gateway_config()
            backends = cfg.get("backends", {})
            ddg_cfg = backends.get("duckduckgo", {})
            wiki_cfg = backends.get("wikipedia", {})

            fetcher = RealWebFetcher(
                max_results=ddg_cfg.get("max_results", 2),
                timeout=ddg_cfg.get("timeout", 8.0),
                cache_ttl=0,             # 网关自己管缓存
                max_cache_size=1,
                rate_limit_per_min=999,  # 网关自己限流
            )
            self._fetch_backend = fetcher.fetch
        except Exception as e:
            logger.warning("默认联网后端加载失败: %s", e)
            self._fetch_backend = lambda q: {
                "urls": [], "summary": "", "length": 0,
                "duration_ms": 0.0, "source": "no_backend",
            }

    def _put_cache(self, key: str, result: Dict[str, Any]):
        if len(self._cache) >= self._max_cache_size:
            self._cache.popitem(last=False)
        self._cache[key] = (time.time(), dict(result))

    def _prune_old_requests(self, now: float):
        cutoff = now - 60.0
        self._request_timestamps = [t for t in self._request_timestamps if t > cutoff]
        expired = [k for k, t in self._recent_queries.items() if now - t > self._dedup_window * 2]
        for k in expired:
            del self._recent_queries[k]

    # ── 环境自适应剖面切换 (参考 device_manager.yaml profiles) ──

    def switch_profile(self, profile_name: str):
        """
        切换联网剖面

        参考: DeviceManager.switch_profile() — 同样的 profile 切换机制

        可用剖面 (定义在 web_gateway.yaml):
          - default:     平衡模式 (6次/min, 5MB/天)
          - learning:    学习模式 (12次/min, 10MB/天)
          - low_traffic: 省流模式 (3次/min, 1MB/天)
          - offline:     离线模式 (禁止联网)
        """
        cfg = load_gateway_config()
        profiles = cfg.get("profiles", {})
        if profile_name not in profiles:
            logger.warning("未知联网剖面: %s, 可用: %s", profile_name, list(profiles.keys()))
            return

        p = profiles[profile_name]
        self._rate_limit = p.get("rate_limit_per_min", self._rate_limit)
        self._daily_budget = p.get("daily_budget_bytes", self._daily_budget)
        self._max_summary_len = p.get("max_summary_len", self._max_summary_len)
        self._max_snippets = p.get("max_snippets", self._max_snippets)
        self._max_urls = p.get("max_urls", self._max_urls)
        self._active_profile = profile_name

        # 切换到离线模式时清空请求计数
        if profile_name == "offline":
            self._request_timestamps.clear()

        logger.info("联网剖面已切换: %s (限流=%d/min, 预算=%d bytes)",
                    profile_name, self._rate_limit, self._daily_budget)

    def get_active_profile(self) -> str:
        return self._active_profile

    # ── 动态配置 (运行时覆盖 YAML, 参考 configure() 旧接口) ──

    def configure(self, max_summary_len: int = None, rate_limit_per_min: int = None,
                  daily_budget_bytes: int = None, cache_ttl: float = None,
                  max_snippets: int = None, max_urls: int = None,
                  dedup_window: float = None):
        """运行时动态调整参数 (覆盖 YAML 配置)"""
        if max_summary_len is not None:
            self._max_summary_len = max_summary_len
        if rate_limit_per_min is not None:
            self._rate_limit = rate_limit_per_min
        if daily_budget_bytes is not None:
            self._daily_budget = daily_budget_bytes
        if cache_ttl is not None:
            self._cache_ttl = cache_ttl
        if max_snippets is not None:
            self._max_snippets = max_snippets
        if max_urls is not None:
            self._max_urls = max_urls
        if dedup_window is not None:
            self._dedup_window = dedup_window

    def get_statistics(self) -> Dict[str, Any]:
        # [2026-08-21 流量监控] 返回跨会话累计 = 会话内 + 历史 base
        hb = self._hist_base
        _req = self._total_requests + hb.get("total_requests", 0)
        _ch = self._cache_hits + hb.get("cache_hits", 0)
        return {
            "total_requests": _req,
            "cache_hits": _ch,
            "dedup_hits": self._dedup_hits + hb.get("dedup_hits", 0),
            "semantic_dedup_hits": self._semantic_dedup_hits + hb.get("semantic_dedup_hits", 0),
            "rate_limited_count": self._rate_limited_count + hb.get("rate_limited_count", 0),
            "budget_exceeded_count": self._budget_exceeded_count + hb.get("budget_exceeded_count", 0),
            "cache_size": len(self._cache),
            "cache_hit_rate": _ch / max(1, _req),
            "total_bytes_sent": self._total_bytes_sent + hb.get("total_bytes_sent", 0),
            "total_bytes_received": self._total_bytes_received + hb.get("total_bytes_received", 0),
            "daily_bytes_received": self._daily_bytes_received,
            "daily_budget": self._daily_budget,
            "daily_budget_usage_pct": round(
                self._daily_bytes_received / max(1, self._daily_budget) * 100, 1
            ),
            "rate_limit_per_min": self._rate_limit,
            "recent_request_count": len(self._request_timestamps),
            "active_profile": self._active_profile,
            "category_stats": dict(self._category_stats),
            "semantic_dedup_enabled": self._semantic_dedup_enabled,
        }

    def reset_daily_budget(self):
        self._daily_bytes_received = 0
        self._daily_reset_time = time.time()

    def reload_config(self):
        """重新加载 YAML 配置 (热更新)"""
        cfg = load_gateway_config(reload=True)
        gw_cfg = cfg.get("gateway", {})
        trim_cfg = cfg.get("result_trimming", {})
        self._rate_limit = gw_cfg.get("rate_limit_per_min", self._rate_limit)
        self._daily_budget = gw_cfg.get("daily_budget_bytes", self._daily_budget)
        self._dedup_window = gw_cfg.get("dedup_window", self._dedup_window)
        self._cache_ttl = gw_cfg.get("cache_ttl", self._cache_ttl)
        self._max_cache_size = gw_cfg.get("max_cache_size", self._max_cache_size)
        self._use_gzip = gw_cfg.get("use_gzip", self._use_gzip)
        self._max_summary_len = trim_cfg.get("max_summary_len", self._max_summary_len)
        self._max_snippets = trim_cfg.get("max_snippets", self._max_snippets)
        self._max_snippet_len = trim_cfg.get("max_snippet_len", self._max_snippet_len)
        self._max_urls = trim_cfg.get("max_urls", self._max_urls)
        # 缓存分类配置热更新
        cc_cfg = cfg.get("cache_classification", {})
        self._cache_classification_enabled = cc_cfg.get("enabled", self._cache_classification_enabled)
        self._semantic_dedup_enabled = cc_cfg.get("semantic_dedup", self._semantic_dedup_enabled)
        self._stopwords = cc_cfg.get("stopwords", self._stopwords)
        self._cache_categories = cc_cfg.get("categories", self._cache_categories)
        logger.info("联网网关配置已热更新")


__all__ = ["WebFetchGateway", "load_gateway_config"]

