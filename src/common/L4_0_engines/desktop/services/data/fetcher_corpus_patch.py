# -*- coding: utf-8 -*-
"""
[P573续 2026-10-13 P1] 联网采集→训练语料装配链补丁（规则G：主文件超500行）

基类: UnifiedDataPipeline / DataFetcher（fetcher.py，637 行已超 500 上限）
扩展: get_data_pipeline() 模块级懒加载单例装配入口 + fetch_urls_capped 每轮限流

装配链（L3接线→L4装配→L5消费）:
  get_data_pipeline() 构造 DataFetcher + UnifiedDataPipeline
    → set_corpus_sink("auto", enabled=True) 懒加载 RealtimeTrainingData 单例
    → add_corpus_lines 实时入训 + corpus_selfgen_<日期>.txt 按日落盘（落盘即入训）
门控/限流参数一律从 L1 配置读取（configs/services/data/network_corpus_gate.yaml，
经 routes.yaml 路由 load_yaml_config("network_corpus_gate")），禁止硬编码。
限流三重保护: FetchConfig.rate_limit_sec 最小抓取间隔 + fetch_urls_capped 每轮
上限 + _corpus_seen/_content_hashes 同内容去重。
L8: 配置缺失/损坏 → 回退缺省值；sink 不可用 → _feed_corpus 返回 0（零回归）。
"""
import logging
import threading
import time
from typing import Any, Dict, List, Optional

from common.L3_0_base.config.config_router import load_yaml_config

from common.L4_0_engines.desktop.services.data.fetcher import (
    DataFetcher, FetchConfig, FetchSource, UnifiedDataPipeline,
)

logger = logging.getLogger("data_storage_fetcher")

_CONFIG_ROUTE = "network_corpus_gate"

# 缺省门控/限流参数（配置缺失时的 L8 回退值；阈值与 _corpus_gate 默认对齐）
_DEFAULT_GATE = {
    "enabled": True,                # 装配总开关（false 仅构建不接线，零回归）
    "sink": "auto",                 # auto=懒加载 RealtimeTrainingData.get_instance()
    "min_confidence": 0.5,          # 置信度门槛（L10 低质噪声兜底）
    "min_len": 6,                   # 句长下限（过滤碎片）
    "max_len": 128,                 # 句长上限（对齐 self_generated_corpus）
    "min_fetch_interval_sec": 2.0,  # 最小抓取间隔 → FetchConfig.rate_limit_sec
    "max_fetch_per_round": 8,       # 每轮批量抓取 URL 上限（防爬爆）
    "scrape_min_confidence": 0.8,   # scraper 产出固定置信（无 confidence 语义，L10）
    # [P3 收藏通道] 用户主动收藏/剪藏：低频主动动作，不受抓取间隔限流（防爬爆
    # 语义不适用于手动投递）；置信高于 scrape（用户主动收藏=高质量信号）。
    "bookmark_enabled": True,
    "bookmark_min_confidence": 0.9,
    "bookmark_max_text_len": 20000,  # 单次投递文本上限（防灌库）
}

_pipeline: Optional[UnifiedDataPipeline] = None
_pipeline_lock = threading.Lock()


def load_gate_config() -> Dict[str, Any]:
    """读取联网语料门控/限流配置（L1 唯一真相源；缺失/异常回退缺省值）"""
    cfg = dict(_DEFAULT_GATE)
    try:
        data = load_yaml_config(_CONFIG_ROUTE) or {}
        section = data.get(_CONFIG_ROUTE) or {}
        if isinstance(section, dict):
            for k in _DEFAULT_GATE:
                if section.get(k) is not None:
                    cfg[k] = section[k]
    except Exception as e:  # noqa: BLE001 — L8 配置缺失降级
        logger.warning("联网语料门控配置读取失败（回退缺省）: %s", e)
    cfg["enabled"] = bool(cfg["enabled"])
    cfg["min_confidence"] = float(cfg["min_confidence"])
    cfg["min_len"] = int(cfg["min_len"])
    cfg["max_len"] = int(cfg["max_len"])
    cfg["min_fetch_interval_sec"] = float(cfg["min_fetch_interval_sec"])
    cfg["max_fetch_per_round"] = max(1, int(cfg["max_fetch_per_round"]))
    cfg["scrape_min_confidence"] = float(cfg["scrape_min_confidence"])
    cfg["bookmark_enabled"] = bool(cfg["bookmark_enabled"])
    cfg["bookmark_min_confidence"] = float(cfg["bookmark_min_confidence"])
    cfg["bookmark_max_text_len"] = max(1, int(cfg["bookmark_max_text_len"]))
    return cfg


def get_data_pipeline() -> UnifiedDataPipeline:
    """数据管道单例装配入口（模块级懒加载守卫，参照项目 get_xxx 模式）。

    首次调用完成 L4 装配：构造 DataFetcher（rate_limit_sec=配置最小抓取间隔）
    + UnifiedDataPipeline，并 set_corpus_sink 接通"联网→训练语料"消费端
    （RealtimeTrainingData 单例，auto 哨兵懒加载，训练运行期实时注入）。
    enabled=false 时仍返回管道但门控关闭（不写入，L8 零回归）。
    """
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    with _pipeline_lock:
        if _pipeline is None:
            cfg = load_gate_config()
            fcfg = FetchConfig(rate_limit_sec=cfg["min_fetch_interval_sec"])
            pipeline = UnifiedDataPipeline(DataFetcher(config=fcfg))
            # [L4 装配] 接通"联网采集→清洗→语料→训练批"最后一环（P573续 P1）
            pipeline.set_corpus_sink(
                cfg["sink"], enabled=cfg["enabled"],
                min_confidence=cfg["min_confidence"],
                min_len=cfg["min_len"], max_len=cfg["max_len"])
            # [限流] 每轮抓取上限/门控快照注入实例（fetch_urls_capped 据此截断）
            pipeline._fetch_round_cap = cfg["max_fetch_per_round"]
            pipeline._gate_config = cfg
            _pipeline = pipeline
            logger.info(
                "联网采集→训练语料装配链接通: sink=%s enabled=%s "
                "rate_limit=%.1fs round_cap=%d",
                cfg["sink"], cfg["enabled"], cfg["min_fetch_interval_sec"],
                cfg["max_fetch_per_round"])
    return _pipeline


class FetcherCorpusPatch:
    """UnifiedDataPipeline 装配扩展（限流批量抓取；主文件超限，规则G补丁挂载）"""

    def fetch_urls_capped(self, urls: List[str],
                          source: Optional[FetchSource] = None
                          ) -> List[Dict[str, Any]]:
        """每轮限流批量抓取：按 max_fetch_per_round 截断后逐个 process_url。

        防爬爆三重限流之"每轮上限"（另两重：rate_limit_sec 最小抓取间隔 +
        _corpus_seen 同内容去重）。超限 URL 本轮直接丢弃（下一轮重试）。
        """
        all_urls = list(urls or [])
        cap = int(getattr(self, "_fetch_round_cap", 8))
        batch = all_urls[:cap]
        if len(all_urls) > len(batch):
            logger.warning("fetch_urls_capped: 本轮超限丢弃 %d 个 URL（cap=%d）",
                           len(all_urls) - len(batch), cap)
        results = []
        for u in batch:
            r = self.process_url(u, source or FetchSource.URL)
            if r:
                results.append(r)
        return results

    def get_gate_config(self) -> Dict[str, Any]:
        """只读门控/限流配置快照（供审计/HUD/测试）"""
        return dict(getattr(self, "_gate_config", {}))

    def ingest_scrape_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """[P573续 P2] 感知网关 scraper 产出 → 同一语料门控（L5 消费接入）。

        复用 _feed_corpus 三重门控（confidence 门槛/句长/sha256 去重），不复制逻辑：
        content_md 经 DataPurifier 清洗切句 → 固定置信（scrape_min_confidence，
        scraper 无 confidence 语义）→ _feed_corpus(source="web_scrape")。
        限流（复用 P1 配置）：min_fetch_interval_sec 内的产出不入库（丢弃不阻塞）；
        同内容靠 _corpus_seen 跨源去重（cache 命中零重复）。
        返回 {"scrape_kept": n, "scrape_note": 原因}（L8：任何异常不抛出）。
        """
        out: Dict[str, Any] = {"scrape_kept": 0, "scrape_note": ""}
        try:
            if not self._corpus_gate.get("enabled"):
                out["scrape_note"] = "gate_disabled"
                return out
            md = str((result or {}).get("content_md") or "").strip()
            if not md:
                out["scrape_note"] = "empty_content"
                return out
            cfg = self.get_gate_config()
            interval = float(cfg.get("min_fetch_interval_sec", 2.0))
            now = time.time()
            last = float(getattr(self, "_last_corpus_feed_ts", 0.0))
            if now - last < interval:
                out["scrape_note"] = "rate_limited"
                return out
            purified = self._fetcher.purge_text(
                md, source_label=str(result.get("url") or "web_scrape"))
            if purified is None or not purified.sentences:
                out["scrape_note"] = "no_sentences"
                return out
            # L10：scraper 无置信度语义 → 配置固定高置信（门槛仍生效）
            purified.confidence = float(cfg.get("scrape_min_confidence", 0.8))
            written = self._feed_corpus(purified, source="web_scrape")
            if written:
                self._last_corpus_feed_ts = now
            out["scrape_kept"] = written
            out["scrape_note"] = ("ok" if written
                                  else "all_filtered_or_duplicate")
            return out
        except Exception as e:  # noqa: BLE001 — L8 语料接入故障不影响抓取响应
            logger.debug("ingest_scrape_result error: %s", e)
            out["scrape_note"] = "error"
            return out

    def ingest_scrape_results(self,
                              results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """批量 scraper 产出入库：按 max_fetch_per_round 截断后逐条 ingest。

        与 fetch_urls_capped 同构的"每轮上限"限流（复用 _fetch_round_cap）。
        """
        all_results = [r for r in (results or []) if isinstance(r, dict)]
        cap = int(getattr(self, "_fetch_round_cap", 8))
        batch = all_results[:cap]
        kept_total = 0
        for r in batch:
            kept_total += int(self.ingest_scrape_result(r).get(
                "scrape_kept", 0))
        return {
            "scrape_kept": kept_total, "n_input": len(all_results),
            "n_over_cap": max(0, len(all_results) - len(batch)),
        }


    def ingest_bookmark(self, text: str, source_type: str = "bookmark",
                        ref: Optional[str] = None) -> Dict[str, Any]:
        """[P573续 P3] 用户收藏/剪藏文本 → 同一语料门控（用户主动投递入口）。

        API/console 手动投递（POST /api/bookmark/ingest，bookmark_routes 装载），
        无独立监听线程（L2 单循环）；剪贴板感知能力由 L3 os_abstraction
        ClipboardManager 提供，本通道只接收显式投递。
        复用 _feed_corpus 三重门控（confidence 门槛/句长/sha256 去重），不复制
        逻辑：text 经 DataPurifier 清洗切句 → 固定高置信（bookmark_min_confidence，
        用户主动收藏=高质量信号）→ _feed_corpus(source="user_bookmark"/"user_clip")。
        用户低频主动动作，不受 min_fetch_interval_sec 抓取间隔限流（防爬爆语义
        不适用手动投递）；防灌库仅限单次文本长度（bookmark_max_text_len），
        同内容靠 _corpus_seen 跨源去重（重复收藏零重复）。
        返回 {"bookmark_kept": n, "bookmark_note": 原因}（L8：任何异常不抛出）。
        """
        out: Dict[str, Any] = {"bookmark_kept": 0, "bookmark_note": ""}
        try:
            if not self._corpus_gate.get("enabled"):
                out["bookmark_note"] = "gate_disabled"
                return out
            cfg = self.get_gate_config()
            if not cfg.get("bookmark_enabled", True):
                out["bookmark_note"] = "bookmark_disabled"
                return out
            body = str(text or "").strip()
            if not body:
                out["bookmark_note"] = "empty_text"
                return out
            max_text = int(cfg.get("bookmark_max_text_len", 20000))
            if len(body) > max_text:
                out["bookmark_note"] = "text_too_long"
                return out
            purified = self._fetcher.purge_text(
                body, source_label=str(ref or source_type or "user_bookmark"))
            if purified is None or not purified.sentences:
                out["bookmark_note"] = "no_sentences"
                return out
            # L10：用户主动收藏 → 配置固定高置信（门槛仍生效）
            purified.confidence = float(cfg.get("bookmark_min_confidence", 0.9))
            src = "user_clip" if source_type == "clip" else "user_bookmark"
            written = self._feed_corpus(purified, source=src)
            out["bookmark_kept"] = written
            out["bookmark_note"] = ("ok" if written
                                    else "all_filtered_or_duplicate")
            return out
        except Exception as e:  # noqa: BLE001 — L8 收藏入库故障不阻塞 API 响应
            logger.debug("ingest_bookmark error: %s", e)
            out["bookmark_note"] = "error"
            return out


# [规则G补丁挂载] 扩展方法挂到 UnifiedDataPipeline（同 realtime_training_data 先例）
UnifiedDataPipeline.fetch_urls_capped = FetcherCorpusPatch.fetch_urls_capped
UnifiedDataPipeline.get_gate_config = FetcherCorpusPatch.get_gate_config
UnifiedDataPipeline.ingest_scrape_result = FetcherCorpusPatch.ingest_scrape_result
UnifiedDataPipeline.ingest_scrape_results = FetcherCorpusPatch.ingest_scrape_results
UnifiedDataPipeline.ingest_bookmark = FetcherCorpusPatch.ingest_bookmark

__all__ = ["get_data_pipeline", "load_gate_config", "FetcherCorpusPatch"]
