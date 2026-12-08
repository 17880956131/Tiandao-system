# -*- coding: utf-8 -*-
"""
Trainer 联网网关 Mixin — P168 代码长度治理提取

从 trainer.py 提取：_get_web_gateway / _get_training_web_interval /
  _get_training_max_queries / _check_web_budget_available /
  _fetch_via_gateway / get_web_usage_stats
"""
from __future__ import annotations

import logging
from typing import Any, Dict

_logger = logging.getLogger("SelfEvolvingTrainer")


class TrainerWebMixin:
    """自演化训练器联网网关 Mixin：训练期间联网查询"""

    def _get_web_gateway(self):
        """获取全局联网网关单例（懒加载）"""
        if not hasattr(self, '_web_gateway_instance'):
            try:
                from common.L3_0_base.models_cognitive.web_fetcher.gateway import WebFetchGateway
                self._web_gateway_instance = WebFetchGateway.get_instance()
                if not hasattr(self, '_web_gateway_training_profile_set'):
                    try:
                        self._web_gateway_instance.switch_profile('training')
                        self._web_gateway_training_profile_set = True
                        _logger.info("联网网关已切换到训练模式 (1GB 预算上限)")
                    except Exception as e:
                        _logger.warning("_get_web_gateway 操作失败: %s", e)
            except Exception:
                self._web_gateway_instance = None
        return self._web_gateway_instance

    def _get_training_web_interval(self) -> int:
        """获取训练期间联网采样间隔（步数）"""
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.gateway import load_gateway_config
            cfg = load_gateway_config()
            gw_cfg = cfg.get("gateway", {})
            return int(gw_cfg.get("training_sample_interval", 50))
        except Exception:
            return 50

    def _get_training_max_queries(self) -> int:
        """获取训练期间每次触发最多查询数"""
        try:
            from common.L3_0_base.models_cognitive.web_fetcher.gateway import load_gateway_config
            cfg = load_gateway_config()
            gw_cfg = cfg.get("gateway", {})
            return int(gw_cfg.get("training_max_queries_per_trigger", 2))
        except Exception:
            return 2

    def _check_web_budget_available(self) -> bool:
        """检查是否还有可用的联网流量预算"""
        gw = self._get_web_gateway()
        if gw is None:
            return True
        try:
            stats = gw.get_statistics()
            daily_used = stats.get("daily_bytes_received", 0)
            daily_budget = stats.get("daily_budget", 1073741824)
            if daily_used >= daily_budget * 0.95:
                if not hasattr(self, '_web_budget_warned') or not self._web_budget_warned:
                    _logger.warning("联网流量预算即将耗尽: %.1f%% 已使用",
                                   daily_used / max(1, daily_budget) * 100)
                    self._web_budget_warned = True
                return False
            return True
        except Exception:
            return True

    def _fetch_via_gateway(self, query: str, fallback_fetcher=None) -> dict:
        """
        通过全局联网网关获取数据（统一流量统计与限流）
        网关不可用时回退到直接调用 fetcher
        """
        gw = self._get_web_gateway()
        if gw is not None:
            try:
                if gw._fetch_backend is None and fallback_fetcher is not None:
                    gw.set_fetch_backend(fallback_fetcher.fetch)
                return gw.fetch(query)
            except Exception as e:
                _logger.warning("_fetch_via_gateway 操作失败: %s", e)
        if fallback_fetcher is not None:
            try:
                return fallback_fetcher.fetch(query)
            except Exception as e:
                _logger.warning("_fetch_via_gateway 操作失败: %s", e)
        return {"urls": [], "summary": "", "length": 0, "source": "error"}

    def get_web_usage_stats(self) -> dict:
        """获取联网流量使用统计"""
        gw = self._get_web_gateway()
        if gw is None:
            return {"status": "unavailable"}
        try:
            return gw.get_statistics()
        except Exception:
            return {"status": "error"}

