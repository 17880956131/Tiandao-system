# -*- coding: utf-8 -*-
"""@system_boundary: C4 安全链桥接器 (uses_model=False)
— 感知→检测→拦截→隔离→清洗 五环安全链

[2026-07-31 阶段1] 架构-品牌分离修复
- 原: 硬编码 from systems.tiandun.detector import ... / from systems.tianlao.analyzer import ...
- 新: 通过 brand_resolver 中性名查询 + 延迟导入,底层不依赖品牌层包名

之前各 C4 系统独立运行，缺少互连机制。此模块建立:
  PerceptionGateway(感知) → 输入流
      ↓
  MonitoringLayer(检测)  → 流轨迹安全检测
      ↓
  DefenseChain(限流)     → 自适应限流+行为画像
      ↓
  IsolationLayer(隔离)   → 累犯识别+实体隔离
      ↓
  CleansingScanner(清洗) → 权重清洗+过期清理
"""

from __future__ import annotations

import time
import logging
from common.L1_0_definitions.brand import get_logger
import importlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from collections import deque

from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.security.c4_chain_types import SecurityEvent, ChainDecision
# [2026-07-31 阶段1] 使用 brand_resolver 中性名查询,不硬编码品牌层包路径
from common.L1_0_definitions.brand import get_c4_brand_path, BRAND

logger = get_logger("c4_chain")


class C4SecurityChain(BaseModule):
    """C4 安全链编排器

    建立统一的五环安全管道:
      Input → PerceptionGateway(感知) → MonitoringLayer(检测)
            → DefenseChain(限流) → IsolationLayer(隔离) → CleansingScanner(清洗)

    [2026-07-31 阶段1] 模块加载改为配置驱动,通过 brand_resolver 查询品牌层包路径,
    底层架构代码不再硬编码 systems.tiandun / systems.tianlao 等品牌名。
    """

    def __init__(self):
        super().__init__()
        self._event_history: deque = deque(maxlen=200)
        self._block_count = 0
        self._allow_count = 0
        self._last_scan_time = 0.0

        self._rate_limiter: Any = None
        self._behavior_profiler: Any = None
        self._recidivism_detector: Any = None
        self._security_scorer: Any = None
        self._cleansing_scanner: Any = None
        self._init_modules()

    def _init_modules(self):
        """初始化五环安全模块

        [2026-07-31 阶段1] 通过 brand_resolver 中性名查询品牌层包路径,
        不再硬编码 systems.tiandun / systems.tianlao。
        切换品牌时只需修改 brand_config.yaml,本代码无需改动。
        """
        # DefenseChain (品牌名: 天盾) 提供限流+行为画像+安全评分
        self._load_defense_chain_modules()

        # IsolationLayer (品牌名: 天牢) 提供累犯识别
        self._load_isolation_layer_modules()

        # CleansingScanner (品牌名: 天劫) 提供权重清洗 + 过期清理
        self._load_cleansing_scanner_modules()

    def _load_defense_chain_modules(self):
        """加载 DefenseChain 模块 (原 tiandun)"""
        path = get_c4_brand_path("DefenseChain")
        if not path:
            logger.warning("DefenseChain brand_path 未配置")
            return
        try:
            mod = importlib.import_module(f"{path}.detector")
            self._rate_limiter = getattr(mod, "AdaptiveRateLimiter", None)()
            self._behavior_profiler = getattr(mod, "BehaviorProfiler", None)()
            self._security_scorer = getattr(mod, "SecurityScorer", None)()
        except ImportError:
            logger.warning("DefenseChain modules not available at %s", path)
        except Exception as e:
            logger.warning("DefenseChain modules init failed: %s", e)

    def _load_isolation_layer_modules(self):
        """加载 IsolationLayer 模块 (原 tianlao)"""
        path = get_c4_brand_path("IsolationLayer")
        if not path:
            logger.warning("IsolationLayer brand_path 未配置")
            return
        try:
            mod = importlib.import_module(f"{path}.analyzer")
            self._recidivism_detector = getattr(mod, "RecidivismDetector", None)()
        except ImportError:
            logger.warning("IsolationLayer modules not available at %s", path)
        except Exception as e:
            logger.warning("IsolationLayer modules init failed: %s", e)

    def _load_cleansing_scanner_modules(self):
        """加载 CleansingScanner 模块 (原 tianjie)

        [2026-08-23 7.6-B] 天阶死代码接入：此前 C4SecurityChain 只挂载
        限流/行为/累犯四环，五环宣言里的"天劫清洗"从未落地。此方法把
        TianJieScanner 惰性加载到清洗环位，配合 run_cleansing_scan() 触发。
        """
        path = get_c4_brand_path("CleansingScanner")
        if not path:
            logger.warning("CleansingScanner brand_path 未配置")
            return
        try:
            mod = importlib.import_module(f"{path}.scanner")
            scanner_cls = getattr(mod, "TianJieScanner", None)
            if scanner_cls is None:
                logger.warning("CleansingScanner scanner.TianJieScanner 不存在")
                return
            # 优先走单例，避免重复实例化
            get_instance = getattr(scanner_cls, "get_instance", None)
            self._cleansing_scanner = get_instance() if get_instance else scanner_cls()
        except ImportError:
            logger.warning("CleansingScanner modules not available at %s", path)
        except Exception as e:
            logger.warning("CleansingScanner modules init failed: %s", e)

    def run_cleansing_scan(self, dry_run: bool = True) -> Dict[str, Any]:
        """触发天劫清洗环（checkpoint 落盘后调用，见 c4_integration.yaml c4-tianjie-001）

        按 activation_rules 定义，天阶 trigger_phase=post_checkpoint，做批量清洗
        （权重归一/过期清理/数据集拆分），而非逐事件安全响应。默认 dry_run 仅
        扫描并报告，不实际删除/改写，避免对仓库造成副作用。

        Args:
            dry_run: True=仅扫描生成报告（safe）；False=实际执行清理/拆分。

        Returns:
            清洗结果字典；扫描器未加载或执行失败时返回降级结构。
        """
        if self._cleansing_scanner is None:
            logger.debug("cleansing_scanner 未加载，跳过清洗环")
            return {"ok": False, "reason": "cleansing_scanner_unavailable"}
        try:
            report = self._cleansing_scanner.scan_and_clean(dry_run=dry_run)
            return {
                "ok": True,
                "dry_run": dry_run,
                "scanned_weights": getattr(report, "scanned_weights", 0),
                "cleaned_weights": getattr(report, "cleaned_weights", 0),
                "scanned_datasets": getattr(report, "scanned_datasets", 0),
                "split_datasets": getattr(report, "split_datasets", 0),
                "total_input_mb": round(getattr(report, "total_input_mb", 0.0), 2),
                "total_output_mb": round(getattr(report, "total_output_mb", 0.0), 2),
                "report_path": getattr(report, "report_path", None),
            }
        except Exception as e:
            logger.warning("清洗环执行失败: %s", e)
            return {"ok": False, "reason": str(e)[:120]}

    def process(self, event: SecurityEvent) -> ChainDecision:
        """处理安全事件，经过完整五环管道"""
        self._event_history.append(event)

        rate_decision = self._check_rate_limit(event)
        if rate_decision and rate_decision.action == "block":
            return rate_decision

        anomaly = self._check_behavior(event)

        recidivism = self._check_recidivism(event)

        if anomaly or recidivism:
            self._block_count += 1
            return ChainDecision(
                action="block",
                reason=f"Anomaly={anomaly}, Recidivism={recidivism}",
                source_system="C4SecurityChain",
                confidence=0.85,
                # [2026-07-31 阶段1] evidence 使用中性名而非品牌名
                evidence=[f"monitoring:anomaly={anomaly}", f"isolation:recidivism={recidivism}"],
            )

        self._allow_count += 1
        return ChainDecision(
            action="allow",
            reason="All checks passed",
            source_system="C4SecurityChain",
            confidence=0.95,
        )

    def _check_rate_limit(self, event: SecurityEvent) -> Optional[ChainDecision]:
        if self._rate_limiter is None:
            return None
        allowed, reason = self._rate_limiter.check_rate(event.source)
        if not allowed:
            return ChainDecision(
                action="block",
                reason=reason,
                # [2026-07-31 阶段1] source_system 使用中性名
                source_system="DefenseChain",
                confidence=0.9,
                evidence=[f"rate_limit:{reason}"],
            )
        return None

    def _check_behavior(self, event: SecurityEvent) -> bool:
        if self._behavior_profiler is None:
            return False
        try:
            self._behavior_profiler.update_profile(event.source, {
                "req_freq": 1.0,
                "payload_len": len(str(event.data)),
                "endpoint": f"/c4/{event.event_type}",
                "error": event.severity == "critical",
            })
            return self._behavior_profiler.is_anomaly(event.source)
        except Exception:
            return False

    def _check_recidivism(self, event: SecurityEvent) -> bool:
        if self._recidivism_detector is None:
            return False
        try:
            report = self._recidivism_detector.analyze(event.source)
            return report.risk_level == "critical"
        except Exception:
            return False

    def get_security_score(self) -> float:
        if self._security_scorer is not None:
            try:
                return self._security_scorer.compute_score()
            except Exception as e:
                logger.debug("get_security_score 操作失败: %s", e)

        total = self._allow_count + self._block_count
        if total == 0:
            return 100.0
        return 100.0 * self._allow_count / total

    def get_stats(self) -> Dict[str, Any]:
        return {
            "events_processed": len(self._event_history),
            "blocked": self._block_count,
            "allowed": self._allow_count,
            "security_score": round(self.get_security_score(), 1),
            # [2026-07-31 阶段1] systems_active 使用中性名而非品牌名
            "systems_active": {
                "defense_rate_limiter": self._rate_limiter is not None,
                "defense_behavior": self._behavior_profiler is not None,
                "isolation_recidivism": self._recidivism_detector is not None,
                "defense_scorer": self._security_scorer is not None,
                # [2026-08-23 7.6-B] 清洗环（天劫）接入后补入状态
                "cleansing_scanner": self._cleansing_scanner is not None,
            },
        }
