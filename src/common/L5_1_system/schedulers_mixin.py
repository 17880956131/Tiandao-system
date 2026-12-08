# -*- coding: utf-8 -*-
"""
天道系统 — 后台调度 Mixin
================================================
WholeBrainSystemSchedulersMixin: WholeBrainSystem 的后台任务调度扩展

提取自 whole_brain_system.py（P168 长文件拆分，2026-09-19）
原位置：src/common/L5_1_system/whole_brain_system.py 行 856-923
"""
import threading


import logging
_logger = logging.getLogger(__name__)
class WholeBrainSystemSchedulersMixin:
    """后台调度 Mixin

    负责：
    - 记忆蒸馏后台调度
    - 日志提纯+健康检查后台调度
    """

    def _start_distillation_scheduler(self):
        """启动记忆蒸馏后台调度"""
        # [P561-循环解] getattr 防崩：memory_distiller 引擎尚未实现（当前仅配置
        # 加载器，无实例可装）——属性缺失时跳过蒸馏调度（本分支本就是 None 保护，
        # 只是此前直接访问未定义属性导致 _run_post_init 抛 AttributeError）。
        if getattr(self, "memory_distiller", None) is None:
            return
        self._distillation_thread = threading.Thread(
            target=self._distillation_loop, daemon=True,
            name="memory-distiller",
        )
        self._distillation_thread.start()
        self._logger.info("   🧪 记忆蒸馏后台调度已启动")

    def _distillation_loop(self):
        """记忆蒸馏后台循环"""
        import time as _time
        while getattr(self, '_distillation_running', True):
            try:
                _time.sleep(60)
                if self.memory_distiller and self.memory_distiller.should_run():
                    self.memory_distiller.run_now()
            except Exception:
                import traceback
                self._logger.debug('蒸馏循环异常: %s', traceback.format_exc()[-120:])

    def _stop_distillation(self):
        """停止记忆蒸馏调度"""
        self._distillation_running = False

    def _start_log_refinery_scheduler(self):
        """启动日志提纯调度"""
        try:
            from common.L4_0_engines.infra.logging.log_refinery import (
                get_log_refinery,
                get_log_health_checker
            )
            self.log_refinery = get_log_refinery()
            self.log_health_checker = get_log_health_checker()
            self._log_refinery_thread = threading.Thread(
                target=self._log_refinery_loop, daemon=True,
                name="log-refinery",
            )
            self._log_refinery_thread.start()
            self._logger.info("   📋 日志提纯+自检调度已启动")
        except Exception as e:
            self._logger.debug("日志提纯初始化跳过: %s", str(e)[:60])

    def _log_refinery_loop(self):
        """日志提纯后台循环"""
        import time as _time
        refinery_interval = 300  # 5分钟
        health_interval = 3600   # 1小时
        next_refinery = 0
        next_health = 0

        while getattr(self, '_log_refinery_running', True):
            try:
                now = _time.time()
                # 日志提纯
                if now >= next_refinery:
                    self.log_refinery.run_now()
                    next_refinery = now + refinery_interval
                # 健康检查
                if now >= next_health:
                    self.log_health_checker.run_self_check()
                    next_health = now + health_interval
                _time.sleep(60)
            except Exception:
                self._logger.debug('日志提纯循环异常')

    def _stop_log_refinery(self):
        """停止日志提纯调度"""
        self._log_refinery_running = False

    def _start_consumer_wiring_scan(self):
        """[P558] 启动后后台扫描装配断点（只告警不动手，不阻塞启动）

        读 consumer_wiring.scan_on_startup 开关（默认 true）；后台线程跑扫描 CLI，
        完成后读 wire_report.json 对断点做日志告警。自动修复不在此触发（保守，
        由 scripts/consumer_wiring_fix.py 显式执行）。
        """
        try:
            import json as _json
            import subprocess as _sp
            import threading as _th
            import time as _time
            import sys as _sys

            def _scan_once():
                try:
                    cfg_path = "configs/common/registries/consumer_wiring.yaml"
                    enabled = True
                    try:
                        import yaml as _yaml
                        _cfg = _yaml.safe_load(open(cfg_path, encoding="utf-8"))
                        enabled = _cfg.get("consumer_wiring", {}).get("scan_on_startup", True)
                    except Exception as e:
                        _logger.debug("_scan_once 操作失败: %s", e)
                    if not enabled:
                        return
                    _sp.run([_sys.executable, "scripts/consumer_wiring_scan.py"],
                            cwd=str(self._project_root if hasattr(self, "_project_root") else "."),
                            capture_output=True, timeout=600)
                    rep_path = "logs/output/wire_report.json"
                    if not __import__("os").path.exists(rep_path):
                        return
                    rep = _json.load(open(rep_path, encoding="utf-8"))
                    bad = rep.get("breakdown", {})
                    # [P558-加固] 旧报告字段类型不稳（实测出现 list 与 int 混算报错
                    # `'>' not supported between instances of 'list' and 'int'`）：
                    # 统一归一化——list/tuple 取长度，其余强转 int 兜底。
                    def _cnt(v):
                        if isinstance(v, (list, tuple, set)):
                            return len(v)
                        try:
                            return int(v or 0)
                        except (TypeError, ValueError):
                            return 0
                    total = (_cnt(bad.get("待接", 0)) + _cnt(bad.get("待删", 0))
                             + _cnt(bad.get("声明失真", 0)))
                    if total > 0:
                        self._logger.warning(
                            "[P558] 装配断点 %d 个（待接%d/待删%d/声明失真%d）→ 可跑 scripts/consumer_wiring_fix.py",
                            total, _cnt(bad.get("待接", 0)), _cnt(bad.get("待删", 0)),
                            _cnt(bad.get("声明失真", 0)))
                    else:
                        self._logger.info("[P558] 装配断点 0 个，消费接线健康")
                except Exception as e:
                    self._logger.debug("[P558] 断点扫描跳过: %s", str(e)[:60])

            _th.Thread(target=_scan_once, daemon=True, name="consumer-wiring-scan").start()
        except Exception as e:
            _logger.debug("_start_consumer_wiring_scan 操作失败: %s", e)
