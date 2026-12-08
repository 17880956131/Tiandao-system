# -*- coding: utf-8 -*-
r"""
系统主流程编排器 v3 — 内→外 启动链 (v8.4 unified-perception)

正确顺序 (从内到外):
  Phase 0: 记忆预加载    (最内层: .mem + KG + 状态 + knowledge.db)
  Phase 1: 权重清单扫描  (注册表 → 发现现有权重文件)
  Phase 2: 核心系统初始化 (TiandaoSystem 28阶段 从认知→感知)
  Phase 3: 权重热注入    (现有权重 → 活跃模型参数)
  Phase 4: 训练启动      (PhysicalDataTrainer + DualLine)
  Phase 5: Web 仪表盘    (stream_server)
  Phase 6: 权重监听      (watchdog → 新权重自动回注)
  Phase 7: 意识守护      (ConsciousnessDaemon 4管道)
  Phase 8: 视频光流体感知 (CNN→WorldModel→Consciousness 闭环, 替代截图)
  Phase ∞: 持续循环      (Ctrl+C 退出)

含义:
  先加载记忆(内部已有知识) → 再初始化核心(认知矩阵) → 再初始化外围(摄像头/YOLO)
  → 再注入权重(训练历史) → 再开始训练(产生新权重) → watchdog回注新权重
  → 启动意识守护 → 启动视频光流体感知闭环
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import logging
import json
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    _HAS_TORCH = False

from common.L1_0_definitions.constants.path_constants import config_get, resolve
from common.L1_0_definitions.types.orchestrator_types import OrchestratorReport
from common.L5_2_services.orchestrators.system_orchestrator_phases import SystemOrchestratorPhasesMixin
from common.L5_2_services.orchestrators.system_orchestrator_parallel_init_mixin import (
    SystemOrchestratorParallelInitMixin,
)
from common.L5_2_services.orchestrators.system_orchestrator_cognitive_async_mixin import (
    SystemOrchestratorCognitiveAsyncMixin,
)

logger = logging.getLogger("SystemOrchestrator")


class SystemOrchestrator(BaseModule, SystemOrchestratorParallelInitMixin,
                        SystemOrchestratorPhasesMixin,
                        SystemOrchestratorCognitiveAsyncMixin):
    r"""(P37 审计：项目共61个Orchestrator类。SystemOrchestrator是C4系统级编排的唯一权威入口。)
    主流程编排器 — 内→外 串联启动全链"""

    def __init__(self):
        self._system: Any = None
        self._device_manager: Any = None
        self._weight_watcher: Optional[threading.Thread] = None
        self._server_thread: Optional[threading.Thread] = None
        self._watch_running = False
        self._phases: List[OrchestratorReport] = []
        self._weight_injection_count = 0
        self._memory_report: Any = None
        self._trunk_pipeline: Any = None
        self._brain_ready = False
        self._consciousness_daemon: Any = None  # Phase7
        self._video_bridge: Any = None  # Phase8: 视频光流体感知管道
        self._brain_soul: Any = None  # whole_brain: BrainSoul (接口收口)
        self._model_bridge: Any = None  # [P142] 模型无关桥接（SystemModelBridge），优先使用
        self._brain_registry: Any = None  # whole_brain: CognitiveComponentRegistry
        # [P1038-D2] OffloadScheduler 装配/空态状态（幂等 ensure，异常隔离不阻断启动）
        self._offload_scheduler: Any = None
        self._offload_ensure_attempted: bool = False
        self._offload_init_error: Optional[str] = None
        self._offload_disabled_reason: Optional[str] = None
        self._cognitive_tick = 0
        # [P861] 心跳遥测 — 防"死因不可考"：tiandao.log 被新实例整体覆盖时，
        # 心跳文件独立保留。时间驱动（interval_sec 秒写一次）——不依赖 tick 频率
        # （循环体含 think 前向，tick 间隔可达数十秒；tick 驱动会导致心跳 >5 分钟
        # 一行，watchdog 双通道判定[P864]会误判）。
        _hb_cfg = config_get("orchestrator", "heartbeat") or {}
        self._heartbeat_enabled = bool(_hb_cfg.get("enabled", True))
        self._heartbeat_interval_sec = float(_hb_cfg.get("interval_sec", 10))
        self._last_heartbeat_ts = 0.0
        self._heartbeat_path = resolve("data/states/heartbeat.jsonl")
        # [P1023-P3] 调度循环运行态证据：run_forever 进入置 True/退出置 False，
        # 每轮循环更新 _last_tick_ts；runtime_status() 据此判定"真在调度"
        # （"注册了"≠"在调度"，见 system_registry.get_orchestrator_runtime_status）。
        self._forever_active = False
        self._forever_started_ts = 0.0
        self._last_tick_ts = 0.0
        try:
            _rs_cfg = config_get("orchestrator", "runtime_status") or {}
        except Exception:  # noqa: BLE001 — 配置缺失用默认阈值
            _rs_cfg = {}
        self._runtime_max_tick_age_s = float(_rs_cfg.get("max_tick_age_s", 180.0))
        self._init_cognitive_async_state()
        self.round_table: Any = None  # C4 圆桌协议
        # [P98] 自动价值循环驱动源运行态（懒加载，无配置依赖不阻塞初始化）
        self._vl_cfg: Optional[Dict[str, Any]] = None
        self._vl_hw_pool: Any = None
        self._vl_pool_t = 0.0
        self._vl_last_percept = 0.0
        self._vl_percept_stats = 0

    def initialize(self, enable_training: bool = True) -> List[OrchestratorReport]:
        phases: List[OrchestratorReport] = []

        # ── Phase -1: 路径健康检查（最先执行，失败即终止）──
        path_report = self._phase_path_health_check()
        phases.append(path_report)
        if path_report.status == "failed":
            logger.error("路径健康检查失败，终止启动")
            self._phases = phases
            return phases

        seq = self._load_phase_config()

        # [P502] GPU 组队并发调度 — 装配最前先开门（仓库管理员进场）
        # 时序优先级最高：先于所有装配 phase、先于 trainable 组件注册。
        # 初始化全局单例门控，后续任何 GPU 组件装配都经同一实例登记/排队，
        # 显存预算内组队、超限排队，禁止组件一次性全搬 GPU（防 OOM）。
        try:
            from common.L4_0_engines.hardware.gpu_cohort_scheduler import (
                get_compute_scheduler,
            )
            get_compute_scheduler()  # 读 compute_scheduler 配置，全设备(gpu/cpu/npu)池开门
        except Exception:  # noqa: BLE001 — 调度器初始化失败不阻塞装配
            logger.warning("[P502] 算力调度器初始化失败(降级不阻塞)", exc_info=True)

        # [P457] 读取异步并行初始化配置（P363 配置驱动；默认关闭=原串行行为）
        try:
            _par_cfg = config_get("orchestrator", "parallel_init") or {}
        except Exception:
            _par_cfg = {}
        _par_enabled = bool(_par_cfg.get("enabled", False))
        _par_workers = max(1, int(_par_cfg.get("max_workers", 4) or 4))
        _par_timeout = max(1.0, float(_par_cfg.get("phase_timeout", 300.0) or 300.0))
        _par_groups = _par_cfg.get("parallel_groups", []) if _par_enabled else []
        _group_map = self._parallel_phase_names(_par_groups, seq)
        _group_done: set = set()

        # [P145] 自动注册TrainableComponent组件到全局注册表
        self._register_trainable_components()

        for phase_name in seq:
            if phase_name == 'training_start' and not enable_training:
                continue

            # [P457] 命中并行组 → 整组并行执行一次，按 seq 顺序收集
            if phase_name in _group_map:
                if phase_name in _group_done:
                    continue  # 本组已由并行分支执行，跳过普通串行
                gi = _group_map[phase_name]
                grp = _par_groups[gi]
                run_names = [nm for nm in grp if nm in seq]
                _group_done.update(run_names)
                grp_reports = self._run_parallel_phase_group(
                    run_names, _par_workers, _par_timeout)
                _grp_by_name = dict(zip(run_names, grp_reports))
                for nm in run_names:
                    phases.append(_grp_by_name[nm])
                continue

            handler = getattr(self, f'_phase_{phase_name}', None)
            if handler is None:
                logger.warning("未知编排阶段: %s", phase_name)
                continue
            try:
                phases.append(handler())
            except Exception as e:
                logger.exception("编排阶段 [%s] 失败: %s", phase_name, e)
                phases.append(OrchestratorReport(
                    phase=phase_name, status=f"error: {str(e)[:60]}",
                    elapsed_s=0.0))

        # [P1038-D2] 启动段装配 OffloadScheduler（幂等、异常隔离）：
        # 状态路由不必再等首个 50-tick 水位块才读到确定空态/就绪态；
        # 构造只持有 registry/regions 引用，不加载模型权重（规则 W）。
        try:
            self._ensure_offload_scheduler()
        except Exception:  # noqa: BLE001 — 装配失败不阻断启动链
            logger.warning("[P1038-D2] 启动段 OffloadScheduler 装配失败(降级空态)",
                           exc_info=True)

        self._phases = phases
        return phases

    @staticmethod
    def _load_phase_config() -> List[str]:
        try:
            cfg = config_get("orchestrator", "phases")
            if cfg and isinstance(cfg, list):
                return [p["name"] for p in cfg if isinstance(p, dict) and p.get("enabled", True)]
        except Exception as e:
            logger.debug("_load_phase_config 操作失败: %s", e)
        return ['path_health_check', 'memory_preload', 'weight_scan', 'core_init', 'weight_inject',
                'training_start', 'stream_server', 'weight_watcher']

    # ── Phase -1: PATH HEALTH CHECK（最先执行，L1/L2 失败即终止）──

    def _phase_path_health_check(self) -> OrchestratorReport:
        t0 = time.time()
        details: Dict[str, Any] = {}
        try:
            from common.L2_0_tools.path.path_health_check import PathHealthChecker
            checker = PathHealthChecker()
            report = checker.check_all(level="L3")
            details = {
                "total": report.total,
                "passed": report.passed,
                "failed": report.failed,
                "duration_ms": round(report.duration_ms, 1),
                "failed_items": [r.name for r in report.failed_items(min_level="L3")],
            }
            # L1/L2 失败视为整个阶段失败
            failed_l1l2 = report.failed_items(min_level="L2")
            if failed_l1l2:
                status = "failed"
                details["critical_failures"] = [r.name for r in failed_l1l2]
                logger.error("路径健康检查 L1/L2 失败: %s",
                             [r.name for r in failed_l1l2])
            else:
                # [P494] 警告计数用 L3+ 失败（词表/嵌入已降 L4 仅信息，不计入警告）
                failed_l3 = report.failed_items(min_level="L3")
                status = "ok" if not failed_l3 else "partial"
                if failed_l3:
                    logger.warning("路径健康检查有 %d 项警告（L3+）", len(failed_l3))
        except Exception as e:
            details["error"] = str(e)[:200]
            status = "failed"
            logger.exception("路径健康检查异常: %s", e)

        elapsed = round(time.time() - t0, 3)
        logger.info("[Orchestrator] Phase-1 路径健康检查: %s (%d/%d 通过, %.3fs)",
                    status, details.get("passed", 0), details.get("total", 0), elapsed)
        return OrchestratorReport(
            phase="path_health_check", status=status, elapsed_s=elapsed,
            details=details,
        )

    # ── Phase 0: MEMORY PRELOAD (最内层) ──

    def _phase_memory_preload(self) -> OrchestratorReport:
        t0 = time.time()
        details: Dict[str, Any] = {}
        try:
            from common.L4_0_engines.cognitive.memory.preloader import MemoryPreloader
            preloader = MemoryPreloader()
            report = preloader.preload()
            self._memory_report = report
            details = {
                "memories": report.memory_count,
                "avg_energy": report.memory_avg_energy,
                "kg_nodes": report.kg_nodes,
                "kg_edges": report.kg_edges,
                "state_tick": report.state_tick,
                "state_restored": report.state_restored,
                "knowledge_rows": report.knowledge_db_rows,
                "errors": len(report.errors),
            }
            # 推入遥测
            try:
                from common.L2_0_tools.training.telemetry import get_telemetry
                get_telemetry().update_memory(
                    report.memory_count, report.kg_nodes, report.state_tick)
            except Exception as e:
                logger.debug("_phase_memory_preload 操作失败: %s", e)
            status = "ok" if not report.errors else "partial"
        except Exception as e:
            details["error"] = str(e)[:200]
            status = "failed"

        elapsed = round(time.time() - t0, 2)
        logger.info("[Orchestrator] Phase0 记忆预加载: %s (%d记忆, %.1fs)",
                    status, details.get("memories", 0), elapsed)
        return OrchestratorReport(
            phase="memory_preload", status=status, elapsed_s=elapsed,
            details=details,
        )

    # ── Phase 1: 权重清单扫描 (不注入) ──

    def _phase_weight_scan(self) -> OrchestratorReport:
        t0 = time.time()
        details: Dict[str, Any] = {"found": 0, "skipped": 0}
        try:
            from common.L2_0_tools.modeling.weights.auto_loader.loader import WeightAutoLoader
            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
            wr = WeightRegistry()
            wr.load()
            root = wr._config.get("global", {}).get("weights_root", str(config_get('paths', 'weights_dir', default='data/weights')))
            # 只扫描不注入
            loader = WeightAutoLoader(None)
            report = loader.scan_and_load(wr._expand_path(root))
            details["loaded"] = getattr(report, "loaded_count", 0)
            details["skipped"] = getattr(report, "skipped_count", getattr(report, "skipped", 0))
            details["total"] = getattr(report, "total_files", getattr(report, "total", 0))
            details["unmatched"] = len(getattr(report, "unmatched_files", []))
        except Exception as e:
            details["error"] = str(e)[:100]

        self._weight_scan_report = details.copy()
        elapsed = round(time.time() - t0, 2)
        logger.info("[Orchestrator] Phase1 权重扫描: %d 发现 (%.1fs)",
                    details.get("loaded", 0), elapsed)
        return OrchestratorReport(
            phase="weight_scan", status="ok", elapsed_s=elapsed,
            details=details,
        )

    # ── Phase 3: 权重热注入 (核心已就绪) ──

    def _discover_weight_targets(self) -> list:
        """从 tiandao_system.json bridges 段 + module_integration 动态发现权重注入目标
        
        替代原来的硬编码 target_attrs 列表。
        """
        import json
        from pathlib import Path as _Path

        targets = []
        try:
            cfg_path = _Path(__file__).resolve().parents[5] / "configs" / "tiandao_system.json"
            if cfg_path.exists():
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                bridges = cfg.get("bridges", {})
                components = cfg.get("components", {})
                
                for bridge_name, bridge in bridges.items():
                    if not bridge.get("enabled", True):
                        continue
                    target = bridge.get("target", "")
                    if not target:
                        continue
                    parts = target.split(".", 1)
                    if len(parts) == 2:
                        tier_name, comp_name = parts
                        tier_cfg = components.get(tier_name, {})
                        comp_cfg = tier_cfg.get(comp_name, {})
                        if comp_cfg.get("enabled", True):
                            targets.append((comp_name, None))
        except Exception as e:
            logger.debug("_discover_weight_targets 操作失败: %s", e)

        return targets

    def _phase_weight_inject(self) -> OrchestratorReport:
        t0 = time.time()
        details: Dict[str, Any] = {"injected": 0, "targets": []}
        if self._system is None:
            return OrchestratorReport(
                phase="weight_inject", status="skipped",
                elapsed_s=0, details={"reason": "no system"},
            )

        if getattr(self, '_weight_scan_report', {}).get("loaded", 1) == 0:
            return OrchestratorReport(
                phase="weight_inject", status="skipped",
                elapsed_s=0, details={"reason": "Phase1 found no weights"},
            )

        weight_dir = str(resolve('data_weights_dir', 'data/weights')) + '/current'
        if not os.path.isdir(weight_dir):
            # [P407] 如果 data/weights/current 不存在，就从 data/models/gguf/ 加载第三方模型！
            gguf_dir = str(resolve('data_dir', 'data')) + '/models/gguf'
            if os.path.isdir(gguf_dir):
                logger.info("[Orchestrator] Phase3: 从第三方模型目录加载: %s", gguf_dir)
                # [2026-10-04] 实现原 TODO：GGUFWeightLoader 尽力加载第三方 gguf 种子权重。
                # 复用 GGUFWeightLoader（P189 异构架构尽力加载，逐键形状匹配，不崩溃）；
                # 不重复实现种子叠加（assembler 的 seed_layer_loading_mixin 已处理
                # pretrained.yaml 种子，此处是编排层对 data/models/gguf 的回退加载）。
                injected = 0
                targets = self._discover_weight_targets() or [
                    ("complete_trainer", "model"),
                    ("enhanced_attn", None),
                    ("reflection_engine", None),
                    ("cognitive_system", None),
                ]
                gguf_files = sorted(
                    os.path.join(gguf_dir, f) for f in os.listdir(gguf_dir)
                    if f.endswith(".gguf"))
                gguf_log = []
                for gguf_path in gguf_files:
                    try:
                        from common.L4_1_models.transformer.gguf_weight_loader import GGUFWeightLoader
                        for attr_name, sub_attr in targets:
                            model = getattr(self._system, attr_name, None)
                            if sub_attr and model is not None:
                                model = getattr(model, sub_attr, None)
                            if model is None:
                                continue
                            stats = GGUFWeightLoader(gguf_path).load_to_model(
                                model, strict=False, freeze_loaded=True)
                            n = stats.get("loaded_tensors", 0)
                            if n > 0:
                                injected += n
                                gguf_log.append({"file": os.path.basename(gguf_path),
                                                 "tensors": n, "target": attr_name})
                    except Exception as e:  # noqa: BLE001 — L8 单个文件失败跳过
                        logger.warning("[Orchestrator] Phase3 gguf 加载失败 %s: %s",
                                       os.path.basename(gguf_path), e)
                details = {"injected": injected, "targets": [t[0] for t in targets],
                           "gguf_files": len(gguf_files), "gguf_loaded": gguf_log}
                status = "ok" if injected else ("skipped" if not gguf_files else "partial")
                return OrchestratorReport(phase="weight_inject", status=status,
                                          elapsed_s=time.time() - t0, details=details)
            else:
                return OrchestratorReport(
                    phase="weight_inject", status="skipped",
                    elapsed_s=0, details={"reason": f"dir missing: {weight_dir}"}
                )

        try:
            from common.L2_0_tools.modeling.weights.auto_loader.loader import WeightAutoLoader
            # 从 tiandao_system.json 的 bridges 段动态发现权重注入目标
            target_attrs = self._discover_weight_targets()
            if not target_attrs:
                target_attrs = [
                    ("complete_trainer", "model"),
                    ("enhanced_attn", None),
                    ("reflection_engine", None),
                    ("cognitive_system", None),
                ]
            for attr_name, sub_attr in target_attrs:
                model = getattr(self._system, attr_name, None)
                if model is None:
                    continue
                if sub_attr:
                    model = getattr(model, sub_attr, None)
                if model is None:
                    continue
                try:
                    loader = WeightAutoLoader(model, weight_dir=weight_dir)
                    report = loader.scan_and_load(weight_dir)
                    if report.loaded_count > 0:
                        details["injected"] += report.loaded_count
                        details["targets"].append(attr_name)
                        logger.info("[Orchestrator] 权重注入 %s: %d参数",
                                    attr_name, report.loaded_count)
                except Exception as e:
                    logger.debug("_phase_weight_inject 操作失败: %s", e)
        except Exception as e:
            details["errors"] = [str(e)[:100]]

        self._weight_injection_count += details["injected"]
        elapsed = round(time.time() - t0, 2)
        logger.info("[Orchestrator] Phase3 权重注入: %d参数 %d目标 (%.1fs)",
                    details["injected"], len(details.get("targets", [])), elapsed)
        return OrchestratorReport(
            phase="weight_inject", status="ok", elapsed_s=elapsed,
            details=details,
        )

    # ── Phase 5: Web 仪表盘/SSE 服务 ──

    def _phase_stream_server(self) -> OrchestratorReport:
        t0 = time.time()
        details: Dict[str, Any] = {"host": "0.0.0.0", "port": 7860}
        try:
            import socket
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.3)
                if sock.connect_ex(("127.0.0.1", 7860)) == 0:
                    details["reason"] = "port already active"
                    return OrchestratorReport(
                        phase="stream_server", status="ok",
                        elapsed_s=round(time.time() - t0, 2), details=details,
                    )

            def _run_server():
                try:
                    # [P405] 启动 dashboard.py，不是 stream.py！dashboard.py 有完整的网页端！
                    from common.L5_2_services.api.stream.server.dashboard import app
                    # [Phase 10-修复] 注册 /api/brain/think 路由（此前从未调用）
                    from common.L5_2_services.api.servers.brain import register_brain_routes
                    register_brain_routes(app)
                    # [P1037] 对外标准服务接口（OpenAI 兼容入站端点）——挂载到同一 app，
                    # 不新建 Flask 实例/监听端口（P145 + 规则O/P484）。幂等守卫见模块内。
                    from common.L5_2_services.api.servers.openai_compat import (
                        register_openai_compat_routes,
                    )
                    register_openai_compat_routes(app)
                    _start_time = time.time()
                    app.run(
                        host="0.0.0.0", port=config_get('server', 'port', default=7860), threaded=True,
                        debug=False, use_reloader=False,
                    )
                except Exception as exc:
                    logger.error("[Orchestrator] Web服务启动失败: %s", str(exc)[:120])

            self._server_thread = threading.Thread(
                target=_run_server, daemon=True, name="stream-server")
            self._server_thread.start()
            # [P1038-S33] 装配完成后后台预热知识向量库（守护线程、幂等、开关走
            # 配置）；ping 只读就绪态，不在请求线程内同步等待索引装配。异常自吞
            # 不阻断 Web 服务。
            try:
                from common.L4_0_engines.knowledge.vector_store import (
                    prewarm_knowledge_vector_store)
                prewarm_knowledge_vector_store()
            except Exception as _prewarm_e:  # noqa: BLE001 — L8 预热失败不阻断
                logger.debug("[P1038-S33] 向量库预热触发跳过: %s",
                             str(_prewarm_e)[:120])
            details["url"] = "http://localhost:7860/training_dashboard.html"
            status = "ok"
        except Exception as e:
            details["error"] = str(e)[:200]
            status = "partial"

        elapsed = round(time.time() - t0, 2)
        logger.info("[Orchestrator] Phase5 Web服务: %s %s (%.1fs)",
                    status, details.get("url", details.get("reason", "")), elapsed)
        return OrchestratorReport(
            phase="stream_server", status=status, elapsed_s=elapsed,
            details=details,
        )

    # ── Phase 6: 权重监听 ──

    def _phase_weight_watcher(self) -> OrchestratorReport:
        if self._system is None:
            logger.warning("[Orchestrator] Phase6 跳过: 核心系统未就绪")
            return OrchestratorReport(
                phase="weight_watcher", status="skipped",
                elapsed_s=0, details={"reason": "no system"},
            )
        self._watch_running = True

        def _watch_loop():
            seen: Dict[str, float] = {}
            watch_dir = str(resolve('data_weights_dir', 'data/weights')) + '/current'
            while self._watch_running:
                try:
                    if not os.path.isdir(watch_dir):
                        time.sleep(10)
                        continue
                    for fname in os.listdir(watch_dir):
                        fpath = os.path.join(watch_dir, fname)
                        if not (fname.endswith(".npy") or fname.endswith(".pth")):
                            continue
                        mtime = os.path.getmtime(fpath)
                        if fname not in seen:
                            seen[fname] = mtime
                            self._inject_new_weight(fpath)
                            continue
                        if mtime > seen[fname]:
                            seen[fname] = mtime
                            self._inject_new_weight(fpath)
                except Exception:
                    import traceback
                    logger.debug("[Orchestrator] 权重监听异常: %s",
                                traceback.format_exc()[-120:])
                time.sleep(15)

        self._weight_watcher = threading.Thread(
            target=_watch_loop, daemon=True, name="weight-watcher")
        self._weight_watcher.start()

        logger.info("[Orchestrator] Phase5 权重监听已启动 (poll=15s)")
        return OrchestratorReport(
            phase="weight_watcher", status="ok", elapsed_s=0.01,
            details={"watch_dir": str(resolve('data_weights_dir', 'data/weights')) + '/current', "interval_s": 15},
        )

    # ── Phase 7: 统一意识守护进程 (v6.5) ──
    #  8合1管道: L0-L5意识/觉醒叙事/概念增长/自我修正
    #  所有管道共享一个Hilbert空间, 后台线程独立频率运行

    def _phase_consciousness(self) -> OrchestratorReport:
        t0 = time.time()
        try:
            from common.L4_0_engines.cognitive.consciousness import create_consciousness_component
            self._consciousness_daemon = create_consciousness_component("consciousness_daemon")
            if self._consciousness_daemon.build():
                # [P1035 §13] 管道引擎注入：concept_growth 周期阶段接线。
                # build() 成功后、start_background() 之前注入，确保 concept-growth 线程
                # 起来即见 self._pipeline。失败仅 warning，不影响 status 判定。
                try:
                    from common.L4_0_engines.pipelines.unified_pipeline_engine import (
                        UnifiedPipelineEngine,
                    )
                    _engine = UnifiedPipelineEngine()
                    _engine.set_hook(
                        "stage_handler:concept_growth",
                        self._consciousness_daemon._stage_concept_growth,
                    )
                    # [P1035 §14] 第二条周期阶段：self_correction（0.5Hz，T4）。
                    # 同范式：绑定 daemon 绑定方法，H 经 self.H 直达，不注入引擎。
                    _engine.set_hook(
                        "stage_handler:self_correction",
                        self._consciousness_daemon._stage_self_correction,
                    )
                    # [P1035 §15] 第三条周期阶段：awakening（0.5Hz，T2 觉醒叙事+自省）。
                    # 同范式：绑定 daemon 绑定方法，H 经 self.H 直达，不注入引擎。
                    _engine.set_hook(
                        "stage_handler:awakening",
                        self._consciousness_daemon._stage_awakening,
                    )
                    # [P1035 §18] 第四条周期阶段：consciousness_pipeline（2Hz，T1 六层）。
                    # stage_group=consciousness → 独立锁组；实测六层单 tick
                    # avg 37.96ms / p95 103.17ms / max 550.14ms，若与三条 2s 弱泵共锁
                    # 会持续污染其时序。handler 绑定 daemon 绑定方法，H 经 self.H 直达。
                    _engine.set_hook(
                        "stage_handler:consciousness_pipeline",
                        self._consciousness_daemon._stage_consciousness_pipeline,
                    )
                    self._consciousness_daemon.set_pipeline_engine(_engine)
                    _interval = 10.0
                    for _s in getattr(_engine, "_periodic_stages", []):
                        if isinstance(_s, dict) and _s.get("stage") == "concept_growth":
                            _interval = float(_s.get("interval_s", 10.0))
                    logger.info(
                        "[Orchestrator] Phase7 管道引擎注入: periodic=concept_growth interval=%.1fs",
                        _interval,
                    )
                    _sc_interval = 2.0
                    for _s in getattr(_engine, "_periodic_stages", []):
                        if isinstance(_s, dict) and _s.get("stage") == "self_correction":
                            _sc_interval = float(_s.get("interval_s", 2.0))
                    logger.info(
                        "[Orchestrator] Phase7 管道引擎注入: periodic=self_correction interval=%.1fs",
                        _sc_interval,
                    )
                    _aw_interval = 2.0
                    for _s in getattr(_engine, "_periodic_stages", []):
                        if isinstance(_s, dict) and _s.get("stage") == "awakening":
                            _aw_interval = float(_s.get("interval_s", 2.0))
                    logger.info(
                        "[Orchestrator] Phase7 管道引擎注入: periodic=awakening interval=%.1fs",
                        _aw_interval,
                    )
                except Exception as _e:
                    logger.warning("[Orchestrator] Phase7 管道引擎注入失败(回退本地循环): %s", _e)
                self._consciousness_daemon.start_background()
                status = "ok"
                # [P494] 暴露意识矩阵 _consciousness 给 camera_eye 等感知注入
                # （原无 _consciousness 属性，camera_eye 查 orch._consciousness=None→感知无法注入意识）
                self._consciousness = getattr(self._consciousness_daemon, 'H', None)
                # L8 降级：概念 Hub 脚本缺失时 hub=None（daemon.build 内部优雅降级），
                # details 构造不得访问 None._concepts（P98 遗留根因：build 成功但此处抛异常）
                hub = getattr(self._consciousness_daemon, "hub", None)
                details = {
                    "pipelines": 4,
                    "hilbert_dim": self._consciousness_daemon.H.dim,
                    "concepts": len(hub._concepts) if hub is not None else 0,
                    "self_p": getattr(
                        getattr(self._consciousness_daemon, "metrics", None),
                        "self_p", 0.0),
                }
            else:
                status = "failed"
                details = {"reason": "build_failed"}
        except Exception as e:
            status = "failed"
            details = {"error": str(e)[:200]}

        elapsed = round(time.time() - t0, 2)
        logger.info("[Orchestrator] Phase7 意识守护: %s (4管道, %.1fs)",
                    status, elapsed)
        return OrchestratorReport(
            phase="consciousness", status=status, elapsed_s=elapsed,
            details=details,
        )

    def _inject_new_weight(self, filepath: str) -> None:
        try:
            arr = np.load(filepath)
            fname = os.path.basename(filepath)
            targets: List[tuple] = []
            if any(w in fname.lower() for w in ("transformer", "four_head", "complete")):
                targets.append(("complete_trainer", "model"))
            if any(w in fname.lower() for w in ("cognitive", "matrix", "consciousness")):
                targets.append(("cognitive_system", None))
            if "attention" in fname.lower():
                targets.append(("enhanced_attn", None))
            if "snn" in fname.lower() or "spiking" in fname.lower():
                targets.append(("spiking_rnn", None))
                targets.append(("spiking_cnn", None))

            for attr_name, sub_attr in targets:
                model = getattr(self._system, attr_name, None)
                if model is None:
                    continue
                if sub_attr:
                    model = getattr(model, sub_attr, None)
                if model is None:
                    continue

                try:
                    import torch
                    tensor = torch.from_numpy(arr).float()
                    for name, param in model.named_parameters():
                        if param.shape == tensor.shape and param.dtype == tensor.dtype:
                            with torch.no_grad():
                                param.data.copy_(tensor)
                            logger.info("[Orchestrator] WATCHDOG注入 %s.%s ← %s",
                                        attr_name, name, os.path.basename(filepath))
                            self._weight_injection_count += 1
                            break
                except ImportError as e:
                    logger.debug("_inject_new_weight 操作失败: %s", e)
                except Exception as e:
                    logger.debug("_inject_new_weight 操作失败: %s", e)
        except Exception as e:
            logger.debug("[Orchestrator] 权重注入失败 %s: %s",
                        os.path.basename(filepath), str(e)[:80])

    # ── 公开接口 ──

    def get_report(self) -> Dict[str, Any]:
        mem = {}
        if self._memory_report:
            mem = {
                "memories_loaded": self._memory_report.memory_count,
                "kg_nodes": self._memory_report.kg_nodes,
                "state_restored": self._memory_report.state_restored,
            }
        return {
            "phases": [
                {"phase": p.phase, "status": p.status, "elapsed_s": p.elapsed_s}
                for p in self._phases
            ],
            "injections": self._weight_injection_count,
            "system_ready": self._system is not None,
            "memory": mem,
        }

    def shutdown(self):
        self._watch_running = False
        if self._video_bridge:
            try:
                self._video_bridge.stop()
            except Exception as e:
                logger.debug("shutdown 操作失败: %s", e)
        if self._consciousness_daemon:
            self._consciousness_daemon.stop()
        if self._weight_watcher:
            self._weight_watcher.join(timeout=3)
        if self._system:
            try:
                self._system.shutdown()
            except Exception as e:
                logger.debug("shutdown 操作失败: %s", e)
        logger.info("[Orchestrator] 已关闭")

    # ── [P98] 自动价值循环：真实感知注入（run_forever 从"空转"到"有输入"） ──
    # 用户指令（2026-08-12）：修"系统空转不产生价值"。核心=魂前向 think 不再喂空 {}，
    # 改喂硬件池真实感知（音频/视频/触觉）。L8：感知全不可用 → 回退空 {} 不 crash。
    # [P80-R3] 感知帧仅作附加模态，不替代主任务文本源。

    def _load_value_loop_config(self) -> Dict[str, Any]:
        """读取 autonomous_value_loop.yaml（配置驱动，缺失 → 缺省）"""
        try:
            import yaml
            p = None
            try:
                from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                p = _get_cfg("autonomous_value_loop", required=False)
            except Exception:  # noqa: BLE001 — 路由不可用 → 回退旧路径（L8）
                p = None
            if not p:
                p = os.path.join(os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.dirname(
                        os.path.dirname(os.path.abspath(__file__)))))),
                    "configs", "autonomous_value_loop.yaml")
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                return (data.get("autonomous_value_loop", {}) or {})
        except Exception as e:
            logger.warning("[P98] 驱动源配置加载失败(用缺省): %s", e)
        return {}

    def _get_value_loop_cfg(self) -> Dict[str, Any]:
        if getattr(self, "_vl_cfg", None) is None:
            self._vl_cfg = self._load_value_loop_config()
        return self._vl_cfg

    def _collect_real_perception(self) -> Dict[str, Any]:
        """从硬件池采集真实感知（音频/视频/触觉）→ 打包 perception 喂魂前向。

        L8：硬件池不可用 / 无帧 / 采集失败 → 回退空感知（fallback_to_empty），不 crash。
        节流：perception_interval_s 内返回空（避免每 tick 采集开销）；
        真实帧带 _percept_source=physical；无真实帧且允许 mock 时标注 _simulated（L10）。
        """
        try:
            cfg = self._get_value_loop_cfg()
            if not cfg.get("enabled", False):
                return {}
            now = time.time()
            last = getattr(self, "_vl_last_percept", 0.0)
            interval = float(cfg.get("perception_interval_s", 3.0))
            if now - last < interval:
                return {}
            self._vl_last_percept = now

            # 硬件池懒加载 + 周期刷新（首次/失败后重试）
            pool = getattr(self, "_vl_hw_pool", None)
            if pool is None or (now - getattr(self, "_vl_pool_t", 0.0)
                                > float(cfg.get("hw_pool_refresh_s", 30.0))):
                try:
                    from common.L4_0_engines.hardware.unified.hardware.pool import (
                        get_unified_hardware_pool)
                    pool = get_unified_hardware_pool()
                except Exception as e:
                    logger.warning("[P98] 硬件池不可用(降级): %s", str(e)[:80])
                    pool = None
                self._vl_hw_pool = pool
                self._vl_pool_t = now
            if pool is None:
                return self._vl_empty(cfg)

            sp = getattr(pool, "_pool", None)
            percept: Dict[str, Any] = {}
            try:
                audio = sp.get_latest(str(cfg.get("audio_topic", "audio/raw")))
                if audio is not None and getattr(audio, "data", None) is not None:
                    percept["audio"] = audio.data
            except Exception as e:
                logger.debug("_collect_real_perception 操作失败: %s", e)
            try:
                vis = sp.get_latest(str(cfg.get("vision_topic", "camera/rgb_bgr")))
                if vis is not None and getattr(vis, "data", None) is not None:
                    percept["vision"] = vis.data
            except Exception as e:
                logger.debug("_collect_real_perception 操作失败: %s", e)
            try:
                touch = sp.get_latest(str(cfg.get("touch_topic", "touch/coord")))
                if touch is not None and getattr(touch, "data", None) is not None:
                    percept["touch"] = touch.data
            except Exception as e:
                logger.debug("_collect_real_perception 操作失败: %s", e)

            if percept:
                percept["_percept_source"] = "physical"
                self._vl_percept_stats = getattr(self, "_vl_percept_stats", 0) + 1
                return percept
            return self._vl_empty(cfg)
        except Exception as e:  # noqa: BLE001 — L8 感知失败不 crash
            logger.debug("[P98] 感知采集降级: %s", str(e)[:80])
            return self._vl_empty(self._get_value_loop_cfg())

    def _vl_empty(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        if cfg.get("fallback_to_empty", True):
            return {}
        return {"_percept_source": "mock", "_simulated": True}

    def _vl_sediment(self, tick: int, result: Optional[Dict[str, Any]]) -> None:
        """周期落盘感知摘要（L8：写盘失败不 crash）"""
        try:
            cfg = self._get_value_loop_cfg()
            if not cfg.get("sediment_log", False):
                return
            st = self._vl_percept_stats if hasattr(self, "_vl_percept_stats") else 0
            entry = {
                "tick": tick,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "percept_stats": st,
                "has_audio": bool(result and result.get("audio") is not None),
                "has_vision": bool(result and result.get("vision") is not None),
                "has_touch": bool(result and result.get("touch") is not None),
                "source": (result or {}).get("_percept_source", "empty"),
            }
            os.makedirs(os.path.join(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.abspath(__file__)))))), "data", "states"),
                exist_ok=True)
            import json as _json
            p = os.path.join(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.abspath(__file__)))))), "data", "states",
                "autonomous_value_loop.json")
            hist = []
            if os.path.exists(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        hist = _json.load(f).get("history", [])
                except Exception:
                    hist = []
            hist.append(entry)
            hist = hist[-200:]
            with open(p, "w", encoding="utf-8") as f:
                _json.dump({"history": hist}, f, ensure_ascii=False, indent=1)
        except Exception as e:
            logger.debug("_vl_sediment 操作失败: %s", e)

    def _vl_voice_drive(self, think_result: Optional[Dict[str, Any]]) -> None:
        """[P98-P2 S4/S5] 周期发声播放：think 生成文本 → 物理播放（TTS→自听→STT 闭环）

        文本来源：think 结果 concept_text（模型真实输出，非硬编码）。
        播放：AcousticLoopback.speak(play=True)（Piper 优先，P97 已接线）。
        自听：speak 已记录自声，下一感知 loopback 注入 audio + self_voice_text；
             配置 voice_self_listen 时把自声文本标注回流（配对数据，L10）。
        L8：播放失败/无文本/节流 → 跳过不 crash。
        """
        try:
            cfg = self._get_value_loop_cfg()
            if not cfg.get("voice_play_enabled", False):
                return
            if not isinstance(think_result, dict) or not think_result:
                return
            text = str(think_result.get("concept_text") or "").strip()
            if not text:
                return
            now = time.time()
            last = getattr(self, "_vl_last_voice", 0.0)
            interval = float(cfg.get("voice_interval_s", 60.0))
            if now - last < interval:
                return
            self._vl_last_voice = now
            try:
                from common.L4_0_engines.cognitive.acoustic_loopback import (
                    AcousticLoopback)
                ac = AcousticLoopback.get_instance()
                res = ac.speak(text, play=True)
                if res.get("ok"):
                    self._vl_voice_stats = getattr(self, "_vl_voice_stats", 0) + 1
                    if cfg.get("voice_self_listen", True):
                        # 自听回流：把自声文本沉淀为配对数据（TTS→STT，L10 标注）
                        self._vl_self_listen(text)
            except Exception as e:  # noqa: BLE001 — L8 播放失败不 crash
                logger.debug("[P98] 发声播放降级: %s", str(e)[:80])
        except Exception as e:
            logger.debug("_vl_voice_drive 操作失败: %s", e)

    def _vl_self_listen(self, text: str) -> None:
        """自听配对数据落盘（TTS 合成文本 → 自听文本，供 STT 反向训练；L10 标注）"""
        try:
            import json as _json
            d = os.path.join(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(
                    os.path.abspath(__file__)))))), "data", "states")
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, "self_listen_pairs.jsonl")
            entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "text": text, "_source": "self_listen"}
            with open(p, "a", encoding="utf-8") as f:
                f.write(_json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.debug("_vl_self_listen 操作失败: %s", e)

    def runtime_status(self) -> Dict[str, Any]:
        r"""[P1023-P3] 统一调度器真实运行态快照（供 registry/HTTP 状态层只读消费）。

        "真在调度"三证必须同时成立（规则Q：不把"注册了"或"训练引擎可达"冒充在跑）：
          ① run_forever 循环标志 _forever_active=True（进入循环体才置位，退出/finally 复位）
          ② _cognitive_tick > 0（至少完整跑过一轮循环体，含 sleep/tick 递增）
          ③ 距最近一次 tick ≤ max_tick_age_s（默认 180s——循环体含 think 前向，
             实测 tick 间隔可达 10s+；过严误判、过松则不防僵死）
        心跳文件龄仅作旁证，不参与 running 判定（时间驱动写入，可能滞后于 tick）。
        """
        now = time.time()
        tick = int(getattr(self, "_cognitive_tick", 0) or 0)
        active = bool(getattr(self, "_forever_active", False))
        started = float(getattr(self, "_forever_started_ts", 0.0) or 0.0)
        last_tick_ts = float(getattr(self, "_last_tick_ts", 0.0) or 0.0)
        tick_age = round(now - last_tick_ts, 3) if last_tick_ts > 0 else None
        max_age = float(getattr(self, "_runtime_max_tick_age_s", 180.0) or 180.0)
        hb_age = None
        try:
            if self._heartbeat_path and os.path.exists(self._heartbeat_path):
                hb_age = round(now - os.path.getmtime(self._heartbeat_path), 3)
        except Exception as e:
            logger.debug("runtime_status 操作失败: %s", e)
        running = bool(active and tick > 0 and tick_age is not None and tick_age <= max_age)
        if running:
            evidence = (f"run_forever alive pid={os.getpid()} tick={tick} "
                        f"tick_age={tick_age}s heartbeat_age={hb_age}s")
        else:
            evidence = (f"not_scheduling active={active} tick={tick} "
                        f"tick_age={tick_age}s max_tick_age={max_age}s")
        return {
            "running": running,
            "source": "in_process",
            "type": type(self).__name__,
            "pid": os.getpid(),
            "tick": tick,
            "last_tick_age_s": tick_age,
            "heartbeat_age_s": hb_age,
            "forever_active": active,
            "uptime_s": round(now - started, 3) if started > 0 else None,
            "max_tick_age_s": max_age,
            # [P1023-P3-fix] 认知异步运行态（think 在 worker 线程，调度循环不被卡）
            **self.cognitive_async_status(),
            "evidence": evidence,
            "error": None,
        }

    def run_forever(self):
        # [P1023-P3] 统一调度器"真调度"起点：置运行态证据 + registry 幂等自注册兜底。
        # 装配期 scripts/start.py::_bootstrap_orchestrator 已 set_orchestrator(orch)；
        # 这里再校验一次，防"任何入口起 run_forever 但装配期未 set"导致状态层永远
        # 看不到调度器（P1023 的教训：注册断链时状态层只能拿训练引擎兜底）。
        self._forever_active = True
        self._forever_started_ts = time.time()
        self._last_tick_ts = 0.0
        try:
            from common.L3_0_base.base.module.system_registry import (
                get_orchestrator as _reg_get_orch,
                set_orchestrator as _reg_set_orch,
            )
            if _reg_get_orch() is not self:
                _reg_set_orch(self)
                logger.warning(
                    "[P1023-P3] 调度器 registry 自注册兜底：装配期未 set，run_forever 已补登记")
            _reg_now = _reg_get_orch()
            logger.info(
                "[P1023-P3] 统一调度器调度循环启动: type=%s pid=%d registry=%s tick=0",
                type(self).__name__, os.getpid(),
                type(_reg_now).__name__ if _reg_now is not None else None)
        except Exception:  # noqa: BLE001 — L8：自检失败不阻塞循环
            logger.warning("[P1023-P3] 调度器 registry 自注册自检失败(不阻塞循环)",
                           exc_info=True)
        logger.info("[Orchestrator] 持续运行中 (Ctrl+C 退出)")
        last_status = 0
        last_perception_feed = 0.0
        try:
            while True:
                time.sleep(1)

                # [P861] 心跳遥测落盘：时间驱动（每 interval_sec 秒写一行 ts/pid/tick/WS/
                # 可用内存到 data/states/heartbeat.jsonl）——独立于 tiandao.log 防覆盖，
                # 崩溃后死因可溯（watchdog[P864] 依赖此实时性做双通道僵死判定）。
                if self._heartbeat_enabled and (time.time() - self._last_heartbeat_ts) >= self._heartbeat_interval_sec:
                    try:
                        import psutil as _hb_psutil

                        _hb_rec = {
                            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "pid": os.getpid(),
                            "tick": self._cognitive_tick,
                            "ws_mb": round(_hb_psutil.Process().memory_info().rss / (1024 ** 2), 1),
                            "avail_gb": round(_hb_psutil.virtual_memory().available / (1024 ** 3), 2),
                        }
                        with open(self._heartbeat_path, "a", encoding="utf-8") as _hb_f:
                            _hb_f.write(json.dumps(_hb_rec, ensure_ascii=False) + "\n")
                        self._last_heartbeat_ts = time.time()
                    except Exception as e:
                        logger.debug("run_forever 操作失败: %s", e)  # 心跳失败不阻断主循环

                # [P484-3] 推理热路径低频内存保护（run_forever 是内存爬升真实热路径——
                # 每秒 tick + 每 3 tick 一次 think 前向生成张量；此前挂在
                # PipelineEngine.daemon_tick 上但该入口全库无调用方=死代码，
                # 此处才是爬升发生的循环）。每 50 tick（~50 秒）查系统可用内存，
                # <2.5GB 立即 empty_cache+gc：gc.collect 管不了 torch C 侧 allocator
                # 池（必须 empty_cache），且爬升在推理侧、P484 训练步尾回收跑不到。
                if self._cognitive_tick % 50 == 0:
                    try:
                        import ctypes
                        import gc
                        import sys as _sys

                        if _sys.platform == "win32":

                            class _MS(ctypes.Structure):
                                _fields_ = [
                                    ("dwLength", ctypes.c_ulong),
                                    ("dwMemoryLoad", ctypes.c_ulong),
                                    ("ullTotalPhys", ctypes.c_ulonglong),
                                    ("ullAvailPhys", ctypes.c_ulonglong),
                                    ("ullTotalPageFile", ctypes.c_ulonglong),
                                    ("ullAvailPageFile", ctypes.c_ulonglong),
                                    ("ullTotalVirtual", ctypes.c_ulonglong),
                                    ("ullAvailVirtual", ctypes.c_ulonglong),
                                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                                ]

                            _ms = _MS()
                            _ms.dwLength = ctypes.sizeof(_MS)
                            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(_ms)):
                                _avail_gb = _ms.ullAvailPhys / (1024 ** 3)
                                # [P777] 磁盘 Offload 调度器：恒调（每 %50 tick 一轮）；
                                # 内部按自身 watermark_gb=8.0 判水位主动换出冷组件——
                                # 独立于下方 2.5GB 门控（原实现嵌在门控内层，8GB 水位被
                                # 2.5GB 硬编码遮蔽永不生效，P777 二档观察实证；empty_cache
                                # 管不了已占参数内存，换出才是根本解）。异常隔离不阻塞认知环。
                                try:
                                    self._offload_scheduler_tick(_avail_gb)
                                except Exception as e:
                                    logger.debug("run_forever 操作失败: %s", e)
                                if _avail_gb < 2.5:
                                    try:
                                        from common.L4_0_engines.hardware.compute_abstraction import (
                                            get_backend_api,
                                        )
                                        get_backend_api("xpu").empty_cache()
                                    except Exception as e:
                                        logger.debug("run_forever 操作失败: %s", e)
                                    try:
                                        if _HAS_TORCH:
                                            torch.cuda.empty_cache()
                                    except Exception as e:
                                        logger.debug("run_forever 操作失败: %s", e)
                                    gc.collect()
                                    logger.warning(
                                        "SystemOrchestrator 推理热路径: 系统可用内存 %.1fGB < 2.5GB "
                                        "→ 低频回收 (empty_cache+gc)",
                                        _avail_gb,
                                    )
                    except Exception as e:
                        logger.debug("run_forever 操作失败: %s", e)

                # ── whole_brain 认知前向传播（每3 tick一次；[P1023-P3-fix] 异步不阻塞调度） ──
                # 旧实现同步调用 think（531M 参数 CPU 前向，实测单次 >400s）→ 调度循环停摆
                # （tick 卡死 → tick_age>180s → orchestrator_ready=false）。现在调度循环只
                # 负责派发；think 在单 worker 线程跑，结果在下方 drain 里走既有消费链。
                self._cognitive_tick += 1
                self._last_tick_ts = time.time()  # [P1023-P3] tick 龄证据（runtime_status 消费）
                # [P1035 §24] 派发周期由配置驱动（cognitive_async.dispatch_every），0=停止周期派发。
                # 原硬编码 `% 3` 已移除；0 时不进本分支，也不会落到下方同步长跑路径。
                _cog_every = int(getattr(self, "_cognitive_dispatch_every", 3))
                if ((self._model_bridge or self._brain_soul) and _cog_every > 0
                        and (self._cognitive_tick % _cog_every == 0)):
                    try:
                        # [P98] 真实感知注入：空 {} → 硬件池音频/视频/触觉（L8 降级空）
                        percept = self._collect_real_perception()
                        if self._cognitive_async_enabled:
                            self._dispatch_cognitive_async(percept, self._cognitive_tick)
                        else:
                            # 回滚路径：同步旧行为（think 长跑会阻塞 tick，仅调试/对比用）
                            result = self._run_think_once(percept)
                            if result:
                                logger.debug("[认知] tick=%d active=%d",
                                             self._cognitive_tick,
                                             self._brain_soul.assembler._count_active())
                            # [P98-P2 S4/S5] 周期发声播放（think 生成文本 → TTS → 自听闭环）
                            self._vl_voice_drive(result)
                            self._vl_sediment(self._cognitive_tick, percept)
                    except Exception as e:
                        logger.debug("run_forever 操作失败: %s", e)

                # [P1023-P3-fix] 每 tick drain 异步认知结果 → 既有消费链（发声/沉淀），不丢
                if self._cognitive_async_enabled:
                    try:
                        self._drain_cognitive_results()
                    except Exception as e:
                        logger.debug("run_forever 操作失败: %s", e)

                # v7.0: 每秒将视频感知向量注入意识守护进程
                current_time = time.time()
                if (current_time - last_perception_feed >= 1.0 and
                        self._consciousness_daemon and
                        self._video_bridge and
                        self._video_bridge.is_running):
                    try:
                        sensory = self._video_bridge.get_sensory_vector()
                        if sensory is not None and np.any(sensory):
                            self._consciousness_daemon.feed_perception(sensory)
                        last_perception_feed = current_time

                        # v7.1: 推送屏幕帧到前端虚拟屏
                        try:
                            frame = self._video_bridge.get_latest_frame()
                            if frame is not None and frame.size > 0:
                                import base64, io
                                from PIL import Image
                                h, w = frame.shape[:2]
                                scale = min(640 / w, 480 / h, 1.0)
                                if scale < 1.0:
                                    nw, nh = int(w * scale), int(h * scale)
                                    img = Image.fromarray(frame[..., ::-1]).resize((nw, nh))
                                else:
                                    img = Image.fromarray(frame[..., ::-1])
                                buf = io.BytesIO()
                                img.save(buf, format='JPEG', quality=60)
                                frame_b64 = base64.b64encode(buf.getvalue()).decode()
                                try:
                                    from common.L5_2_services.api.servers.stream import push_perception_frame
                                    if push_perception_frame:
                                        vid_st = self._video_bridge.get_status()
                                        push_perception_frame(frame_b64, vid_st.get('frame_count', 0))
                                except Exception as e:
                                    logger.debug("run_forever 操作失败: %s", e)
                        except Exception as e:
                            logger.debug("run_forever 操作失败: %s", e)
                    except Exception as e:
                        logger.debug("run_forever 操作失败: %s", e)

                if self._consciousness_daemon and time.time() - last_status > 30:
                    try:
                        st = self._consciousness_daemon.get_status()
                        vid_info = ""
                        if self._video_bridge and self._video_bridge.is_running:
                            try:
                                vid_st = self._video_bridge.get_status()
                                vid_info = (
                                    f" | 视频感知: {vid_st.get('frame_count', 0)}帧 "
                                    f"encoder={'✓' if vid_st.get('encoder_ready') else '✗'}"
                                )
                            except Exception as e:
                                logger.debug("run_forever 操作失败: %s", e)
                        logger.info(
                            "[意识] T%d | self=%.3f coh=%.1f ent=%.3f concepts=%d feed=%d | %s%s",
                            st.get("tick", 0), st.get("self_p", 0.0), st.get("coherence", 0.0),
                            st.get("entropy", 0.0), st.get("n_concepts", 0),
                            st.get("perception_feed_count", 0),
                            st.get("narrative", "")[:40], vid_info,
                        )
                        last_status = time.time()
                    except Exception as e:
                        logger.debug("[Orchestrator] 状态获取异常: %s", e)
        except KeyboardInterrupt:
            logger.info("[Orchestrator] 收到退出信号")
            self.shutdown()
        finally:
            # [P1023-P3] 循环退出即撤销"在调度"证据（异常/中断都不留假 running）
            self._forever_active = False

    def _ensure_offload_scheduler(self) -> Any:
        """[P1038-D2] 幂等构造 OffloadScheduler（复用既有单例，不另造一套）。

        构造只持有 registry/regions_getter 引用，不加载模型权重（规则 W）；
        构造异常隔离记录到 `_offload_init_error`，不向上抛、不阻断启动/认知环。
        已尝试过（无论成败）不重复构造、不重复磁盘扫描重试。
        """
        if self._offload_scheduler is not None:
            return self._offload_scheduler
        if self._offload_ensure_attempted:
            return None
        self._offload_ensure_attempted = True
        try:
            from common.L4_0_engines.system.offload_scheduler import (
                OffloadScheduler,
            )
            self._offload_scheduler = OffloadScheduler(
                registry=self._brain_registry,
                regions_getter=lambda: getattr(
                    getattr(self._brain_soul, "assembler", None),
                    "_regions", None),
            )
            if not self._offload_scheduler.enabled:
                self._offload_disabled_reason = (
                    "scheduler disabled (config offload_scheduler.enabled=false "
                    "or WeightSharder 不可用降级)")
        except Exception as e:  # noqa: BLE001 — 构造失败降级空态
            self._offload_scheduler = None
            self._offload_init_error = f"{type(e).__name__}: {e}"
            logger.warning("[P1038-D2] OffloadScheduler 构造失败(空态降级): %r", e)
        return self._offload_scheduler

    def _offload_scheduler_tick(self, avail_gb: float) -> None:
        """[P777/P990] 水位联动（经 UnifiedLifecycleManager 编排）。

        挂载自 run_forever P484-3 水位块。构造统一走 `_ensure_offload_scheduler`
        （启动段已装配则直接复用）；再包装为 UnifiedLifecycleManager，tick 经管理器
        转发；管理器构造失败或 disabled 时回退直接调 offloader.tick（零回归旧路径）。
        """
        try:
            s = self._ensure_offload_scheduler()
            if s is None:
                return
            # [P990] 经生命周期管理器编排（失败回退旧路径）
            if not getattr(self, "_lifecycle_mgr", None):
                try:
                    from common.L4_0_engines.system.lifecycle_manager import (
                        UnifiedLifecycleManager,
                    )
                    self._lifecycle_mgr = UnifiedLifecycleManager(
                        registry=self._brain_registry,
                        offloader=s,
                        regions_getter=lambda: getattr(
                            getattr(self._brain_soul, "assembler", None),
                            "_regions", None),
                    )
                except Exception:
                    self._lifecycle_mgr = None
            if getattr(self, "_lifecycle_mgr", None) is not None:
                self._lifecycle_mgr.tick(
                    avail_mb=avail_gb * 1024.0, tick=self._cognitive_tick)
            else:
                s.tick(avail_mb=avail_gb * 1024.0, tick=self._cognitive_tick)
        except Exception as e:
            logger.debug("_offload_scheduler_tick 操作失败: %s", e)

    def get_offload_scheduler(self):
        """[P777] 只读访问 OffloadScheduler 实例（HTTP 管理接口用）。

        未装配时返回 None；三态披露请用 `get_offload_status_view()`。"""
        return getattr(self, "_offload_scheduler", None)

    def get_offload_status_view(self) -> Dict[str, Any]:
        """[P1038-D2] 供 HTTP 状态路由读取的三态视图（不抛异常）。

        phase 口径（对齐 ping vs_phase building/ready）：
          ready       调度器已构造且 enabled=True
          disabled    已构造但 enabled=False（配置关闭 / sharder 不可用降级）
          unavailable 构造抛异常（目录缺失/权限/依赖失败等内部故障的空态，仍 200 披露）
          building    编排器已存在但调度器尚未装配（启动窗口；ensure 未尝试或依赖未就绪）
        """
        s = self._ensure_offload_scheduler()
        if self._offload_init_error:
            return {"phase": "unavailable", "ready": False, "enabled": False,
                    "reason": self._offload_init_error, "scheduler": None}
        if s is not None:
            if getattr(s, "enabled", False):
                return {"phase": "ready", "ready": True, "enabled": True,
                        "reason": None, "scheduler": s}
            return {"phase": "disabled", "ready": False, "enabled": False,
                    "reason": self._offload_disabled_reason or "scheduler disabled",
                    "scheduler": s}
        return {"phase": "building", "ready": False, "enabled": False,
                "reason": "offload_scheduler not assembled yet", "scheduler": None}

    def get_lifecycle_manager(self):
        """[P990] 只读访问 UnifiedLifecycleManager 实例（HTTP 管理接口用）。"""
        return getattr(self, "_lifecycle_mgr", None)

    @property
    def system(self):
        return self._system

    @property
    def trunk(self):
        return self._trunk_pipeline

    def infer(self, sensory_input: Any, text_tokens: Any = None) -> Dict[str, Any]:
        if not self._brain_ready or self._trunk_pipeline is None:
            return {"error": "brain_not_ready", "ready": False}
        try:
            import torch
            pipe = self._trunk_pipeline
            branch_outs, fused = pipe._forward_branches(sensory_input, text_tokens)
            if torch.is_tensor(fused):
                fused_np = fused.detach().cpu().numpy()
            elif isinstance(fused, dict):
                fused_np = {k: v.detach().cpu().numpy() if torch.is_tensor(v) else v
                            for k, v in fused.items()}
            else:
                fused_np = fused
            return {
                "ready": True,
                "fused_shape": str(fused_np.shape) if hasattr(fused_np, 'shape') else str(type(fused_np)),
                "branches": list(pipe._branches.keys()),
                "model_params": sum(p.numel() for pg in pipe._optimizer.param_groups
                                   for p in pg["params"]) if pipe._optimizer else 0,
            }
        except Exception as e:
            return {"error": str(e)[:200], "ready": self._brain_ready}


    def _register_trainable_components(self):
        """[P148] 自动注册所有TrainableComponent组件到全局注册表

        从CognitiveComponentRegistry自动发现所有可训练组件，
        动态添加TrainableComponent接口，自动注册到ComponentRegistry。
        零硬编码：组件列表完全来自cognitive_matrix_assembly.yaml配置。
        """
        try:
            from common.L4_0_engines.training.auto_trainable_adapter import auto_register_all_trainable
            # [P721] 修复：max_instances=80 截断候选 [:80] 随机丢弃尾部可训练组件——
            # R10 探针决定性证据：253 候选截断后仅 21 成功，全量实例化 82 成功（后 173 里有 61 个可训练被丢弃）。
            # 改 300 覆盖 enabled 候选全量（253）；成功组件数与正常轮 78 同量级（内存可控，P594 存根过滤仍生效）。
            registered = auto_register_all_trainable(max_instances=300)
            if registered:
                logger.info('[P148] 自动注册TrainableComponent: %d个组件 (%s...)',
                            len(registered), ', '.join(registered[:5]))
        except Exception as e:
            logger.warning('[P148] 自动注册可训练组件失败: %s', e)
    @property
    def brain_ready(self) -> bool:
        return self._brain_ready


def run_system(enable_training: bool = True) -> SystemOrchestrator:
    orch = SystemOrchestrator()
    orch.initialize(enable_training=enable_training)
    return orch


__all__ = [
    "SystemOrchestrator", "OrchestratorReport", "run_system",
]

def get_system_orchestrator():
    """[P1023-P3] 读取统一调度器单例（原实现 `return None` = 死存根）。

    单例真源 = `common.L3_0_base.base.module.system_registry`（start.py 装配期
    set_orchestrator 写入；run_forever 启动时再做一次幂等自注册兜底）。
    返回 None 仅表示当前进程未装配调度器，不是"本函数不实现"。
    """
    try:
        from common.L3_0_base.base.module.system_registry import get_orchestrator
        return get_orchestrator()
    except Exception:  # noqa: BLE001 — L8：导入失败降级 None
        return None

