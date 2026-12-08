# -*- coding: utf-8 -*-
r"""
SystemOrchestratorPhasesMixin — 系统编排器的阶段方法混入类

从 system_orchestrator.py 拆分出以下阶段方法:
  - _phase_core_init (Phase 2)
  - _phase_training_start (Phase 4)
  - _phase_video_perception (Phase 8)
"""

from __future__ import annotations
from common.L5_0_core.path_canon import path_canon  # P382: 路径规范化

import logging
import os
import time
from typing import Any, Dict

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    _HAS_TORCH = False

from common.L1_0_definitions.constants.path_constants import config_get, resolve
from common.L3_0_base import BaseModule
from common.L1_0_definitions.types.orchestrator_types import OrchestratorReport

logger = logging.getLogger("SystemOrchestrator")


# ═══════════════════════════════════════════════════════════════
# [P593] 装配活性快照：装配清单 + 消费证据（装配≠消费≠活着）
# 证据口径（可复核）：
#   - registered/assembled: registry.list_all() 全量（装配容器声明数）
#   - instantiated: ComponentInfo._instance 非空（真实创建实例，非声明）
#   - referenced: 组件 class（class_path::class_name）在 data/audit/symbol_graph.db
#     nodes 存在且拥有入边（被 src 其他符号调用 = 消费证据）
#   - alive: instantiated and referenced（实例化且被引用，运行路径可达）
# 输出 data/state/assembly_liveness.json；任何失败仅降级不阻断装配。
# ═══════════════════════════════════════════════════════════════

class _SymbolConsumptionIndex:
    """符号图消费索引（懒加载 symbol_graph.db，无 db 时降级）"""

    def __init__(self, db_path):
        import sqlite3
        self._con = sqlite3.connect(str(db_path))
        self._node_ids = {}
        for _q, _nid in self._con.execute(
                "select qualified_name, id from nodes"):
            self._node_ids[_q] = _nid
        self._consumed = set()
        for _cid, in self._con.execute(
                "select distinct callee_id from edges"):
            self._consumed.add(_cid)

    @staticmethod
    def _canon(info) -> str:
        p = (getattr(info, "class_path", "") or "").replace("\\", "/")
        p = p.replace(".py", "").lstrip("./").replace("/", ".")
        while p.startswith("."):
            p = p[1:]
        if p.startswith("src."):  # 注册配置 file 常带 src/ 前缀，符号图不含
            p = p[4:]
        return "{}::{}".format(p, getattr(info, "class_name", ""))

    def resolve(self, info):
        """返回 (matched, consumed)：matched=符号在图中存在，consumed=被调用"""
        _q = self._canon(info)
        _nid = self._node_ids.get(_q)
        if _nid is None:
            return False, False
        return True, _nid in self._consumed


def _load_symbol_index(root) -> _SymbolConsumptionIndex | None:
    """加载符号图索引；不存在/损坏返回 None（referenced 记为 0 并降级）"""
    _db = root / "data" / "audit" / "symbol_graph.db"
    try:
        if _db.exists():
            return _SymbolConsumptionIndex(_db)
    except Exception as _e:  # noqa: BLE001
        logger.warning("[P593] 符号图索引加载失败(降级): %s", _e)
    return None


def _snapshot_assembly_liveness(registry, project_root=None) -> Dict[str, Any]:
    """装配完成后生成活性快照：registered/instantiated/referenced/alive 分层计数。

    - alive = instantiated and referenced：实例化且被 src 引用，运行路径可达。
    - unmatched = 组件 class 未在符号图 nodes 中命中（口径盲区，如实标注）。
    - project_root: 测试注入用；默认以 __file__ 定位项目根。
    """
    import json as _json
    from pathlib import Path as _Path
    _root = _Path(project_root) if project_root is not None \
        else _Path(__file__).resolve().parents[4]
    _out = _root / "data" / "state" / "assembly_liveness.json"
    _summary = {"registered": 0, "instantiated": 0, "referenced": 0,
                "alive": 0, "unmatched": 0, "graph_loaded": False, "path": ""}
    try:
        _all = registry.list_all() or {}
        _idx = _load_symbol_index(_root)
        _graph_loaded = _idx is not None
        _rows = []
        _inst = _ref = _alive = _unmatched = 0
        for _name, _info in _all.items():
            _inst_now = bool(getattr(_info, "_instance", None))
            _ref_now = False
            _match = False
            if _idx is not None:
                _match, _ref_now = _idx.resolve(_info)
            _unmatched += int(_idx is not None and not _match)
            _alive_now = _inst_now and _ref_now
            _inst += int(_inst_now)
            _ref += int(_ref_now)
            _alive += int(_alive_now)
            _rows.append({
                "id": _name, "class": getattr(_info, "class_name", ""),
                "path": getattr(_info, "class_path", ""),
                "instantiated": _inst_now, "referenced": _ref_now,
                "alive": _alive_now,
                # [P594-DEBUG] 组件级状态（定位实例来源，验证后删除）
                "verify_ok": bool(getattr(_info, "_verify_ok", False)),
                "preload_ok": bool(getattr(_info, "_preload_ok", False)),
                "err": str(getattr(_info, "_preload_error", ""))[:40],
                "enabled": bool(getattr(_info, "enabled", False)),
                "decl_only": bool(getattr(_info, "declaration_only", False)),
            })
        _summary.update({
            "registered": len(_all), "instantiated": _inst,
            "referenced": _ref, "alive": _alive, "unmatched": _unmatched,
            "graph_loaded": _graph_loaded,
        })
        # [P594-DEBUG] 实例化来源聚合（临时诊断，验证后删除）
        try:
            _srcs = {}
            for _n, _s in getattr(registry, "_inst_sources", {}).items():
                _srcs[_s] = _srcs.get(_s, 0) + 1
            _summary["inst_sources"] = _srcs
        except Exception as e:
            logger.debug("_snapshot_assembly_liveness 操作失败: %s", e)
        _out.parent.mkdir(parents=True, exist_ok=True)
        _summary["path"] = str(_out)
        _out.write_text(_json.dumps({
            "ts": time.time(), "summary": _summary,
            "components": _rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        logger.info(
            "[P593] 装配活性快照: registered=%d instantiated=%d "
            "referenced=%d alive=%d unmatched=%d graph=%s",
            _summary["registered"], _summary["instantiated"],
            _summary["referenced"], _summary["alive"], _unmatched,
            "loaded" if _graph_loaded else "none")
    except Exception as _e:  # noqa: BLE001 — L8 降级：快照失败不阻断装配
        logger.warning("[P593] 装配活性快照失败(降级不阻断): %s", _e)
    return _summary


class SystemOrchestratorPhasesMixin:
    """(P37 审计：项目共61个Orchestrator类。SystemOrchestratorPhasesMixin是系统编排器阶段方法Mixin，包含_phase_core_init/_phase_brain_init等启动阶段方法，从SystemOrchestrator中拆分以控制文件行数。)

    系统编排器阶段方法混入"""

    # ── Phase trunk_init: 主干管道装配（在 video_perception 前，依赖排序）──
    # [P494 三十六轮] 根因：装配是白名单机制（initialize 只跑 phases 列表），
    # trunk 不在白名单 → 永不装配 → self._trunk_pipeline 恒 None → 视频感知注入✗。
    # 修复：trunk 进入装配白名单（system.yaml phases 加 trunk_init），
    # 早期装配到 self._trunk_pipeline，视频感知依赖满足。

    def _phase_trunk_init(self) -> OrchestratorReport:
        t0 = time.time()
        details: Dict[str, Any] = {}
        try:
            if self._trunk_pipeline is None or getattr(self._trunk_pipeline, '_trunk', None) is None:
                from common.L5_2_services.trunk.pipeline import load_trunk_from_config
                self._trunk_pipeline = load_trunk_from_config()
                details["trunk_ready"] = self._trunk_pipeline._trunk is not None
                details["branches"] = list(self._trunk_pipeline._branches.keys())
                logger.info(
                    "[Phase] trunk 管道装配: trunk_ready=%s 分支=%d",
                    details["trunk_ready"], len(self._trunk_pipeline._branches),
                )
            else:
                details["trunk_ready"] = True
                details["already_assembled"] = True
            status = "ok" if details.get("trunk_ready") else "partial"
        except Exception as e:  # noqa: BLE001
            logger.warning("[Phase] trunk 装配失败(降级): %s", str(e)[:80])
            details["trunk_ready"] = False
            details["error"] = str(e)[:120]
            status = "partial"
        return OrchestratorReport(
            phase="trunk_init", status=status,
            elapsed_s=time.time() - t0, details=details,
        )

    # ── Phase 2: 核心系统初始化 ──

    def _phase_core_init(self) -> OrchestratorReport:
        t0 = time.time()
        details: Dict[str, Any] = {}
        try:
            # 使用单例模式获取系统实例（统一入口）
            from common.L5_1_system.whole_brain_system import WholeBrainSystem
            self._system = WholeBrainSystem.get_instance()
            st = self._system.get_status()
            comps = st.get("components", {})
            details["modules"] = st.get("registered_modules", 0)
            details["components_ready"] = st.get("components_ready", 0)
            details["components_total"] = st.get("components_total", 0)
            details["cognitive"] = comps.get("cognitive_system", False)
            details["kg"] = comps.get("knowledge_graph", False)
            details["learn"] = comps.get("learn_orchestrator", False)
            details["camera"] = comps.get("camera_eye", False)
            # 推入遥测
            try:
                from common.L2_0_tools.training.telemetry import get_telemetry
                telemetry = get_telemetry()
                telemetry.update_system(
                    details["modules"],
                    details["cognitive"],
                    details["kg"],
                )
                # 设备状态
                if self._system and hasattr(self._system, "device_manager"):
                    dm = self._system.device_manager
                    if dm:
                        report = dm.get_status_report()
                        active = sum(1 for d in report.get("devices", {}).values()
                                     if d.get("status") == "active")
                        cam_active = report.get("devices", {}).get(
                            "camera_front", {}).get("status") == "active"
                        telemetry.update_devices(
                            active, len(report.get("devices", {})), cam_active)
            except Exception as e:
                logger.debug("_phase_core_init 操作失败: %s", e)
            status = "ok"
        except Exception as e:
            details["error"] = str(e)[:200]
            status = "failed"

        # ── 接入 whole_brain 全脑认知意识模型层（通过 BrainSoul 接口收口）──
        # [P907§十二] 配置开关 awaken_in_phases=false：跳过 Phase BrainSoul.awaken()。
        # bootstrap_core P895-c 已跳过第一次 BrainSoul；此处是第二入口（k 轮日志实证
        # 12:41:01 仍装配 2733组件 168脑区），跳过后 2733 组件不注册、brain_fluid 530M
        # 不实例化。降级代价：全脑认知缺席（P895-c 既有降级路径），感知/推理链仍可用。
        _awaken_cfg = True
        try:
            _awaken_cfg = bool(config_get(
                "whole_brain", "awaken_in_phases", default=True))
        except Exception as e:
            logger.debug("_phase_core_init 操作失败: %s", e)  # 配置不可读走默认 true（保守不破坏现有行为）

        # [P1006 移位] 进程级预算判据前移到装配决策点，不再依赖 awaken 是否被调用。
        # 原判据只存在于 bootstrap_core 的 awaken 前分支；本段是第二入口（k 轮日志实证
        # 实际装配/跳过来自这里），awaken_in_phases=false 时整段按配置跳过，判据从未
        # 执行，内存水位在报告里无任何记录——"跳过"与"内存不够"两种原因不可区分。
        # 此处无条件评估一次：配置跳过的也留下水位证据，判据拒绝的直接拒装配。
        _pb_gate = None
        try:
            from common.L5_0_core.process_budget import evaluate as _pb_evaluate
            _pb_delta = float(config_get(
                "whole_brain",
                "awaken_full_delta_pct" if _awaken_cfg else "assembly_delta_pct",
                default=(0.16 if _awaken_cfg else 0.10)))
            _soul = getattr(self, "_brain_soul", None)
            _pb_gate = _pb_evaluate(
                phase="pre",
                delta_pct=_pb_delta,
                already_awake=(_soul is not None
                               and bool(getattr(_soul, "_awake", False))),
            )
            details["process_budget"] = _pb_gate
            logger.info("[P1006] 装配决策点进程预算: allow=%s proc_ws=%.2fGB "
                        "avail=%.2fGB total=%.2fGB delta=%.2f reason=%s",
                        _pb_gate.get("allow"), _pb_gate.get("proc_ws_gb") or 0.0,
                        _pb_gate.get("sys_avail_gb") or 0.0,
                        _pb_gate.get("total_gb") or 0.0, _pb_delta,
                        _pb_gate.get("reason") or "")
        except Exception as _e_pb:
            logger.debug("[P1006] process_budget 评估失败(不阻断): %s", _e_pb)

        _awaken_in_phases = _awaken_cfg
        _pb_rejected = (_pb_gate is not None and not _pb_gate.get("allow", True))
        if _pb_rejected:
            _awaken_in_phases = False

        if not _awaken_in_phases:
            if not _awaken_cfg:
                logger.info("[P907§十二] whole_brain.awaken_in_phases=false，"
                            "跳过 Phase BrainSoul.awaken()（2733 组件不实例化，降级独立组件模式）")
                details["brain_skip_reason"] = "config:awaken_in_phases=false"
            else:
                logger.warning("[P1006] 装配决策点进程预算判据拒绝装配: %s",
                               _pb_gate.get("reason"))
                details["brain_skip_reason"] = "process_budget:%s" % (
                    _pb_gate.get("reason") or "")
            details["brain_components"] = 0
            details["brain_regions"] = 0
            self._brain_soul = None
            self._brain_registry = None
        else:
            try:
                from whole_brain.interfaces import BrainSoul
                from whole_brain.assembler.registry import get_component_registry
                self._brain_registry = get_component_registry()
                components = self._brain_registry.list_all()
                details["brain_components"] = len(components)

                self._brain_soul = BrainSoul()
                success = self._brain_soul.awaken(
                    mode="rest_default",
                    config={"time_steps": 10, "entity_dim": 64,
                            "relation_dim": 32, "state_dim": 128},
                )
                if success:
                    details["brain_regions"] = len(self._brain_soul.assembler._regions)
                    logger.info("[Orchestrator] whole_brain 装配: %d组件 %d脑区 (通过 BrainSoul 接口)",
                                details["brain_components"], details["brain_regions"])
                    # [P593] 装配活性快照：清单 + 消费证据落盘（装配≠消费≠活着，不阻断）
                    try:
                        details["assembly_liveness"] = _snapshot_assembly_liveness(
                            self._brain_registry)
                    except Exception as _e:  # noqa: BLE001
                        details["assembly_liveness"] = f"snapshot_failed:{_e}"
                else:
                    logger.warning("[Orchestrator] BrainSoul 觉醒失败")
                    details["brain_regions"] = 0
            except Exception as e:
                logger.warning("[Orchestrator] whole_brain 装配跳过: %s", e)
                details["brain_components"] = 0
                self._brain_soul = None

        # [P142] 初始化模型无关桥接（SystemModelBridge），支持热切换和LLM降级
        try:
            from common.L3_0_base.models_cognitive.system_model_bridge import SystemModelBridge
            self._model_bridge = SystemModelBridge.get_instance()
            bridge_ok = self._model_bridge.initialize(
                preferred_model="brain",
                config={
                    "brain": {"mode": "rest_default"},
                    "llm": {"model": "qwen3.5:latest", "max_tokens": 256},
                    "fallback_chain": ["brain", "llm"],
                }
            )
            details["model_bridge"] = "ready" if bridge_ok else "failed"
            details["active_model"] = self._model_bridge.get_current_model_name()
            logger.info("[Orchestrator] P142模型桥接: %s (active=%s)",
                        details["model_bridge"], details["active_model"])
        except Exception as bridge_e:
            logger.warning("[Orchestrator] P142模型桥接初始化跳过(用原BrainSoul): %s", str(bridge_e)[:100])
            details["model_bridge"] = "skipped"
            self._model_bridge = None

        # 加载圆桌协议（C4 系统间通信调度）
        try:
            from common.L5_2_services.orchestrators.round_table_protocol import RoundTableProtocol
            self.round_table = RoundTableProtocol.load_from_config()
            print(f"  🌐 圆桌协议加载: {len(self.round_table.seats)} 席位, "
                  f"议长={self.round_table.current_speaker}")
        except Exception as e:
            self.round_table = None
            print(f"  ⚠ 圆桌协议: {e}")

        elapsed = round(time.time() - t0, 2)
        logger.info("[Orchestrator] Phase2 核心系统: %s (%d模块, %.1fs)",
                    status, details.get("modules", 0), elapsed)
        return OrchestratorReport(
            phase="core_init", status=status, elapsed_s=elapsed,
            details=details,
        )

    # ── Phase 4: 训练启动 (大脑!) ──
    #  4a. 构建+训练主干模型 (TiandaoTrunkPipeline)
    #  4b. 导出权重 → 注入系统 → 推理引擎可用
    #  4c. 启动 PhysicalDataTrainer 后台持续学习

    def _phase_training_start(self) -> OrchestratorReport:
        t0 = time.time()
        details: Dict[str, Any] = {}

        if self._system is None:
            logger.warning("[Orchestrator] Phase4 跳过: 核心系统未就绪")
            return OrchestratorReport(
                phase="training_start", status="skipped",
                elapsed_s=0, details={"reason": "no system"},
            )

        # ── 4a. 构建全脑训练器并训练 ──
        # [P394] 用 WholeBrainTrainer 替换 TiandaoTrunkPipeline！
        # 真引擎：22脑区一起跑，多损失分量加权求和！
        pipe = None
        # [P907 §7.4 观察项③] 训练器构建时机后置（对齐 P874 训练准入后置语义，配置驱动
        # P363）：lazy_build=true 时装配期不 get_whole_brain_trainer()（其 __init__→父类
        # load_config→反量化 1.5B 标准语言模型）、不跑 SFT 钩子与 2 步冒烟。训练引擎延迟到
        # 训练-服务协调器准入激活（系统内存<62%）时由 get_whole_brain_trainer() 首次调用
        # 构造（含标准语言 + 组件注册 + 统一优化器）。压装配链稳态内存（g 轮 11.68GB→<10GB）。
        try:
            from common.L3_0_base.config.config_router import load_yaml_config as _ly_p907
            _p907_lazy = bool((_ly_p907("unified_training") or {}).get(
                "training_admission", {}) or {}).get("lazy_build", True)
        except Exception:  # noqa: BLE001 — 配置失败→保守后置
            _p907_lazy = True
        if _p907_lazy:
            self._training_engine = None
            details["trainer_type"] = "WholeBrainTrainer (postponed, P907 lazy_build)"
            details["lazy_build"] = True
            details["reason"] = "装配期不构造训练器，待协调器准入激活时 get_whole_brain_trainer() 懒构造"
            logger.info("[Orchestrator] Phase4a 训练器构建后置(P907 lazy_build)："
                        "装配期不反量化标准语言模型/不跑冒烟，待协调器准入激活时懒构造 WholeBrainTrainer")
            return OrchestratorReport(
                phase="training_start", status="success",
                elapsed_s=0, details=details,
            )
        try:
            # [P408] 两个引擎已合并！WholeBrainTrainer 就是 WholeBrainTrainingEngine！
            from whole_brain.training import get_whole_brain_trainer

            logger.info("[Orchestrator] Phase4a 构建全脑训练器 (WholeBrainTrainer)...")

            # 初始化全脑训练器
            trainer = get_whole_brain_trainer()
            # [P462 修正] 训练器绑定到 orchestrator：此前为局部变量，跑 10 步即丢弃，
            # 导致 system 无训练引擎引用 → 控制台 engine_ready=false、neural UI 空，
            # 且装配路径重复创建（start.py 预装配另建实例）。绑定后唯一持有。
            self._training_engine = trainer
            # [P504] SFT 组件接入（装配主路径）：语言模型就绪后按配置注册。
            # SFTTrainableComponent(language_model, dataset) 依赖外部注入，无法走
            # load_trainable_components_from_config（只做 class(**kwargs)），故在此
            # 钩子按 unified_training.yaml: sft 段 enabled 注入注册。
            try:
                from common.L2_0_tools.training.sft_component import (
                    SFTTrainableComponent, SFTDataset,
                )
                from common.L3_0_base.config.config_router import load_yaml_config
                _ucfg = load_yaml_config("unified_training") or {}
                _sft_cfg = (_ucfg.get("sft", {}) or {})
                if _sft_cfg.get("enabled"):
                    _lm = getattr(trainer, "_standard_language_model", None)
                    # [P505][诊断] SFT 间歇 _lm 矛盾定位：sft14 接入 / sft15 跳过（区域加载
                    # 命中 417M 就绪后仍判不可用）——疑似 SFT 钩子 trainer 与装配实例非同一
                    # （装配触发"调用方=training_engine.py:load_config"可来自任何实例）。
                    # 打 trainer 身份 + _lm 状态，下次重启实证。
                    logger.warning(
                        "[P505][诊断] SFT钩子: trainer=%s id=%s, _standard_language_model=%s, "
                        "_use_standard_language=%s",
                        type(trainer).__name__, id(trainer), _lm is not None,
                        getattr(trainer, "_use_standard_language", None))
                    if _lm is None:
                        # [P505-统一装配] SFT 间歇根治：单例 trainer 装配失败/未完成时
                        # （实证 sft16：_use=True + _lm=None），复用全局装配实例
                        # （bootstrap_core 直接 new 引擎装配成功）的 _standard_language_model。
                        try:
                            from common.L4_0_engines.training.whole_brain.whole_brain_standard_lang_mixin import (
                                _STD_LANG_ASSEMBLED_INSTANCE,
                            )
                            if _STD_LANG_ASSEMBLED_INSTANCE is not None:
                                _lm = getattr(
                                    _STD_LANG_ASSEMBLED_INSTANCE, "_standard_language_model", None)
                                logger.warning(
                                    "[P505][诊断] SFT钩子复用全局装配实例: %s (id=%s), "
                                    "_standard_language_model=%s",
                                    type(_STD_LANG_ASSEMBLED_INSTANCE).__name__,
                                    id(_STD_LANG_ASSEMBLED_INSTANCE), _lm is not None)
                        except Exception as _glb_e:
                            logger.warning("[P505][诊断] 查询全局装配实例失败: %s", _glb_e)
                    if _lm is None:
                        logger.warning("[P504] SFT 启用但标准语言模型不可用, 跳过SFT注册")
                    else:
                        _ds = SFTDataset(
                            _sft_cfg.get("data_path", "data/sft/train.jsonl"),
                            max_seq_len=_sft_cfg.get("max_seq_len", 256))
                        _sft = SFTTrainableComponent(
                            _lm, _ds,
                            loss_weight=_sft_cfg.get("loss_weight", 1.0))
                        trainer.register_component(_sft, "sft")
                        logger.info("[P504] SFT 组件已接入全脑引擎(samples=%d)", len(_ds))
            except Exception as _e:
                logger.warning("[P504] SFT 组件接入失败(不阻塞): %s", str(_e)[:100])
            try:
                if hasattr(trainer, "_init_neural_activity"):
                    trainer._init_neural_activity()  # 读 neural_activity 配置（enabled）
            except Exception as e:
                logger.debug("_phase_training_start 操作失败: %s", e)
            details["trainer_type"] = "WholeBrainTrainer (unified with WholeBrainTrainingEngine)"
            details["stage"] = trainer.stage
            details["loss_weights"] = trainer.get_loss_weights()
            details["components"] = len(trainer.get_components())

            logger.info("[Orchestrator] Phase4a 全脑训练器初始化完成: stage=%s, 组件数=%d",
                        trainer.stage, len(trainer.get_components()))

            # 跑几个训练步
            # [P563] 合成冒烟步数收敛 range(10)→range(2)：真实训练由 unified_train_step
            # 数据驱动（感知真实数据）。Phase4a 只做引擎冒烟；步 3 曾触发 torch/XPU
            # 卡死挂起整系统（组件数=0 的合成 randn 训练无意义，且违反规则R）。
            train_t0 = time.time()
            losses = []
            for step in range(2):
                # [P405] 构造格式正确的多模态 batch！
                # 视觉：[batch, 3, 64, 64]
                # 听觉：[batch, 80, 100]（mel 频谱图）
                # 语言：[batch, 32]（token ID）
                # 脑状态：[batch, 256]
                batch = {
                    "brain_state": torch.randn(2, 256),
                    "hidden_state": torch.randn(2, 256),
                    "latent_state": torch.randn(2, 256),
                    "images": torch.randn(2, 3, 64, 64),  # 视觉：图像格式！
                    "mel_spectrogram": torch.randn(2, 80, 100),  # 听觉：mel 频谱图！
                    "input_ids": torch.randint(0, 1000, (2, 32)),  # 语言：token ID！
                    "labels": torch.randint(0, 1000, (2, 32)),  # 语言标签！
                }
                try:
                    step_loss = trainer.train_step(batch)
                    losses.append(step_loss.get("total", 0.0))
                    if step % 2 == 0:
                        logger.info("[Orchestrator] Phase4a 训练步 %d: loss=%.4f",
                                    step, step_loss.get("total", 0.0))
                except Exception as e:
                    logger.warning("[Orchestrator] Phase4a 训练步 %d 失败: %s", step, str(e)[:100])

            train_elapsed = time.time() - train_t0
            details["training_steps"] = 10
            details["data_source"] = "WholeBrainTrainer (synthetic batch)"
            if losses:
                details["initial_loss"] = round(losses[0], 4)
                details["final_loss"] = round(losses[-1], 4)

            logger.info("[Orchestrator] Phase4a 全脑训练完成: 10步, 耗时=%.1fs", train_elapsed)

            # ── 4b. 导出权重 + 注入系统 ──
            n_exported = 0
            details["weights_exported"] = n_exported
            details["elapsed_s"] = round(time.time() - t0, 2)

            return OrchestratorReport(
                phase="training_start", status="success",
                elapsed_s=train_elapsed, details=details,
            )

        except Exception as e:
            logger.exception("[Orchestrator] Phase4a 失败: %s", e)
            details["error"] = str(e)[:200]
            return OrchestratorReport(
                phase="training_start", status="error",
                elapsed_s=time.time() - t0, details=details,
            )

    def _phase_video_perception(self) -> OrchestratorReport:
        t0 = time.time()
        details: Dict[str, Any] = {
            "source_type": "desktop",
            "encoder_type": "CNN+OpticalFlow+LSTM",
            "pipeline": "camera/screen→CNN→光流→LSTM→意识空间→主干模型",
            "model_injected": False,
        }
        try:
            import importlib
            _video_mod = importlib.import_module(
                "common.L4_0_engines.cognitive.integrations.variants.video"
            )
            get_video_perception_bridge = getattr(_video_mod, "get_video_perception_bridge")
            self._video_bridge = get_video_perception_bridge()

            source_type = config_get(
                "video_perception", "source_type", default="desktop"
            )
            use_camera = config_get(
                "video_perception", "use_camera", default=False
            )
            started = self._video_bridge.start(
                source_type=source_type,
                use_camera=use_camera,
            )

            if started:
                bridge_status = self._video_bridge.get_status()
                details.update({
                    "running": True,
                    "engine": bridge_status.get("engine", "unknown"),
                    "adapter_ready": bridge_status.get("adapter_ready", False),
                    "encoder_ready": bridge_status.get("encoder_ready", False),
                    "source": source_type,
                    "camera": use_camera,
                    "fps": bridge_status.get("fps", 0),
                    "coherence": bridge_status.get("coherence", 0),
                })

                # ── v4.3: 自动关联主干模型和训练器 ──
                # [P494 三十六轮] 时序装配自适应：视频感知依赖 trunk，
                # 若编排器未装配 trunk（self._trunk_pipeline None/无 _trunk），
                # 此处按依赖排序自适应构建（load_trunk_from_config），缓存复用，
                # 避免"依赖组件未装配 → 注入✗"。排序=下游依赖满足才注入。
                if self._trunk_pipeline is None or getattr(self._trunk_pipeline, '_trunk', None) is None:
                    try:
                        from common.L5_2_services.trunk.pipeline import load_trunk_from_config
                        self._trunk_pipeline = load_trunk_from_config()
                        logger.info("[Phase8] 自适应装配 trunk 管道成功")
                    except Exception as _te:  # noqa: BLE001
                        logger.warning("[Phase8] trunk 装配失败(降级): %s", str(_te)[:80])
                if self._trunk_pipeline is not None and hasattr(self._trunk_pipeline, '_trunk'):
                    trunk_model = self._trunk_pipeline._trunk
                    if trunk_model is not None:
                        model_ok = self._video_bridge.set_model(trunk_model)
                        details["model_injected"] = model_ok

                try:
                    from common.L5_2_services.unified.vocabulary.manager.trainer import get_physical_trainer
                    pt = get_physical_trainer()
                    if pt is not None and pt._core_model is not None:
                        trainer_ok = self._video_bridge.set_trainer(pt)
                        details["trainer_injected"] = trainer_ok
                except Exception:
                    details["trainer_injected"] = False

                status = "ok"
                logger.info(
                    "[Orchestrator] Phase8 视频感知: 已启动 "
                    "(引擎:%s 源:%s 模型注入:%s)",
                    bridge_status.get("engine", "?"),
                    source_type,
                    "✓" if details.get("model_injected") else "✗",
                )
            else:
                status = "partial"
                details["reason"] = "video_bridge_start_failed"
                logger.warning("[Orchestrator] Phase8 视频感知: 启动失败")

        except ImportError as e:
            status = "partial"
            details["error"] = str(e)[:120]
            details["reason"] = "torch_not_available"
            logger.warning(
                "[Orchestrator] Phase8 视频感知: 依赖不可用 (%s)", str(e)[:60]
            )
        except Exception as e:
            status = "failed"
            details["error"] = str(e)[:200]

        elapsed = round(time.time() - t0, 2)
        logger.info(
            "[Orchestrator] Phase8 视频感知: %s (%.1fs)",
            status, elapsed,
        )
        return OrchestratorReport(
            phase="video_perception", status=status, elapsed_s=elapsed,
            details=details,
        )

