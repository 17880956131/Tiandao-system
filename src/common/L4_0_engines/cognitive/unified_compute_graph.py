# -*- coding: utf-8 -*-
"""统一计算图装配器（UnifiedComputeGraph）— 训练/学习/推理/数据管道四域统一编排

背景（2026-08-21 用户"构建统一计算图配置文件，将未来过去所有相关的计算
训练、学习、推理全部统一"）：
  - 配置总纲：configs/model/cognitive/unified_compute_graph.yaml（refs 引用现有配置不重造；
    graph.enabled=false 默认关零回归）
  - 本装配器 = 总纲编排器（不重造组件）：读总纲 → 校验引用配置可加载 →
    逐域探测现有组件在岗 → 输出 L13 激活报告 + 统一装配检查结果。

四域：
  training      训练（主链 run_unified_step + 全脑链同图 merge_loss_into_main + 配额）
  learning      学习（经验回流/自生成/反思/记忆，P80-R3 纪律）
  inference     推理（全脑装配/感知注入/热切换/降级链）
  data_pipeline 数据管道（传感器 → 感知批次三态 → 主链/全脑链数据源）

硬约束：配置驱动 / L8 优雅降级（单域不可用不阻塞其他）/ 不硬编码 /
复用不重造（只读汇总现有组件）/ 默认关零回归。
"""

import logging
import os
import threading
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = os.path.join("configs", "unified_compute_graph.yaml")
# P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
# 路由返回绝对路径，不存在时降级为根目录相对路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("unified_compute_graph", required=False)
    if _routed:
        _DEFAULT_CONFIG_PATH = _routed
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    logger.debug("unified_compute_graph 执行失败: %s", e)


def _load_graph_config() -> Dict[str, Any]:
    """加载统一计算图总纲（L8：缺失/异常回退空配置）"""
    try:
        import yaml
        if not os.path.exists(_DEFAULT_CONFIG_PATH):
            return {}
        with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg
    except Exception as e:  # noqa: BLE001 — L8
        logger.warning("_load_graph_config 执行失败: %s", e)
        return {}


class UnifiedComputeGraph:
    """统一计算图总纲编排器：四域统一 + 引用校验 + 装配检查（默认关零回归）"""

    _instance: Optional['UnifiedComputeGraph'] = None
    _lock = threading.Lock()

    def __init__(self):
        cfg = _load_graph_config()
        self.enabled: bool = bool((cfg.get("graph") or {}).get("enabled", False))
        self.mode: str = str((cfg.get("graph") or {}).get("mode", "unified"))
        self.refs: Dict[str, str] = dict(cfg.get("refs") or {})
        self.domains: Dict[str, Any] = {
            "training": cfg.get("training") or {},
            "learning": cfg.get("learning") or {},
            "inference": cfg.get("inference") or {},
            "data_pipeline": cfg.get("data_pipeline") or {},
        }
        self.assembly_checks: List[str] = list(
            ((cfg.get("assembly_check") or {}).get("checks")) or [])

        self._ref_status: Dict[str, Dict[str, Any]] = {}
        self._domain_status: Dict[str, Dict[str, Any]] = {}
        self._check_status: Dict[str, Dict[str, Any]] = {}
        self._call_stats: Dict[str, int] = {"check": 0, "report": 0}
        self._load_refs()

    @classmethod
    def get_instance(cls) -> 'UnifiedComputeGraph':
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    # ── 引用配置校验 ──────────────────────────────────────────

    def _load_refs(self) -> None:
        """校验 refs 引用的配置文件存在且可解析（L8：单文件失败仅标记）"""
        import yaml
        for name, path in self.refs.items():
            try:
                # P327: refs 优先走配置路由（被引用配置迁移到子目录后仍可解析）；
                # 路由未命中/不可用时降级为原字面路径（L8 自护，不崩）。
                resolved = path
                try:
                    from common.L3_0_base.config.config_router import (
                        get_config_path as _get_cfg,
                    )
                    _routed = _get_cfg(
                        os.path.splitext(os.path.basename(str(path)))[0],
                        required=False)
                    if _routed:
                        resolved = _routed
                except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
                    logger.debug("_load_refs 执行失败: %s", e)
                if not os.path.exists(resolved):
                    self._ref_status[name] = {"ok": False, "error": f"文件不存在: {resolved}"}
                    continue
                with open(resolved, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                ok = isinstance(data, dict)
                self._ref_status[name] = {
                    "ok": ok,
                    "path": resolved,
                    "top_keys": list(data.keys())[:6] if isinstance(data, dict) else [],
                    "error": None if ok else "配置非 dict",
                }
            except Exception as e:  # noqa: BLE001 — L8
                self._ref_status[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    # ── 域组件在岗探测（轻量，不启动重装配）──────────────────

    def _probe_training(self) -> Dict[str, Any]:
        d = {}
        try:
            from common.L4_0_engines.training.whole_brain.training_engine import (
                WholeBrainTrainingEngine)
            eng = WholeBrainTrainingEngine()
            d["engine"] = bool(eng.load_config())
        except Exception as e:  # noqa: BLE001 — L8
            d["engine"] = f"降级: {type(e).__name__}"
        try:
            from common.L4_0_engines.cognitive.training_quota import TrainingQuota
            q = TrainingQuota.get_instance()
            rep = q.get_activation_report()
            d["quota"] = f"enabled={rep.get('enabled')}"
        except Exception as e:  # noqa: BLE001 — L8
            d["quota"] = f"降级: {type(e).__name__}"
        try:
            from common.L2_0_tools.training.brain_train_chain import BrainTrainChain
            chain = BrainTrainChain.get_instance()
            d["brain_chain_components"] = len(getattr(chain, "_components", {}) or {})
        except Exception as e:  # noqa: BLE001 — L8
            d["brain_chain_components"] = f"降级: {type(e).__name__}"
        return d

    def _probe_learning(self) -> Dict[str, Any]:
        d = {}
        for mod, name in [
            ("common.L4_0_engines.cognitive.experience_upload", "experience_upload"),
            ("common.L4_0_engines.cognitive.self_generated_corpus", "self_generated"),
            ("common.L4_0_engines.cognitive.reflection_loop", "reflection"),
            ("common.L4_0_engines.cognitive.memory_recall", "memory_recall"),
        ]:
            try:
                __import__(mod)
                d[name] = True
            except Exception as e:  # noqa: BLE001 — L8
                d[name] = f"降级: {type(e).__name__}"
        return d

    def _probe_inference(self) -> Dict[str, Any]:
        d = {}
        try:
            from common.L4_0_engines.cognitive.e2e_language_bridge import E2ELanguageBridge
            d["e2e_bridge"] = True
        except Exception as e:  # noqa: BLE001 — L8
            d["e2e_bridge"] = f"降级: {type(e).__name__}"
        try:
            from common.L4_0_engines.cognitive.weight_hot_switch import WeightHotSwitcher
            d["hot_switch"] = True
        except Exception as e:  # noqa: BLE001 — L8
            d["hot_switch"] = f"降级: {type(e).__name__}"
        # [世界模型接入] 探测世界模型网关和运行时桥接
        try:
            from common.L4_0_engines.cognitive.world_model_gateway import WorldModelGateway
            wmg = WorldModelGateway.get_instance()
            rep = wmg.get_activation_report() if hasattr(wmg, "get_activation_report") else {}
            d["world_model_gateway"] = {
                "ok": True,
                "kalman_ok": rep.get("kalman_ok", False) if isinstance(rep, dict) else False,
            }
        except Exception as e:  # noqa: BLE001 — L8
            d["world_model_gateway"] = f"降级: {type(e).__name__}"
        try:
            from common.L4_0_engines.cognitive.world_model_runtime import WorldModelRuntimeBridge
            wmb = WorldModelRuntimeBridge.get_instance()
            d["world_model_runtime"] = True
        except Exception as e:  # noqa: BLE001 — L8
            d["world_model_runtime"] = f"降级: {type(e).__name__}"
        return d

    def _probe_data_pipeline(self) -> Dict[str, Any]:
        d = {}
        try:
            import whole_brain.sensory_bridge as _sb
            v = _sb.get_real_sensory("vision")
            d["sensor_vision"] = list(v.shape) if v is not None else None
        except Exception as e:  # noqa: BLE001 — L8
            d["sensor_vision"] = f"降级: {type(e).__name__}"
        try:
            from common.L4_0_engines.hardware.sensors.sensor.training_bridge import (
                SensorDataBridge)
            b = SensorDataBridge().collect_batch()
            d["batch_source"] = b.get("_source", "?")
            d["batch_physical"] = bool(b.get("_has_physical", False))
        except Exception as e:  # noqa: BLE001 — L8
            d["batch"] = f"降级: {type(e).__name__}"
        return d

    # ── 统一装配检查 ──────────────────────────────────────────

    def run_assembly_check(self) -> Dict[str, Any]:
        """逐项探测 assembly_check.checks（L8：单项失败不中断）"""
        self._call_stats["check"] += 1
        result: Dict[str, Any] = {}
        probes = {
            "training_engine": self._probe_training,
            "trainable_components": lambda: self._ref_status.get("trainable_components", {"ok": False}),
            "brain_chain": lambda: {"components": self._probe_training().get("brain_chain_components")},
            "sensor_bridge": lambda: self._probe_data_pipeline(),
            "realtime_data": lambda: {"ok": self._ref_status.get("realtime_data", {}).get("ok", False)},
            "experience_upload": lambda: self._probe_learning(),
            "model_endpoints": lambda: self._ref_status.get("model_endpoints", {"ok": False}),
            "weight_registry": lambda: self._ref_status.get("weight_registry", {"ok": False}),
        }
        for name in self.assembly_checks:
            try:
                fn = probes.get(name)
                result[name] = fn() if fn else {"ok": False, "error": "未知检查项"}
            except Exception as e:  # noqa: BLE001 — L8
                result[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        self._check_status = result
        return result

    # ── L13 激活报告 ──────────────────────────────────────────

    def get_activation_report(self) -> Dict[str, Any]:
        """统一计算图四域状态 + 引用校验 + 装配检查（L13）"""
        self._call_stats["report"] += 1
        refs_ok = sum(1 for s in self._ref_status.values() if s.get("ok"))
        # 轻量域探测
        domain_status = {}
        for name in ("training", "learning", "inference", "data_pipeline"):
            try:
                probe = getattr(self, f"_probe_{name}")
                domain_status[name] = {
                    "enabled": bool(self.domains.get(name, {}).get("enabled", True)),
                    "detail": probe(),
                }
            except Exception as e:  # noqa: BLE001 — L8
                domain_status[name] = {"enabled": bool(self.domains.get(name, {}).get("enabled", True)),
                                       "detail": f"降级: {type(e).__name__}"}
        return {
            "module": "UnifiedComputeGraph",
            "enabled": self.enabled,
            "mode": self.mode,
            "refs": {k: ({"ok": v.get("ok")} if isinstance(v, dict) else v)
                     for k, v in self._ref_status.items()},
            "refs_ok": refs_ok,
            "refs_total": len(self._ref_status),
            "domains": domain_status,
            "assembly_checks": self._check_status or {},
            "call_stats": dict(self._call_stats),
        }
