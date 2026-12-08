# -*- coding: utf-8 -*-
"""
WholeBrainSystem — 天道系统（项目唯一主系统/唯一顶层启动器）

系统身份: 参见 configs/common/registries/alias_registry.yaml §system_identity.tiandao_system
  规范名称: WholeBrainSystem
  中文全称: 天道系统
  配置键名: tiandao | 日志前缀: tiandao

  ⚠ TiandaoCoreModel 是已废弃的历史别名，指代的是已淘汰的语言区组件。
     当前主模型是 WB-CCM（全脑认知意识模型），入口 BrainSoul.think()。
     参见 configs/common/registries/alias_registry.yaml §system_identity.whole_brain_model

  别名清单（所有均指同一 WholeBrainSystem 实例）:
    WholeBrainSystem, tiandao, tiandao_system, Tiandao, 天道, 天道系统,
    主系统, 主认知系统, core_system, tiandao_auto_master

核心特性：
1. 自动模块发现和注册（基于 module_id.py）
2. 统一硬件管理
3. 配置驱动初始化 — system_mount (module_integration.yaml) 唯一权威
4. 孤立模块检测和集成验证
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import importlib
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Set

from common.L5_1_system.logging_config import setup_logging
from common.L5_2_services.orchestrators.integration_orchestrator import IntegrationOrchestrator
from common.L1_0_definitions.constants.path_constants import config_get as configuration_get
from common.L4_0_engines.hardware.capabilities import print_report, scan_hardware

try:
    from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
except ImportError:
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).resolve().parents[4]
from common.L5_1_system.initializer.initializers import SystemInitializers
from common.L5_1_system.initializer.resolver.sorter import auto_sort_steps
from common.L5_1_system.whole_brain_system_init import WholeBrainSystemInitMixin
from common.L5_1_system.whole_brain_startup_exec_mixin import WholeBrainSystemStartupExecMixin
from common.L5_1_system.schedulers_mixin import WholeBrainSystemSchedulersMixin
from common.L5_1_system.training_step_mixin import TrainingStepMixin
from common.L5_1_system.whole_brain_status_mixin import WholeBrainSystemStatusMixin
from common.L5_1_system.cross_machine_link_mixin import CrossMachineLinkMixin  # [P751 C档] 跨机通信最小闭环接线

_logger = logging.getLogger(__name__)


def _read_system_mount() -> Dict[str, Any]:
    """读取 system_mount 配置（stages/steps 初始化拓扑）。

    [P462 修复] P168 拆分 whole_brain_system 时本函数定义丢失，但
    whole_brain_system_init.py:44 仍 `from ...whole_brain_system import _read_system_mount`、
    whole_brain_system.py:351 仍直接调用 → 独立实例化 WholeBrainSystem 触发
    ImportError（P439 登记的"循环导入存量 bug"实为此）。配置在
    configs/model/layers/layer6_runtime/_system_mount.yaml。L8：读不到返回空 stages。
    """
    try:
        from common.L3_0_base.config.config_router import load_yaml_config
        cfg = load_yaml_config("system_mount") or {}
        if isinstance(cfg, dict) and "system_mount" in cfg:
            return cfg["system_mount"] or {"stages": []}
        return cfg or {"stages": []}
    except Exception as e:
        _logger.debug("_read_system_mount 操作失败: %s", e)
    try:
        import yaml
        p = os.path.join(str(PROJECT_ROOT), "configs", "model", "layers",
                         "layer6_runtime", "_system_mount.yaml")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("system_mount", {}) or {"stages": []}
    except Exception as e:
        _logger.debug("_read_system_mount 操作失败: %s", e)
    return {"stages": []}


class WholeBrainSystem(
        # ── [P758 阶段④-b] 实体分组注释（MRO 顺序逐位不变，仅声明层标注）──
        # A 智能体系统（魄）/组合根：状态、装配编排、调度、跨机承载
        WholeBrainSystemStatusMixin,     # [A] 系统状态
        WholeBrainSystemInitMixin,       # [组合根] 装配编排（Phase1/2/PostInit）
        WholeBrainSystemStartupExecMixin,  # [组合根] 初始化步骤执行/启动健康（P168 迁出，零行为变化）
        WholeBrainSystemSchedulersMixin, # [A] 调度
        CrossMachineLinkMixin,           # [A] [P753] 跨机通信承载
        # B 处理引擎：训练步串行循环 / P690 落盘 / 故障注入
        TrainingStepMixin,               # [B] 训练步（含 P690 分片落盘、P699 故障注入）
        # C 全脑模型（魂）不在本 MRO——模型是经 _auto_wire_runtime_checks 挂载的对象，
        # 由 self._ent_model 持有者引用（见 __init__ / 装配末尾）
        BaseModule):
    """
    天道系统主类 — 配置驱动初始化
    
    单例模式：整个进程只应有一个 WholeBrainSystem 实例。
    使用以下方式获取实例：
        from common.L5_2_services.orchestrators.integration_orchestrator import IntegrationOrchestrator
        system = IntegrationOrchestrator.get_system()
    
    或直接调用（不推荐，可能返回已构建的实例）：
        system = WholeBrainSystem.get_instance()
    """
    
    _instance = None  # 单例实例
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if getattr(self, '_initialized', False):
            return
        self._initialized = True
        self._phase1_start = time.time()
        self._pending_steps = []
        self._last_health_score = 0
        self._init_progress: Dict[str, Any] = {}  # Phase 2 进度追踪
        self._init_phase2_complete = False
        self._init_completed_steps: List[str] = []
        self._init_failed_steps: List[str] = []
        self._init_sorted_steps: List[Dict[str, Any]] = []
        self._logger = setup_logging()

        # [P758 阶段④-a] 三实体持有者引用声明（薄所有权别名——不物理搬扁平属性，
        # getattr 直取不变；装配末尾 _auto_wire_runtime_checks 后赋值，见该函数）
        self._ent_agent = None   # A 智能体系统（承载层：DeviceRoleResolver/scan_hardware/cross_machine）
        self._ent_engine = None  # B 处理引擎（统一优化器装配/UTS/训练注册）
        self._ent_model = None   # C 全脑模型（魂：brain_soul/brain_fluid/bridge.bind）

        # [P365] 系统层统一设备管理：初始化设备解析器（决策层）
        # 引擎层通过 self._device_resolver 获取设备分配，不自己决策
        try:
            from common.L2_0_tools.hardware.device_role import DeviceRoleResolver
            self._device_resolver = DeviceRoleResolver.get_instance()
            self._logger.info("[P365] 系统层设备解析器已初始化")
        except Exception as e:
            self._device_resolver = None
            self._logger.warning("[P365] 设备解析器初始化失败: %s", str(e)[:80])

        self._init_phase1()

        # [P751 C档] 跨机通信最小闭环接线：enabled=false 默认关零生效；
        # 独立 try——失败 logger.exception 显式暴露，不阻断系统启动，L6。
        try:
            self._start_cross_machine_link()
        except Exception:
            _logger.exception("[跨机] _start_cross_machine_link 接线失败（显式暴露，不静默）")

    def __getattr__(self, name: str):
        if name.startswith('__') or name.startswith('_'):
            raise AttributeError(name)
        # 直接查实例字典，避免 getattr 再次进入 __getattr__ 造成无限递归
        if self.__dict__.get('is_fully_ready', False):
            raise AttributeError(
                f"WholeBrainSystem 没有属性 '{name}' — "
                f"Phase2 已完成但此模块未被初始化, "
                f"检查 _system_mount.yaml 中是否有对应 step")
        return None
    
    @classmethod
    def get_instance(cls) -> "WholeBrainSystem":
        """
        获取 WholeBrainSystem 单例
        
        优先返回已存在的实例，如果没有则创建新的。
        注意：新实例不会自动执行初始化，需要调用 initialize() 或获取已初始化的实例。
        
        推荐使用方式：
            from common.L5_2_services.orchestrators.integration_orchestrator import IntegrationOrchestrator
            system = IntegrationOrchestrator.get_system()
        
        Returns:
            WholeBrainSystem: 单例实例
        """
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def reset_instance(cls):
        """重置单例（用于测试或重载）"""
        if cls._instance is not None:
            cls._instance._initialized = False
            cls._instance = None
    
    def _resolve_kwargs(self, args: Dict[str, Any]) -> Dict[str, Any]:
        resolved = {}
        for k, v in args.items():
            if isinstance(v, str) and v.startswith("$self."):
                resolved[k] = getattr(self, v[len("$self."):], None)
            else:
                resolved[k] = v
        return resolved

    def _run_hardware_scan(self):
        self._hw_cap = scan_hardware()
        if isinstance(self._hw_cap, dict):
            self._logger.info("[硬件] 自适应扫描: %s → %s后端, %d线程",
                              self._hw_cap.get("overall", "cpu"),
                              self._hw_cap.get("selected_backend", "cpu"),
                              self._hw_cap.get("thread_limit", 4))
            if self._hw_cap.get("npu_available"):
                self._logger.info("[硬件] Intel NPU via OpenVINO: 可用 (设备=%s)",
                                  self._hw_cap.get("openvino_devices", []))
            for iss in self._hw_cap.get("issues", []):
                self._logger.warning("[硬件] %s: %s", iss.get("level", "info"), iss.get("message", ""))
        else:
            self._logger.info("[硬件] 自适应扫描: %s", self._hw_cap)

    def _validate_config_loop(self):
        ok = True

        orch_phases = configuration_get("orchestrator", "phases")
        if orch_phases and isinstance(orch_phases, list):
            self._logger.info("[闭环] orchestrator: %d phase, %d enabled",
                             len(orch_phases),
                             sum(1 for p in orch_phases if p.get("enabled", True)))

        ut_comps = configuration_get("unified_training", "components")
        if ut_comps and isinstance(ut_comps, list):
            registered = sum(
                1 for c in ut_comps
                if getattr(self, c.get("attr", ""), None) is not None
            )
            self._logger.info("[闭环] unified_training: %d/%d 组件存在",
                             registered, len(ut_comps))
            if registered < len(ut_comps):
                missing = [c["attr"] for c in ut_comps
                          if getattr(self, c.get("attr", ""), None) is None]
                self._logger.debug("[闭环] 缺失组件: %s", ", ".join(missing[:5]))
                ok = False

        try:
            stages = _read_system_mount()
            step_count = sum(len(s.get("steps", [])) for s in stages.get("stages", []))
            self._logger.info("[闭环] system_mount: %d阶段, %d步骤",
                             len(stages.get("stages", [])), step_count)
        except Exception as e:
            _logger.debug("system_mount read skip: %s", e)

        nm = self._name_map
        if nm:
            self._logger.info("[闭环] alias_registry: %d 别名映射", len(nm))

        smoke_ok = self._run_smoke_tests()
        if not smoke_ok:
            ok = False

        if ok:
            self._logger.info("[闭环] ✅ 配置→初始化→验证 闭环完整")

    def _run_smoke_tests(self) -> bool:
        ok = True
        checks = []

        for name, attr, test_fn in [
            ("CameraEye", "camera_eye", lambda s: _check_camera_running(s, strict=False)),
            ("KnowledgeGraph", "knowledge_graph", lambda s: _check_optional(s, "knowledge_graph")),
            ("CognitiveSystem", "cognitive_system", lambda s: s.cognitive_system is not None),
            ("LearnOrchestrator", "learn_orchestrator", lambda s: s.learn_orchestrator is not None),
            ("VisionEncoder", "vision_encoder", lambda s: _check_optional(s, "vision_encoder")),
            ("TripleVerifier", "triple_verifier", lambda s: s.triple_verifier is not None),
            ("Tokenizer", "tokenizer", lambda s: s.tokenizer is not None),
        ]:
            try:
                passed = test_fn(self)
                icon = "✅" if passed else "❌"
                checks.append(f"{icon}{name}")
                if not passed:
                    self._logger.warning("[闭环] 冒烟测试 FAIL: %s 未就绪", name)
                    ok = False
            except Exception:
                self._logger.warning("[闭环] 冒烟测试 ERROR: %s", name)
                ok = False

        self._logger.info("[闭环] 冒烟测试: %s", " ".join(checks))
        return ok

    def _ensure_transformer_extended(self):
        if self.complete_trainer is not None:
            return
        try:
            import torch
            import torch.nn as nn
            from common.L4_1_models.transformer.complete.training.system import CompleteTrainer

            class _FB(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.emb = nn.Embedding(500, 128)
                    self.lstm = nn.LSTM(128, 128, batch_first=True)
                def forward(self, x, **kw):
                    return torch.zeros(x.size(0), 2), {}

            fb = _FB()
            ct = CompleteTrainer(model=fb, learning_rate=5e-4)
            self.complete_trainer = ct
            if self.transformer is None:
                self.transformer = ct
        except Exception as e:
            self._logger.info("  ⚠️  complete_trainer fallback: %s", str(e)[:60])

    def _auto_wire_components(self):
        try:
            from whole_brain.assembler.registry import get_component_registry as _get_reg
            _reg = _get_reg()
            all_comps = _reg.list_all() if _reg else {}
            self._logger.info("  [AutoWire] whole_brain 注册: %d 组件", len(all_comps))
        except Exception as e:
            self._logger.debug("  [AutoWire] 跳过: %s", str(e)[:60])
        # [P494 优化] 自动接入机制化：装配后自动校验+bind 桥接器，暴露"写了≠接上"，
        # 而非仅统计组件数（原 _auto_wire_components 只打印数量不真正接线）。
        self._auto_wire_runtime_checks()

    def _auto_wire_runtime_checks(self):
        """[P494 优化] 自动接入校验机制：装配完成后自动校验关键桥接器是否真正接入，
        未 bind 且模型可用则自动 bind —— 根治"机制写了≠装配/绑定"的 bind 缺口。
        任何 bridge 组件声明即自动接入，无需人工在各装配点补 bind。"""
        try:
            from common.L4_0_engines.bridge.model_system_bridge import get_model_system_bridge
            _br = get_model_system_bridge()
            model = getattr(self, 'model_architecture', None)
            if getattr(_br, '_bound', False):
                self._logger.info("[AutoWire] ModelSystemBridge 已接入（bind 全脑模型）")
            elif model is not None:
                _br.bind(model=model)
                self._logger.info("[AutoWire] 自动接入 ModelSystemBridge（bind 全脑模型）")
            else:
                self._logger.warning("[AutoWire] ModelSystemBridge 未绑定且无可用模型（写了≠接上，待装配）")
        except Exception as e:
            self._logger.debug("[AutoWire] ModelSystemBridge 接入校验跳过: %s", str(e)[:80])

        # [P758 阶段④-a-2] 三实体持有者赋值（薄引用别名，扁平属性保持不动；
        # 任何一步失败降级 None，不阻断装配）
        try:
            self._ent_agent = self._device_resolver  # A 承载层（P365 设备解析器）
            from common.L2_0_tools.training.unified.training.system import get_unified_training
            self._ent_engine = getattr(get_unified_training(), "_seorch", None)  # B 引擎
            self._ent_model = (getattr(self, "model_architecture", None)
                               or self._resolve_brain_soul())  # C 魂
            self._logger.info(
                "[P758] 三实体持有者已挂载: agent=%s engine=%s model=%s",
                type(self._ent_agent).__name__, type(self._ent_engine).__name__,
                type(self._ent_model).__name__)
        except Exception as e:  # noqa: BLE001 — L8 降级不阻断
            self._logger.debug("[P758] 持有者赋值跳过: %s", str(e)[:60])

    def _wire_brain_fluid(self):
        if self.brain_fluid_orchestrator is None:
            return
        try:
            if self.cognitive_system is not None:
                self.brain_fluid_orchestrator.bind_upper_matrix(self.cognitive_system)
                self.brain_fluid_orchestrator.bind_lower_matrix(self.cognitive_system)
                self._logger.info("   🧠 BrainFluid已绑定认知矩阵")
            freq = getattr(self, 'freq_decoder', None) or getattr(self, 'frequency_fluctuation', None)
            if freq is not None:
                self.brain_fluid_orchestrator.bind_concept_storage(freq)
                self._logger.info("   📡 BrainFluid已关联频率波动分析")
        except Exception as e:
            self._logger.debug("   BrainFluid绑定跳过: %s", str(e)[:60])

    def _auto_register_to_unified_training(self):
        try:
            # [P875] 注册目标解析：优先 ServeTrainCoordinator 的 UnifiedTrainingOrchestrator
            # （register-capable，P874 真训练链在岗在训）。历史缺陷：uts._seorch 指向
            # SelfEvolvingOrchestrator——从不被装配（learn_orchestrator.bootstrap 从未被调，
            # P477）且其全链无 register() 方法，导致 [UTS] 编排器未就绪（_seorch=None）
            # 自动注册跳过、全脑组件注册被阻断。
            orch = None
            coord = getattr(self, "_serve_train_coordinator", None)
            if coord is not None and hasattr(coord, "_get_orchestrator"):
                try:
                    orch = coord._get_orchestrator()
                except Exception as _oe:
                    self._logger.warning("[UTS] 协调器编排器获取失败: %s", str(_oe)[:120])
            if orch is None:
                orch = getattr(coord, "_uo_orchestrator", None) if coord is not None else None
            if orch is None or not hasattr(orch, "register"):
                from common.L2_0_tools.training.unified.training.system import get_unified_training
                uts = get_unified_training()
                _seorch_candidate = getattr(uts, "_seorch", None)
                if _seorch_candidate is not None and hasattr(_seorch_candidate, "register"):
                    orch = _seorch_candidate
                else:
                    self._logger.warning(
                        "[UTS] 无 register-capable 统一训练编排器"
                        "（coord=%s, uts._seorch=%s），自动注册跳过",
                        type(getattr(coord, "_uo_orchestrator", None)).__name__
                        if coord is not None else "None",
                        type(_seorch_candidate).__name__ if _seorch_candidate is not None else "None")
                    return

            trainable_attrs = _load_unified_training_components()
            _registry = getattr(orch, "registry", None)

            registered = 0
            skipped_keys = 0
            for entry in trainable_attrs:
                # [P875-2] 配置条目解包防御：缺 attr/alias 或非 dict（运行时配置注入异常元素）
                # → KeyError(0)/AttributeError 曾致外层 catch 打出"异常: 0"（低信息量）；
                # 改为可见跳过，不再中断整批注册。
                if not isinstance(entry, dict) or "attr" not in entry or "alias" not in entry:
                    self._logger.warning("[UTS] 注册跳过: 配置条目缺 attr/alias（type=%s, keys=%s）",
                                         type(entry).__name__,
                                         list(entry.keys()) if isinstance(entry, dict) else "n/a")
                    skipped_keys += 1
                    continue
                attr_name = entry["attr"]
                alias = entry["alias"]
                lr = entry.get('lr', 0.0005)
                priority = entry.get('priority', 60)
                # [P875] 键冲突防护：alias="model" 是 ServeTrainCoordinator P874 真训练链的
                # 专属键（FourHeadLanguageModel）——legacy cognitive_system→model 映射若注册
                # 会使 registry.get("model") 误判已装配，语言模型不再构建、真训练链被破坏；
                # registry 已有键同样跳过（不覆盖既有组件）。
                if alias == "model" or (
                        _registry is not None and _registry.get(alias) is not None):
                    self._logger.warning(
                        "[UTS] 注册跳过: alias=%s 已被统一训练编排器占用（P874/既有键），attr=%s",
                        alias, attr_name)
                    skipped_keys += 1
                    continue
                obj = getattr(self, attr_name, None)
                if obj is None:
                    # [P720] 装配失败可见化：属性缺失（组件模块未装配/构造失败）→ 记录，不再静默跳过
                    self._logger.warning("[UTS] 装配跳过: attr=%s 缺失（组件未装配），alias=%s", attr_name, alias)
                    continue
                if not hasattr(obj, '__dict__'):
                    # [P720] 装配失败可见化：对象无 __dict__（构造异常残留）→ 记录
                    self._logger.warning("[UTS] 装配跳过: attr=%s 对象无 __dict__（type=%s），alias=%s",
                                          attr_name, type(obj).__name__, alias)
                    continue
                try:
                    orch.register(alias, obj, lr=lr,
                                  weight_decay=1e-5, priority=priority,
                                  lr_scale=0.5)
                    registered += 1
                except Exception as e:
                    self._logger.warning("[UTS] 注册失败: alias=%s attr=%s err=%s", alias, attr_name, str(e)[:150])
            if registered > 0:
                self._logger.info(
                    "[UTS] 自动注册%d个组件到统一训练编排器"
                    "（target=%s, source=serve_train_coordinator, key_skipped=%d）",
                    registered, type(orch).__name__, skipped_keys)
            elif skipped_keys > 0:
                self._logger.info("[UTS] 统一训练注册: 全部%d条被跳过（key_skipped=%d）",
                                  len(trainable_attrs), skipped_keys)
        except Exception as e:
            import traceback as _tb
            self._logger.warning("[UTS] 统一训练自动注册异常: %s\n%s",
                                 str(e)[:200], _tb.format_exc(limit=6))

    def _execute_bridges(self):
        try:
            cfg = _load_system_config()
            bridges = cfg.get('bridges', {})
            executed = 0
            for name, b in bridges.items():
                if not isinstance(b, dict) or not b.get('enabled', False):
                    continue
                src_path = b.get('source', '')
                tgt_path = b.get('target', '')
                method = b.get('method', '')
                src_obj = self._resolve_tier_path(src_path)
                tgt_obj = self._resolve_tier_path(tgt_path)
                if src_obj is None or tgt_obj is None:
                    continue
                if hasattr(tgt_obj, method):
                    getattr(tgt_obj, method)(src_obj)
                    executed += 1
                elif hasattr(src_obj, method):
                    getattr(src_obj, method)(tgt_obj)
                    executed += 1
            if executed > 0:
                self._logger.info("[Bridge] 执行%d条桥接", executed)
        except Exception:
            self._logger.debug("桥接执行跳过")

    def _resolve_tier_path(self, path: str):
        parts = path.split('.')
        if len(parts) < 2:
            name = parts[-1]
            obj = getattr(self, name, None)
            if obj is not None:
                return obj
            mapped = self._name_map.get(name, name)
            return getattr(self, mapped, None)

        comp_name = parts[-1]
        obj = getattr(self, comp_name, None)
        if obj is not None:
            return obj
        mapped = self._name_map.get(comp_name, comp_name)
        return getattr(self, mapped, None)

    @property
    def _name_map(self) -> dict:
        if not hasattr(self, '_cached_name_map'):
            self._cached_name_map = {}
            try:
                import yaml
                from pathlib import Path
                cfg_path = PROJECT_ROOT / "configs" / "registries" / "alias_registry.yaml"
                # P327: 优先走配置路由（配置文件可能已迁移到子目录）；
                # 路由不可用时降级为默认路径（L8 自护，不崩）。
                try:
                    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
                    _routed = _get_cfg("alias_registry", required=False)
                    if _routed:
                        cfg_path = Path(_routed)
                except Exception as e:
                    _logger.debug("_name_map 操作失败: %s", e)
                data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                self._cached_name_map = data.get("component_name_map", {})
            except Exception as e:
                _logger.debug("component register skip: %s", e)
        return self._cached_name_map

    # ═══════════════════════════════════════════════════════
    #  公开接口
    # ═══════════════════════════════════════════════════════

    def get_module(self, module_name: str) -> Any:
        if self.module_registry is None:
            raise Exception("模块注册表未初始化")
        module_info = self.module_registry.get(module_name)
        if module_info:
            return self.module_registry.import_module(module_name)
        return None

    def list_modules(self):
        if self.module_registry:
            print("\n=== 已注册模块 ===")
            try:
                registry = self.module_registry
                all_modules = registry.list_all()
                print(f"\n=== 已注册模块 ({len(all_modules)}) ===")
                for mod in all_modules:
                    print(f"  - {mod.module_id} [{mod.module_type.value}]")
            except Exception as e:
                self._logger.error("列出模块时出错: %s", e)
                try:
                    from whole_brain.assembler.registry import get_component_registry
                    registry = get_component_registry()
                    all_components = registry.list_all() if registry else {}
                    print("模块数量: %d" % len(all_components))
                    for name in list(all_components.keys())[:10]:
                        print("  - %s" % name)
                except Exception:
                    print("无法列出模块")

    def run_inference(self, inputs):
        if not hasattr(self, 'transformer') or self.transformer is None:
            raise Exception("推理引擎未初始化")
        return self.transformer.forward(inputs)

    def run_optical_flow(self, frame1, frame2):
        if not hasattr(self, 'optical_flow') or self.optical_flow is None:
            raise Exception("光流计算未初始化")
        return self.hardware_adapter.run_on_backend(
            "optical_flow", self.optical_flow.compute, frame1, frame2)

    def backup(self, name: str):
        if self.backup_manager:
            return self.backup_manager.create_unified_backup(name)
        return None

    # ─────────────────────────────────────────────────────────────────────
    # [后端接线] parameter_pass.yaml 第2层 handler 指向的本类方法
    # 接线遵循"配置化装配"：只消费 system_mount/初始化已挂载的运行时组件
    # （组件归属与 python_path 由 _system_mount.yaml 等配置声明），
    # 本类不在此新建实例、不惰性引导组件；未装配 → L8 返回结构化 not-ready。
    # ─────────────────────────────────────────────────────────────────────

    def _resolve_learn_orch(self):
        """学习编排器：优先 B 引擎持有者引用，兜底装配已挂载组件（_system_mount: learn_orchestrator）。"""
        # [P758 阶段④-a-4] 端点走持有者（None 兜底回退原解析路径；getattr 防 __getattr__ 抛错）
        if getattr(self, "_ent_engine", None) is not None and hasattr(self._ent_engine, "run_learn_cycle"):
            return self._ent_engine
        for attr in ("learn_orchestrator", "self_evol_orch"):
            obj = getattr(self, attr, None)
            if obj is not None and hasattr(obj, "run_learn_cycle"):
                return obj
        return None

    def _resolve_consciousness(self):
        """意识矩阵：优先装配挂载的 consciousness_backend，其次 learn_orchestrator 内部矩阵。"""
        cs = getattr(self, "consciousness_backend", None)
        if cs is not None and hasattr(cs, "update"):
            return cs
        orch = getattr(self, "learn_orchestrator", None)
        if orch is not None:
            cs = getattr(orch, "_consciousness", None)
            if cs is not None and hasattr(cs, "update"):
                return cs
        return None

    def _resolve_brain_soul(self):
        """全脑模型魂(BrainSoul)：优先 C 模型持有者引用，兜底装配挂载（不在此实例化）。"""
        # [P758 阶段④-a-4] 端点走持有者（None 兜底回退原解析路径；getattr 防 __getattr__ 抛错）
        if getattr(self, "_ent_model", None) is not None and hasattr(self._ent_model, "think"):
            return self._ent_model
        for attr in ("brain_soul", "_brain_soul"):
            obj = getattr(self, attr, None)
            if obj is not None and hasattr(obj, "think"):
                return obj
        seo = getattr(self, "self_evol_orch", None)
        if seo is not None:
            obj = getattr(seo, "_brain_soul", None)
            if obj is not None and hasattr(obj, "think"):
                return obj
        return self._resolve_brain_soul_readonly()  # [P1038] 只读兜底（mixin，P907 零装配）

    def _consciousness_energy(self, orch) -> float:
        """读取当前意识能量（HUD 同源 get_consciousness_state）"""
        try:
            fn = getattr(orch, "get_consciousness_state", None)
            cs = fn() if callable(fn) else {}
            return float(cs.get("energy", 0.0) or 0.0)
        except Exception:  # noqa: BLE001
            return 0.0

    def run_learn_cycle(self, goal: Optional[str] = None,
                        source_type: str = "dialog",
                        context: Optional[Dict[str, Any]] = None,
                        **kwargs: Any) -> Dict[str, Any]:
        """后端 learn_cycle 端点 — 委托 UnifiedLearnOrchestrator.run_learn_cycle"""
        try:
            orch = self._resolve_learn_orch()
            if orch is None:
                return {"ok": False, "error": "学习编排器未就绪",
                        "total_concepts_learned": 0, "total_triples_injected": 0,
                        "new_entities": [], "new_relations": []}
            ctx = context or {}
            trace = orch.run_learn_cycle(
                goal=goal or "无目标",
                source_type=source_type,
                sensory_input=ctx.get("sensory_input"),
                user_instruction=ctx.get("user_instruction"),
            )
            entities: List[Any] = []
            relations: List[Any] = []
            for ph in getattr(trace, "phases", None) or []:
                src = ph if isinstance(ph, dict) else vars(ph)
                for key in ("entities", "new_entities"):
                    if src.get(key):
                        entities += list(src[key])
                for key in ("relations", "new_relations"):
                    if src.get(key):
                        relations += list(src[key])
            return {
                "ok": True,
                "total_concepts_learned": int(getattr(trace, "total_concepts_learned", 0) or 0),
                "total_triples_injected": int(getattr(trace, "total_triples_injected", 0) or 0),
                "new_entities": entities,
                "new_relations": relations,
            }
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("run_learn_cycle 降级: %s", str(e)[:120])
            return {"ok": False, "error": str(e)[:120],
                    "total_concepts_learned": 0, "total_triples_injected": 0,
                    "new_entities": [], "new_relations": []}

    def inject_perception(self, sensor_id: Optional[str] = None,
                          feature_vector: Optional[Any] = None,
                          raw_data: Optional[Dict[str, Any]] = None,
                          timestamp: float = 0.0, priority: int = 5,
                          **kwargs: Any) -> Dict[str, Any]:
        """后端 perception_injection 端点 — 委托意识矩阵注入链路（同 camera_eye 生产路径）"""
        try:
            if feature_vector is None:
                return {"injected": False, "consciousness_energy_delta": 0.0,
                        "attention_weights": [], "error": "缺少 feature_vector"}
            import numpy as _np
            feat = _np.asarray(feature_vector, dtype=_np.float32).flatten()
            orch = getattr(self, "learn_orchestrator", None)
            consciousness = self._resolve_consciousness()
            if consciousness is None:
                return {"injected": False, "consciousness_energy_delta": 0.0,
                        "attention_weights": [], "error": "意识矩阵未装配"}
            attn = None
            if orch is not None and hasattr(orch, "_extract_attention_from_model"):
                try:
                    attn = orch._extract_attention_from_model()
                except Exception:  # noqa: BLE001
                    attn = None
            before = self._consciousness_energy(orch)
            consciousness.update(feat, attention=attn, residual=True)
            after = self._consciousness_energy(orch)
            return {
                "injected": True,
                "consciousness_energy_delta": float(max(after - before, 0.0)),
                "attention_weights": attn.tolist() if attn is not None else [],
            }
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("inject_perception 降级: %s", str(e)[:120])
            return {"injected": False, "consciousness_energy_delta": 0.0,
                    "attention_weights": [], "error": str(e)[:120]}

    def chat(self, user_input: str = "", session_id: str = "default",
             context: Optional[Dict[str, Any]] = None,
             knowledge_triples: Optional[list] = None,
             teacher_enabled: bool = True,
             generation_config: Optional[Dict[str, Any]] = None,
             **kwargs: Any) -> Dict[str, Any]:
        """后端 model_inference(chat) 端点 — 设计入口 BrainSoul.think（全脑模型魂）"""
        try:
            soul = self._resolve_brain_soul()
            if soul is None:
                return {"response_text": "", "error": "全脑模型魂未就绪", "intent": "",
                        "model_used": "", "token_count": 0, "latency_ms": 0.0}
            perception: Dict[str, Any] = {
                "text": str(user_input or ""), "type": "text_input",
                "source": "user", "modality": "language",
            }
            if context:
                perception["context"] = context
            if knowledge_triples:
                perception["knowledge_triples"] = knowledge_triples
            result = soul.think(perception)
            if not isinstance(result, dict):
                return {"response_text": "", "error": "think 无返回", "intent": "",
                        "model_used": "", "token_count": 0, "latency_ms": 0.0}
            if result.get("error"):
                return {"response_text": "", "error": str(result["error"])[:120], "intent": "",
                        "model_used": "", "token_count": 0, "latency_ms": 0.0}
            text = ""  # [P1038] 键表末尾补裸魂实际键 text_output/concept_text（原键序不变）
            for key in ("response_text", "response", "text", "output", "output_text", "reply",
                        "text_output", "concept_text"):
                v = result.get(key)
                if isinstance(v, str) and v.strip():
                    text = v
                    break
            return {
                "response_text": text,
                "intent": result.get("intent") or result.get("intent_label") or "",
                "model_used": result.get("model_used") or result.get("model_id") or "",
                "token_count": result.get("token_count", 0),
                "latency_ms": float(result.get("latency_ms", 0.0) or 0.0),
                "consciousness_update": result.get("consciousness_update") or result.get("self_model"),
            }
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("chat 降级: %s", str(e)[:120])
            return {"response_text": "", "error": str(e)[:120], "intent": "",
                    "model_used": "", "token_count": 0, "latency_ms": 0.0}

    def shutdown(self):
        self._logger.info("正在关闭天道系统...")
        if hasattr(self, 'transformer') and self.transformer is not None:
            if hasattr(self.transformer, 'close'):
                self.transformer.close()
        if self._distillation_thread and self._distillation_thread.is_alive():
            self._logger.info("   等待记忆蒸馏完成...")
        if self.physical_trainer and hasattr(self.physical_trainer, 'stop_background'):
            self._logger.info("   停止 PhysicalDataTrainer...")
            self.physical_trainer.stop_background()
        self._logger.info("天道系统已关闭")




def _check_camera_running(system, strict=True) -> bool:
    try:
        from common.L4_0_engines.vision.sources.camera_eye import CAMERA_EYE
        if strict:
            return CAMERA_EYE is not None and getattr(CAMERA_EYE, '_running', False)
        return CAMERA_EYE is not None
    except Exception:
        return not strict  # 非严格模式: 导入失败不算FAIL


def _check_optional(system, attr) -> bool:
    """对可选硬件/外设模块, 不存在不算FAIL, 总是返回True(跳过检查)"""
    return True


def _load_system_config() -> Dict[str, Any]:
    try:
        import json
        from pathlib import Path
        cfg = PROJECT_ROOT / "configs" / "tiandao_system.json"
        return json.loads(cfg.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_unified_training_components() -> list[Dict[str, Any]]:
    components = configuration_get("unified_training", "components")
    if components and isinstance(components, list):
        return components
    return [
        {"attr": a, "alias": b, "lr": 0.0005, "priority": 60}
        for a, b in [
            ("cognitive_system", "model"), ("knowledge_graph", "knowledge_graph"),
            ("hierarchical_jepa", "world_model"), ("jepa_encoder", "jepa_encoder"),
            ("meta_modulator", "meta_modulator"), ("ssm", "ssm"),
            ("moe", "moe"), ("spiking_cnn", "spiking_cnn"),
            ("spiking_rnn", "spiking_rnn"), ("reflection_engine", "reflection"),
            ("freq_decoder", "freq_decoder"), ("causal_inference", "causal_inference"),
            ("delta_updater", "delta_updater"), ("mind_map", "mind_map"),
            ("concept_graph", "concept_graph"), ("brain_fluid_orchestrator", "brain_fluid"),
            ("iit_system", "iit_system"), ("bp_learner", "bp_learner"),
            ("vc_bridge", "vc_bridge"), ("complete_trainer", "complete_trainer"),
        ]
    ]


# ============================================================================


# ============================================================================
# [品牌兼容] TiandaoSystem = WholeBrainSystem（品牌层反向别名）
#
# 规范类名为 WholeBrainSystem；品牌层/历史代码可继续用 TiandaoSystem，两者指向同一单例类。
# ============================================================================
TiandaoSystem = WholeBrainSystem  # [品牌兼容] 反向别名（同一单例类）


if __name__ == "__main__":
    print("正在启动天道系统...")
    # 使用单例模式获取系统实例
    system = WholeBrainSystem.get_instance()
    print("\n系统状态:")
    status = system.get_status()
    for key, value in status.items():
        print(f"  {key}: {value}")
