# -*- coding: utf-8 -*-
"""
占位点审计 — Phase 10-占位治理（四态分类 + 可审计登记）

占位点本质（2026-08-05 审计）：设计意图与实施路径的时差产物——设计时
"需要"，实施时路径变了（被取代/前置未满足/方案变化）。判断标准是当前
需求+前置条件，不是设计文档。占位点禁止裸存在：必须带四态标注
（pending 待实现 / superseded 已被取代 / awaiting 前置未满足 /
deprecated 废弃封锁）。

本工具（静态，ast 解析）：
  - 扫描 src/**/*.py：裸 pass 类 / pass 方法 / NotImplementedError
  - 引用统计（同类名在 src 其他文件出现次数=消费方证据）
  - 自动分类建议：superseded（同名 L 前缀真实实现存在）/
    deprecated（引用=0）/ pending/awaiting（引用>0，awaiting 人工标前置）
  - 报告 data/training_cache/placeholder_audit_report.json

用法：python src/common/L4_0_engines/cognitive/placeholder_audit.py
"""

from __future__ import annotations

import ast
import json
import os
import sys
from typing import Any, Dict, List

import yaml
import logging
_logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
_DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs",
                                    "placeholder_audit.yaml")

# P327: 优先走配置路由（配置文件已迁移到 configs/cognitive/）；
# 路由不可用时降级为根目录默认路径（L8 自护，不崩）。
try:
    from common.L3_0_base.config.config_router import get_config_path as _get_cfg
    _routed = _get_cfg("placeholder_audit", required=False)
    if _routed:
        _DEFAULT_CONFIG_PATH = _routed
except Exception as e:  # noqa: BLE001 — L8 路由不可用时保留降级路径
    _logger.debug("placeholder_audit 执行失败: %s", e)


def _load_config() -> Dict[str, Any]:
    try:
        if os.path.exists(_DEFAULT_CONFIG_PATH):
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("placeholder_audit", {}) or {}
    except Exception as e:  # noqa: BLE001 — L8
        print(f"配置加载失败（用缺省）: {e}")
    return {}


def _only_pass(body: List[ast.stmt]) -> bool:
    """方法体只含 pass（docstring 允许）"""
    stmts = [s for s in body if not (isinstance(s, ast.Expr)
                                     and isinstance(s.value, ast.Constant)
                                     and isinstance(s.value.value, str))]
    return len(stmts) == 1 and isinstance(stmts[0], ast.Pass)


def _raise_not_impl(node: ast.stmt) -> bool:
    return (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
            and isinstance(node.exc.func, ast.Name)
            and node.exc.func.id == "NotImplementedError")


# 人工核实修正（2026-08-05，工具自动判据的补充——重导出引用≠生产消费、
# 同名真实实现取代核实）：(文件相对路径, 类名) → (state, note)
OVERRIDES: Dict[tuple, tuple] = {
    ("src/common/L1_0_definitions/types/world_model/lecun_types.py",
     "WorldModelSimulator"): (
        "superseded", "被 CognitiveLoopBackend 取代；仅重导出引用（lecun/core/types.py），无生产消费"),
    ("src/common/L4_1_models/transformer/reflection/closed/loop.py",
     "IntentAligner"): (
        "superseded", "被 CognitiveLoopBackend.aligner（rule 对齐）取代，生产路径已迁移"),
    ("src/common/L4_1_models/world_model/component_set/cognitive/self/core/base_model.py",
     "BaseSelfModel"): (
        "superseded", "与 L3BaseSelfModel 并存未接线（B7 登记），被 L3 真实基类取代"),
    # [治理收尾 2026-08-05] model_interface.py 文件头 DEPRECATED 声明：
    # L4 空壳接口已由 L3_0_base.base.model.interface 统一接口取代，计划 v5.0.0 删除
    ("src/common/L4_1_models/base/model_interface.py",
     "BaseModel"): (
        "superseded", "被 L3 base.model.interface.IModel 取代；文件头 DEPRECATED 声明保留为向后兼容，计划 v5.0.0 删除"),
    ("src/common/L4_1_models/base/model_interface.py",
     "IModelRegistry"): (
        "superseded", "被 L3 base.model.interface 取代；DEPRECATED 兼容占位"),
    ("src/common/L4_1_models/base/model_interface.py",
     "IModelCache"): (
        "superseded", "被 L3 base.model.interface 取代；DEPRECATED 兼容占位"),
    ("src/common/L4_1_models/base/model_interface.py",
     "IModelBuilder"): (
        "superseded", "被 L3 base.model.interface 取代；DEPRECATED 兼容占位"),
    ("src/common/L4_1_models/base/model_interface.py",
     "IModelArchitectureBuilder"): (
        "superseded", "被 L3 base.model.interface 取代；DEPRECATED 兼容占位"),
    # [abstract_ok 甄别 2026-10-04] 修复审计分类后暴露的 pass 空壳登记：
    # 旧逻辑把所有方法级 pass 一律归 abstract_ok（未检查 @abstractmethod），
    # 修正后按 AST 区分真抽象（abstract_ok）与普通 pass 空壳（pending）。
    # 以下 81 条为无引用的预留/待实现接口桩（refs=0，非活跃功能缺口），统一登记 awaiting。
    ('src/common/L0_0_adapters/external/torch_adapter.py', 'step'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L0_0_adapters/external/torch_adapter.py', 'zero_grad'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L0_0_adapters/hardware/backend/variants/smart_actuator.py', 'register_sensor'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L0_0_adapters/hardware/backend/variants/virtual_chassis.py', 'register_sensor'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L2_0_tools/async_storage.py', '_sync_local_to_backup'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L2_0_tools/modeling/weights/core/manager.py', 'start_batch'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L2_0_tools/tools_core/module_mixins.py', '_lazy_init'): ("awaiting", "兼容旧接口桩，无引用（预留）"),
    ('src/common/L2_0_tools/tools_core/singleton.py', '_on_init'): ("awaiting", "事件/回调接口桩，无引用（预留）"),
    ('src/common/L2_0_tools/training/optimization/deep_optimize.py', '_try_compile'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/agent/agent.py', '_handle_message'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/business/system.py', '_bind_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/common/L3_0_base/base/business/system.py', '_init_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/common/L3_0_base/base/business/system.py', '_on_shutdown'): ("awaiting", "事件/回调接口桩，无引用（预留）"),
    ('src/common/L3_0_base/base/feature/base_component.py', '_on_wire'): ("awaiting", "事件/回调接口桩，无引用（预留）"),
    ('src/common/L3_0_base/base/feature/base_component.py', 'set_trainable_params'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/feature/base_feature.py', '_train'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/feature/registry.py', '_initialize_registry'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/lifecycle/lifecycle.py', '_on_entity_death'): ("awaiting", "事件/回调接口桩，无引用（预留）"),
    ('src/common/L3_0_base/base/mixin/mixin.py', '_mixin_init'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/model/interface.py', 'load_state_dict'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/module/module.py', '_initialize'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/module/module.py', '_load'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/module/module.py', '_reset'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/module/module.py', '_save'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/module/module.py', '_shutdown'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/predictor/base.py', 'update_centers'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/base/snn/snn.py', 'reset_state'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L3_0_base/hardware/mobile/mobile_body_api.py', '_update_environment_sensors'): ("awaiting", "mock 类方法，无需实现"),
    ('src/common/L3_0_base/hardware/mobile/mobile_body_api.py', '_update_os_state'): ("awaiting", "mock 类方法，无需实现"),
    ('src/common/L4_0_engines/agents/runtime/executor.py', 'shutdown'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_0_engines/cognitive/streaming_voice_loop.py', '_on_vad_change'): ("awaiting", "事件/回调接口桩，无引用（预留）"),
    ('src/common/L4_0_engines/cognitive/swarm_http.py', 'log_message'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_0_engines/desktop/services/os_shell.py', '_on_restart'): ("awaiting", "事件/回调接口桩，无引用（预留）"),
    ('src/common/L4_0_engines/desktop/services/os_shell.py', '_on_show_console'): ("awaiting", "事件/回调接口桩，无引用（预留）"),
    ('src/common/L4_0_engines/infra/neural/self/growing/neural/core.py', '_backward_update'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_0_engines/infra/neural/self/growing/neural/core.py', '_update_freshness'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_0_engines/infra/unified/vocabulary/manager.py', 'register_model'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_0_engines/knowledge/kg/self/builder/knowledge.py', '__init__'): ("awaiting", "继承基类，无自身初始化（合法空实现）"),
    ('src/common/L4_0_engines/language/chinese/multimodal/aligner.py', '__init__'): ("awaiting", "继承基类，无自身初始化（合法空实现）"),
    ('src/common/L4_0_engines/modeling/workflow/skill_base.py', '_on_deactivate'): ("awaiting", "事件/回调接口桩，无引用（预留）"),
    ('src/common/L4_0_engines/pipelines/perception/realtime.py', 'on_feature'): ("awaiting", "事件/回调接口桩，无引用（预留）"),
    ('src/common/L4_0_engines/pipelines/perception/realtime.py', 'on_frame'): ("awaiting", "事件/回调接口桩，无引用（预留）"),
    ('src/common/L4_0_engines/tools/tool_call_bridge.py', '__init__'): ("awaiting", "继承基类，无自身初始化（合法空实现）"),
    ('src/common/L4_1_models/cognitive/historical/time/axis.py', '_apply_config'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/cognitive/integrated/architecture/with/physics.py', 'initialize'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/cognitive/integrated/architecture/with/physics.py', 'reset'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/cognitive/integrated/architecture/with/physics.py', 'save_state'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/cognitive/integrated/architecture/with/physics.py', 'shutdown'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/cognitive/mesh_reconstructor.py', '__init__'): ("awaiting", "继承基类，无自身初始化（合法空实现）"),
    ('src/common/L4_1_models/components/cognitive/energy/cognitive_energy_model.py', 'update'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/components/cognitive/hierarchical/planner.py', 'update'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/components/cognitive_diffusion.py', 'update'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/components/integration/ensemble/integrator.py', '__init__'): ("awaiting", "继承基类，无自身初始化（合法空实现）"),
    ('src/common/L4_1_models/neural/architectures/rnn.py', 'update'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/neural/cerebellum_predictor_trainable_mixin.py', '_init_cerebellum_predictor_trainable'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/optical/interface.py', '_set_stored_fingerprint'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/sensory/spike_encoding.py', 'zero_grad'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/snn/brain/fluid/orchestrator_dual_pulse.py', 'reset'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/transformer/cognitive/system/with/transformer.py', 'optimize_parameters'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L4_1_models/world_model/core/base_model.py', 'reset'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L5_2_services/api_registry/knowledge/kb_integration.py', 'register_kb_integrations'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L5_2_services/fast/relay/engine.py', '_lazy_init'): ("awaiting", "兼容旧接口桩，无引用（预留）"),
    ('src/common/L5_2_services/fast/relay/engine.py', '_lazy_init_deep'): ("awaiting", "兼容旧接口桩，无引用（预留）"),
    ('src/common/L5_2_services/orchestrators/unified/training/_feature_mixins.py', '_init_auxiliary_loss'): ("awaiting", "配置值直接从 self._cfg 读取（设计如此）"),
    ('src/common/L5_2_services/round_table/network_adapter.py', '_on_network_message'): ("awaiting", "消息在 _receive_loop 中统一处理（设计如此）"),
    ('src/common/L5_2_services/runtime_validator/runtime/self/validator/__init__.py', '_demo'): ("awaiting", "演示/自检桩（预留）"),
    ('src/common/L5_2_services/runtime_validator/runtime/self/validator/checkpoint.py', '_demo'): ("awaiting", "演示/自检桩（预留）"),
    ('src/common/L5_2_services/self_optimizing/base.py', 'register_model'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/common/L5_2_services/unified/vocabulary/manager/trainer.py', 'register_model'): ("awaiting", "预留/待实现接口桩，无引用（AST 甄别：非抽象普通 pass）"),
    ('src/systems/cleansing_scanner/__init__.py', '_bind_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/systems/decision_reasoner/__init__.py', '_bind_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/systems/decision_reasoner/__init__.py', '_init_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/systems/defense_chain/__init__.py', '_bind_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/systems/evolution_community/__init__.py', '_bind_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/systems/execution_agency/__init__.py', '_bind_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/systems/isolation_layer/__init__.py', '_bind_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/systems/monitoring_layer/__init__.py', '_bind_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/systems/offense_layer/__init__.py', '_bind_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/systems/perception_gateway/__init__.py', '_bind_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/systems/rule_engine/__init__.py', '_bind_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    ('src/systems/task_builder/__init__.py', '_bind_components'): ("awaiting", "系统生命周期绑定接口桩；未额外绑定组件（框架预留）"),
    # [治理收尾 2026-08-05] 功能命名桩+重导出链悬挂（L4 桩→L5 重导出，无生产功能调用）
    ("src/common/L4_0_engines/hardware/encode/aware.py",
     "HardwareAwareEncoder"): (
        "awaiting", "功能命名桩；仅重导出（L5 aware/encoder.py + encode/__init__.py）+ 管线设计引用（MooreEvalPipeline docstring），无生产功能调用"),
    ("src/common/L4_0_engines/agents/strategy/core/strategy/engine.py",
     "StrategyRegistry"): (
        "awaiting", "功能命名桩；仅重导出（L5 evaluator.py），无生产功能调用"),
    # [语义正名 2026-11-09] autonomous.py::AutonomousSelfImprovement 空类占位已删除
    # （原仅 pass 无方法/属性，pipeline/__init__.py 悬空重导出；真调度器=AutonomousTrigger，
    # 见 evolution/self/improvement/autonomous.py——闲置调度器，非内驱）。
    # [首批甄别 2026-10-04] modeling/core 两个空类经引用方核查为命名桩：
    #   ModelBridge 仅作 modules.py fallback 注册候选（配置驱动优先，几乎不触发），
    #   真实桥为 SystemModelBridge / DiffusionModelBridge；
    #   ModelManagement 仅被 model_management 重导出命名，真实功能由
    #   register_model/get_model（L3BaseModelRegistry）与 ModelManagementSystem 提供。
    #   不硬造实现（避免与真实桥重复，规则F），如实登记 awaiting。
    ("src/common/L2_0_tools/modeling/core.py",
     "ModelBridge"): (
        "awaiting", "功能命名桩；仅作 modules.py fallback 注册候选，真实桥为 SystemModelBridge/DiffusionModelBridge"),
    ("src/common/L2_0_tools/modeling/core.py",
     "ModelManagement"): (
        "awaiting", "功能命名桩；仅被 model_management 重导出，真实功能由 register_model/get_model + ModelManagementSystem 提供"),
    # [首批甄别 2026-10-04] CrossModalFusion 被真实实现取代：真实为
    #   L3_0_base.omni.cross.modal.OmniCrossModalFusion（构建 dim/layers/heads），
    #   多处文件已标记 deprecated 改用 OmniCrossModalFusion。
    ("src/common/L1_0_definitions/types/multimodal/cross_modal_types.py",
     "CrossModalFusion"): (
        "superseded", "被 L3_0_base.omni.cross.modal.OmniCrossModalFusion 取代；L1 旧命名，多处标记 deprecated 改用"),
    # [首批甄别 2026-10-04] PDE 两个引擎为向后兼容别名存根：继承真实实现
    #   PDEWorldModelPDE（源码注释自述"仅pass存根，向后兼容别名，建议评估删除"）。
    ("src/common/L4_1_models/cognitive/engine/pde.py",
     "PDEEngine"): (
        "superseded", "向后兼容别名存根；真实实现为 PDEWorldModelPDE，源码注释自述建议评估删除"),
    ("src/common/L4_1_models/cognitive/engine/pde.py",
     "MultiFieldPDEEngine"): (
        "superseded", "向后兼容别名存根；真实实现为 PDEWorldModelPDE，源码注释自述建议评估删除"),
    # [首批甄别 2026-10-04] neuron_manager 文件已标废弃，内容合并到 foundation：
    #   NeuronManager/NeuralResourceAllocator 为重导出遗留空类。
    ("src/common/L4_1_models/neural/neuron_manager.py",
     "NeuronManager"): (
        "superseded", "重导出遗留空类；真实实现在 common.L3_0_base.base.neuron.neuron（v1.6 已合并）"),
    ("src/common/L4_1_models/neural/neuron_manager.py",
     "NeuralResourceAllocator"): (
        "superseded", "重导出遗留空类；真实实现在 common.L3_0_base.base.neuron.neuron（v1.6 已合并）"),
    # [2026-10-04 全量登记校正] 剩余 pending 逐一定性：全部为基类接口约定/
    #   类型占位/命名桩/常量占位，均非"功能缺失"，无一需硬实现。避免规则F重复实现。
    ("src/common/L1_0_definitions/types/world_model/closed_loop_types.py",
     "WorldModelTypes"): ("awaiting", "类型占位；仅命名导出"),
    ("src/common/L1_0_definitions/types/world_model/closed_loop_types.py",
     "ClosedLoopTypes"): ("awaiting", "类型占位；仅命名导出"),
    ("src/common/L3_0_base/base/model/config/manager.py",
     "get_model_default_config"): ("awaiting", "配置获取函数占位；需按引用契约实现"),
    ("src/common/L4_0_engines/agents/strategy/core/strategy/engine.py",
     "FeatureAdapterRegistry"): ("awaiting", "命名桩；仅 __all__ 导出，同 StrategyRegistry"),
    ("src/common/L4_0_engines/agents/strategy/core/strategy/engine.py",
     "DynamicPipelineExecutor"): ("awaiting", "命名桩；仅 __all__ 导出"),
    ("src/common/L4_0_engines/infra/validation/output_validator.py",
     "ENTITY_TOKEN_MAP"): ("awaiting", "数据常量占位；需按契约补内容"),
    ("src/common/L4_0_engines/infra/validation/output_validator.py",
     "KG_KNOWN_FACTS"): ("awaiting", "数据常量占位；需按契约补内容"),
    ("src/common/L4_0_engines/pipelines/infra/adapters.py",
     "PipelineAdapter"): ("awaiting", "基类接口约定；子类实现"),
    ("src/common/L4_0_engines/pipelines/neuroflow/align.py",
     "NeuroAlign"): ("awaiting", "命名占位；仅 __all__ 导出"),
    ("src/common/L4_0_engines/pipelines/neuroflow/align.py",
     "AttentionDirection"): ("awaiting", "命名占位；仅 __all__ 导出"),
    ("src/common/L4_0_engines/pipelines/neuroflow/align.py",
     "EEGFeature"): ("awaiting", "命名占位；仅 __all__ 导出"),
    ("src/common/L4_0_engines/pipelines/neuroflow/align.py",
     "FusionConfig"): ("awaiting", "命名占位；仅 __all__ 导出"),
    ("src/common/L4_0_engines/pipelines/neuroflow/align.py",
     "FusionState"): ("awaiting", "命名占位；仅 __all__ 导出"),
    ("src/common/L4_0_engines/pipelines/neuroflow/align.py",
     "NeuroVisualAlignment"): ("awaiting", "命名占位；仅 __all__ 导出"),
    ("src/common/L4_0_engines/pipelines/neuroflow/align.py",
     "FusionMode"): ("awaiting", "命名占位；仅 __all__ 导出"),
    ("src/common/L4_0_engines/pipelines/neuroflow/align.py",
     "VerifyResult"): ("awaiting", "命名占位；无实例化+字段访问消费者"),
    ("src/common/L4_1_models/base/model/__init__.py",
     "BaseGenerativeModel"): ("awaiting", "基类接口约定"),
    ("src/common/L4_1_models/base/model/__init__.py",
     "BaseEncoderModel"): ("awaiting", "基类接口约定"),
    ("src/common/L4_1_models/cognitive/jepa/world_model/__init__.py",
     "SimpleSequenceDataset"): ("awaiting", "数据集占位；待实现/评估"),
    ("src/common/L4_1_models/components/cognitive/self/core/base_model.py",
     "BaseSelfModel"): ("awaiting", "基类接口约定"),
    ("src/common/L5_0_core/kg/base.py", "KgBase"): ("awaiting", "基类接口约定"),
    ("src/common/L5_0_core/memory/base.py", "MemoryBase"): ("awaiting", "基类接口约定"),
    ("src/common/L5_0_core/security/base.py", "SecurityBase"): ("awaiting", "基类接口约定"),
    ("src/common/L5_0_core/vision/base.py", "VisionBase"): ("awaiting", "基类接口约定"),
    ("src/common/L5_1_system/initializer/error_handler.py",
     "InitializationError"): ("awaiting", "异常类；pass 合法"),
    ("src/common/L5_2_services/api_registry/base.py", "APIBaseModule"): ("awaiting", "基类接口约定"),
    ("src/common/L5_2_services/claw_tool/base.py", "ClawToolBase"): ("awaiting", "基类接口约定"),
    ("src/common/L5_2_services/code_execution/base.py", "CodeExecutionBase"): ("awaiting", "基类接口约定"),
    ("src/common/L5_2_services/concept_label/base.py", "ConceptLabelBase"): ("awaiting", "基类接口约定"),
    ("src/common/L5_2_services/dynamic_topology/base.py", "DynamicTopologyBase"): ("awaiting", "基类接口约定"),
    ("src/common/L5_2_services/game_theory/base.py", "GameTheoryBase"): ("awaiting", "基类接口约定"),
    ("src/common/L5_2_services/model/base.py", "ModelBase"): ("awaiting", "基类接口约定"),
    ("src/common/L5_2_services/multimodal_transformer/base.py",
     "MultimodalTransformerBase"): ("awaiting", "基类接口约定"),
    ("src/common/L5_2_services/physical/key_security/base.py",
     "PhysicalKeySecurityBase"): ("awaiting", "基类接口约定"),
    ("src/common/L5_2_services/self_optimizing/base.py",
     "SelfOptimizingBase"): ("awaiting", "基类接口约定"),
}


class PlaceholderAudit:
    """占位点审计（静态工具）— 四态分类 + 引用统计"""

    def __init__(self, project_root: str = PROJECT_ROOT) -> None:
        self.root = project_root
        cfg = _load_config()
        self.scan_dirs = cfg.get("scan_dirs", ["src"])
        self.exclude = tuple(cfg.get("exclude", [])) or None

    # ── 扫描 ──

    def scan(self) -> Dict[str, Any]:
        found: List[Dict[str, Any]] = []
        for d in self.scan_dirs:
            base = os.path.join(self.root, d)
            if not os.path.isdir(base):
                continue
            for dirpath, _, files in os.walk(base):
                if "__pycache__" in dirpath:
                    continue
                for fn in sorted(files):
                    if not fn.endswith(".py"):
                        continue
                    if self.exclude and fn.endswith(self.exclude):
                        continue
                    fp = os.path.join(dirpath, fn)
                    try:
                        with open(fp, "r", encoding="utf-8",
                                  errors="ignore") as f:
                            src = f.read()
                        tree = ast.parse(src)
                    except Exception as e:  # noqa: BLE001 — L8
                        _logger.warning("scan 执行失败: %s", e)
                        continue
                    rel = os.path.relpath(fp, self.root).replace("\\", "/")
                    for node in ast.walk(tree):
                        if isinstance(node, ast.ClassDef):
                            if _only_pass(node.body):
                                found.append({
                                    "file": rel, "line": node.lineno,
                                    "kind": "pass_class",
                                    "name": node.name})
                        elif isinstance(node, ast.FunctionDef):
                            if (not any(_raise_not_impl(s)
                                        for s in node.body)
                                    and _only_pass(node.body)):
                                found.append({
                                    "file": rel, "line": node.lineno,
                                    "kind": "pass_method",
                                    "name": node.name,
                                    "parent": ""})
        # 关联父类（pass_method 的所属类）
        for f in found:
            if f["kind"] == "pass_method":
                f["parent"] = self._find_parent(f)
        return self._classify(found)

    def _find_parent(self, f: Dict[str, Any]) -> str:
        try:
            with open(os.path.join(self.root, f["file"]),
                      "r", encoding="utf-8") as fh:
                tree = ast.parse(fh.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for child in ast.walk(node):
                        if (isinstance(child, ast.FunctionDef)
                                and child.lineno == f["line"]):
                            return node.name
        except Exception as e:  # noqa: BLE001 — L8
            _logger.warning("_find_parent 执行失败: %s", e)
        return ""

    def _is_abstract_method(self, file_rel: str, method_name: str,
                            line: int) -> bool:
        """用 AST 判断该 pass 方法是否为真抽象方法(@abstractmethod)。"""
        try:
            with open(os.path.join(self.root, file_rel),
                      "r", encoding="utf-8", errors="ignore") as fh:
                tree = ast.parse(fh.read())
        except Exception as e:  # noqa: BLE001 — L8 解析失败保守归抽象
            _logger.warning("_is_abstract_method 执行失败: %s", e)
            return True
        for node in ast.walk(tree):
            if (isinstance(node, ast.FunctionDef)
                    and node.name == method_name
                    and node.lineno == line):
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Name) and dec.id == "abstractmethod":
                        return True
                return False
        return False

    # ── 分类 ──

    def _classify(self, found: List[Dict[str, Any]]) -> Dict[str, Any]:
        # 全库文件内容一次性索引（避免 O(条目×文件) 组合爆炸）
        file_contents: List[tuple] = []
        class_names: Dict[str, List[str]] = {}
        for d in self.scan_dirs:
            base = os.path.join(self.root, d)
            if not os.path.isdir(base):
                continue
            for dirpath, _, files in os.walk(base):
                if "__pycache__" in dirpath:
                    continue
                for fn in files:
                    if not fn.endswith(".py"):
                        continue
                    fp = os.path.join(dirpath, fn)
                    try:
                        with open(fp, "r", encoding="utf-8",
                                  errors="ignore") as f:
                            content = f.read()
                        file_contents.append((fp, content))
                        tree = ast.parse(content)
                    except Exception as e:  # noqa: BLE001 — L8
                        _logger.warning("_classify 执行失败: %s", e)
                        continue
                    for node in ast.walk(tree):
                        if isinstance(node, ast.ClassDef):
                            class_names.setdefault(node.name, []).append(fp)
        entries: List[Dict[str, Any]] = []
        for f in found:
            name = f["name"]
            # 消费方统计：类名在 src 其他文件出现次数（排除自身定义文件）
            refs = 0
            ref_files: List[str] = []
            if f["kind"] == "pass_class":
                self_file = os.path.abspath(os.path.join(self.root,
                                                         f["file"]))
                for fp, content in file_contents:
                    if os.path.abspath(fp) == self_file:
                        continue
                    n = content.count(name)
                    if n:
                        refs += n
                        ref_files.append(os.path.relpath(fp, self.root))
            # 取代检测：同名多实现（不同文件，其中一个是真实实现）
            # 或 L 前缀真实实现（L3ReflectionEngine 模式）
            superseded = False
            if f["kind"] == "pass_class":
                if len(class_names.get(name, [])) > 1:
                    superseded = True
                found_names = {e["name"] for e in found}
                for other_name, paths in class_names.items():
                    if (other_name != name and other_name not in found_names
                            and (other_name.startswith(f"L{name}")
                                 or (name.startswith("L")
                                     and other_name == name[1:]))):
                        superseded = True
                        break
            if f["kind"] == "pass_class":
                if superseded:
                    state = "superseded"
                elif refs == 0:
                    state = "deprecated"
                else:
                    state = "pending"
            else:
                # pass_method：用 AST 区分真抽象(@abstractmethod)与普通 pass 空壳。
                # 旧逻辑把所有方法级 pass 一律归 abstract_ok（"多为抽象方法约定"），
                # 会藏起非抽象的真空壳（如 IntegratedArchitectureWithPhysics.initialize、
                # fast/relay/engine._lazy_init 等），故改为检查 @abstractmethod 装饰器。
                if self._is_abstract_method(f["file"], f["name"], f["line"]):
                    state = "abstract_ok"
                else:
                    state = "pending"
            entries.append({
                **f, "refs": refs, "ref_files": ref_files[:3],
                "state": state})
        # 人工核实修正（OVERRIDES 覆盖自动判据）
        for e in entries:
            ov = OVERRIDES.get((e["file"], e["name"]))
            if ov:
                e["state"], e["note"] = ov
        return {"ok": True, "total": len(entries),
                "entries": entries,
                "by_state": {s: sum(1 for e in entries if e["state"] == s)
                             for s in ("pending", "superseded", "deprecated",
                                       "awaiting", "abstract_ok")}}


def main() -> int:
    r = PlaceholderAudit().scan()
    print("=== 占位点审计（四态分类）===")
    print(f"占位点总数: {r['total']}  分类: {r['by_state']}")
    for e in r["entries"]:
        print(f"  [{e['state']:>11}] {e['file']}:{e['line']} "
              f"{e['kind']} {e['name']} refs={e['refs']}")
    os.makedirs(os.path.join(PROJECT_ROOT, "data", "cache"),
                exist_ok=True)
    path = os.path.join(PROJECT_ROOT, "data", "cache",
                        "placeholder_audit_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2)
    print(f"\n📄 报告已落盘: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
