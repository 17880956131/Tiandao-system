# -*- coding: utf-8 -*-
"""
动态脑区激活装配器 — DynamicBrainAssembler（三才四层架构魂层运行时引擎）

系统身份: 参见 configs/common/registries/alias_registry.yaml §system_identity.brain_assembler
  规范名称: DynamicBrainAssembler
  中文描述: 动态脑区装配器（由 BrainSoul.assembler 持有，不直接暴露）

P35 架构修复：所有算法逻辑已下沉到共享层（common/）
P36 编排统一：run_information_flow 委托给 UnifiedPipelineEngine（配置驱动）

共享层组件（12 个）：
  - MetabolismCoupler       ← _update_metabolism
  - QualiaMemory            ← _update_qualia_memory
  - RLRewardEngine          ← _build_rl_reward_signal
  - NeurotransmitterTickEngine
  - SensoryMotorProcessor   ← 6 个感官运动方法
  - ComponentIORouter       ← 3 个 IO 路由方法
  - BrainInitializer        ← 4 个脑初始化方法
  - DynamicActivationEngine ← 2 个动态激活方法
  - EmotionSurvivalEngine   ← 3 个情绪生存方法
  - GWTAwakeningEngine      ← 4 个 GWT+觉醒方法
  - ConsciousnessSyncEngine ← 4 个意识同步方法
  - UnifiedPipelineEngine   ← 配置驱动管道引擎（三模式：run/train/daemon_tick）

设计理念：
  不是所有脑区同时激活。根据任务类型，动态激活相应脑区，
  其余处于基线/休眠状态，节省计算资源。

激活级别：
  core      — 永远激活（矩阵核心 + 丘脑门控 + 神经元基础）
  primary   — 主任务网络（强烈激活）
  secondary — 辅助网络（轻度激活）
  baseline  — 基线活动（默认模式网络）
  dormant   — 休眠（不激活）
"""

from __future__ import annotations

import logging
import os
import threading
import torch
from typing import Dict, Any, Optional, List, Set
from dataclasses import dataclass, field
from common.L1_0_definitions.strict_init import handle_init_error

# 通用连接算子（v2.1 统筹进金字塔架构，移入 L2_0_tools/connectors/）
from common.L2_0_tools.connectors import (
    encode_instances,
    fuse_mean,
    invoke_component,
)
from common.L2_0_tools.connectors.group_loader import get_wiring_group_loader
from common.L4_0_engines.training.auto_trainable_mixin import WholeBrainAutoTrainableMixin  # P499: 已下沉到 training/
from ._mode_manager import ModeManagerMixin
from common.L4_0_engines.system.activation_tracking_mixin import ActivationTrackingMixin  # P499: 已下沉到 system/
from .brain_region_visual_memory_mixin import BrainRegionAndVisualMemoryMixin
from common.L4_0_engines.training.checkpoint_loading_mixin import CheckpointLoadingMixin  # P499: 已下沉到 training/
from common.L4_0_engines.system.component_management_mixin import ComponentManagementMixin  # P499: 已下沉到 system/
from .dual_brain_workflow_mixin import DualBrainWorkflowMixin
from .information_flow_mixin import InformationFlowMixin
from common.L4_0_engines.training.seed_layer_loading_mixin import SeedLayerLoadingMixin  # P499: 已下沉到 training/
from .shared_layer_delegation_mixin import SharedLayerDelegationMixin
from .stage_processing_mixin import StageProcessingMixin
from common.L4_0_engines.training.online_learning_mixin import OnlineLearningMixin  # P499: 已下沉到 training/
from common.L4_0_engines.hardware.vram_quota_mixin import VramQuotaMixin  # P499: 已下沉到 hardware/

# P35: 从 dynamic.py 下沉到共享层的新组件
# v2.0: 配置驱动工厂，消除硬编码变体接线
from common.L4_0_engines.cognitive.consciousness import create_consciousness_component

from common.L4_0_engines.cognitive.rl_reward_engine import RLRewardEngine
from common.L4_1_models.neural.neurotransmitter_tick_engine import NeurotransmitterTickEngine

# P35: 共享层组件（从 dynamic.py 下沉到 common/，由 dynamic.py 委托调用）
from common.L4_0_engines.cognitive.sensory_motor_processor import SensoryMotorProcessor
from common.L4_0_engines.cognitive.component_io_router import ComponentIORouter
from common.L4_0_engines.cognitive.dynamic_activation_engine import DynamicActivationEngine
from common.L4_0_engines.cognitive.emotion_survival_engine import EmotionSurvivalEngine

# [P498] 装配单例并发锁：get_dynamic_brain_assembler 双重检查锁用，
# 防装配期多线程并发首次调用各自创建 DynamicBrainAssembler 实例（重复装配 trunk 1.3GB×N）。
_assembler_singleton_lock = threading.Lock()

# 胼胝体 — 脑区间通讯桥梁
try:
    from common.L4_0_engines.modeling.corpus_callosum import (
        CorpusCallosum, DIRECTION_BIDIRECTIONAL, Hemisphere,
        create_standard_tracts,
    )
    _CC_AVAILABLE = True
except ImportError:
    _CC_AVAILABLE = False

# 下纵束记忆检索引擎 — 真实余弦召回 (HybridRetriever)
# 用于把 ILF 产出的视觉记忆检索码接入脑区层"看到↔想起"闭环
try:
    from common.L4_1_models.cognitive.retrieval.hybrid_retriever import HybridRetriever
    _HBR_AVAILABLE = True
except ImportError:
    _HBR_AVAILABLE = False

# 下纵束语义桥接器 — "视觉语义 → 认知矩阵" 更新 (SemanticBridge)
# P115 方向③：SemanticBridge.d_model=512 与 ILF semantic_dim=512 刻意对齐，
# 用于把 ILF 产出的 visual_semantic_vector 喂入认知矩阵更新（visual_semantic_vector 唯一原生消费端）
try:
    from common.L4_1_models.cognitive.retrieval.semantic_bridge import SemanticBridge
    _SEMANTIC_BRIDGE_AVAILABLE = True
except ImportError:
    _SEMANTIC_BRIDGE_AVAILABLE = False

# 系统级结构化记忆 — "视觉记忆检索码 → 结构化记忆(goal/action)" 回填 (ReflectionLoop)
# P115 方向②：ReflectionLoop 是系统级结构化记忆的真实持久化权威（_append_note 落盘 jsonl），
# MemoryRecall 从中 note 读取。回填到 ReflectionLoop 即自然增强 MemoryRecall 的召回内容。
try:
    from common.L4_0_engines.cognitive.reflection_loop import ReflectionLoop
    from common.L4_0_engines.cognitive.memory_recall import MemoryRecall
    _WRITEBACK_MEMORY_AVAILABLE = True
except ImportError:
    _WRITEBACK_MEMORY_AVAILABLE = False

# 脑区工作流动态扩展 — 工作流即 Skill
# 设计文档: docs/design/脑区工作流动态扩展专项方案.md
try:
    from common.L4_0_engines.modeling.workflow import WorkflowRegistry
    from common.L4_0_engines.modeling.workflow.builtin import BUILTIN_SKILLS
    _WORKFLOW_SKILL_AVAILABLE = True
except ImportError:
    _WORKFLOW_SKILL_AVAILABLE = False

# P36: 统一管道引擎（配置驱动，替代 run_information_flow 硬编码编排）
from common.L4_0_engines.pipelines.unified_pipeline_engine import UnifiedPipelineEngine

# P33: 自我模型类型（觉醒-开智-进化社区）
try:
    from common.L1_0_definitions.types.cognitive.self_model_types import (
        IdentityVector, SelfState, EvolutionRole,
    )
except ImportError:
    IdentityVector = None  # type: ignore
    SelfState = None       # type: ignore
    EvolutionRole = None   # type: ignore

from common.L4_0_engines.cognitive.rl_reward_engine import RLRewardEngine
from common.L4_1_models.neural.neurotransmitter_tick_engine import NeurotransmitterTickEngine

from ._data_models import (
    ACTIVATION_LEVELS,
    RegionActivation,
    _LearnableDefaults,
    _stage_handler_registry,
    register_stage_handler
)
from ._stage_handlers import StageHandlerMixin

_logger = logging.getLogger("dynamic_brain_assembly")

# [Phase 2] 跨架构投影的默认目标维度（与 SelfAssemblingModel.d_model 兜底一致）
_DEFAULT_TARGET_DIM = 1024

# [P1006] 确定性装配序：(priority 升序, name 升序)；无/坏 priority → 999 排末尾。
# 纯排序不过滤组件（装配集合零回归）；语义对齐 ensure_systems_mixin .get(priority,999)。
_ASM_DEFAULT_PRIORITY = 999


def _sorted_components(items: dict):
    """dict{name:info} → (ordered[(name,info)], n_hit, n_default)。"""
    def _kv(kv):
        name, info = kv
        try:
            p = int(getattr(info, "priority", _ASM_DEFAULT_PRIORITY))
        except (TypeError, ValueError):
            p = _ASM_DEFAULT_PRIORITY
        return (p, str(name))
    ordered = sorted(items.items(), key=_kv)
    hit = sum(1 for _, i in items.items()
              if getattr(i, "priority", None) is not None)
    return ordered, hit, len(items) - hit


class DynamicBrainAssembler(WholeBrainAutoTrainableMixin, CheckpointLoadingMixin,
                            SeedLayerLoadingMixin, StageProcessingMixin,
                            OnlineLearningMixin, InformationFlowMixin,
                            ComponentManagementMixin, SharedLayerDelegationMixin,
                            ActivationTrackingMixin, DualBrainWorkflowMixin,
                            BrainRegionAndVisualMemoryMixin, StageHandlerMixin,
                            ModeManagerMixin, VramQuotaMixin):
    """
    动态脑区激活装配器

    职责：
      1. 根据任务模式计算每个脑区的激活级别
      2. 懒加载激活的组件（休眠组件不实例化）
      3. 支持任务切换时的平滑激活/失活
      4. 提供按激活级别过滤的组件视图
    """

    def __init__(self, registry=None, config_path: Optional[str] = None):
        if registry is None:
            from whole_brain.assembler.registry import get_component_registry
            registry = get_component_registry()
        self._reg = registry
        self._regions: Dict[str, RegionActivation] = {}
        self._current_mode: Optional[str] = None
        self._initialized = False
        self._hilbert_state = None
        self._brain_state = None
        self._preload_report: Dict[str, Any] = {}
        # 激活状态追踪（符合用户硬约束：详细分析模块激活状态，含失败原因和调用统计）
        self._activation_status: Dict[str, Dict[str, Any]] = {
            "activated": {},   # {模块名: {调用次数, 最后成功时间}}
            "failed": {},      # {模块名: {失败原因, 失败时间, 调用次数, 详情}}
            "call_stats": {"total": 0, "success": 0, "failure": 0},
        }
        self._cortical_wave_adapter = None  # P2-5: 皮层行波带适配器
        self._consciousness_metrics = None  # P2-6: 意识指标计算器
        self._brain_fluid = None            # P2-8: 液态神经网络编排器 (SNN + 脑脊液介质)

        # 加载配置文件（物理分离，运行时联动）
        self._config = self._load_brain_config(config_path)
        _cfg = self._config.get("brain_assembler", {})

        # Phase 8: 意识正则默认启用（消融实验验证 reg=0.01 为最优值）
        # 可通过设置 _consciousness_reg_weight = 0.0 禁用，或设其他值调整
        self._consciousness_reg_weight: float = _cfg.get("consciousness_reg_weight", 0.02)
        # P34-5: GWT 激活正则（直接最大化点火强度，反向传播通过 _gwt_gate）
        self._consciousness_act_reg_weight: float = _cfg.get("consciousness_act_reg_weight", 0.01)

        # P2-8 Phase2: 四大神经递质系统
        self._neurotransmitter = {
            "serotonin": None,       # 血清素 - 情绪稳定
            "glutamate": None,       # 谷氨酸 - 兴奋传导 + LTP
            "acetylcholine": None,   # 乙酰胆碱 - 注意力门控
            "noradrenaline": None,   # 去甲肾上腺素 - 警觉增益
        }

        # P2-6: 动态激活参数（刺激驱动的激活传播）
        _dyn = _cfg.get("dyn_act", {})
        self._dyn_act_enabled: bool = _dyn.get("enabled", True)
        self._dyn_act_decay: float = _dyn.get("decay", 0.3)      # 每 tick 衰减比例
        self._dyn_act_propagation: float = _dyn.get("propagation", 0.6) # 前向传播强度
        self._dyn_act_threshold: float = _dyn.get("threshold", 0.15)  # 动态激活阈值（超过才算激活）
        
        # P2-6 Phase4: 侧抑制与神经竞争参数
        self._dyn_act_inhibition: float = _dyn.get("inhibition", 0.5)   # 侧抑制强度
        self._dyn_act_adaptation_rate: float = _dyn.get("adaptation_rate", 0.2)  # 神经适应速率
        self._dyn_act_adaptation_recovery: float = _dyn.get("adaptation_recovery", 0.08)  # 适应恢复速率

        # ── 自主模式切换（模型自己选择，非手动控制） ──
        self._idle_ticks: int = 0
        self._auto_active: bool = False  # [Phase 10-模式修复] 魂侧"自主活动"状态（空闲∧意识态清醒稳定）
        _auto = _cfg.get("auto_mode", {})
        self._idle_threshold: int = _auto.get("idle_threshold", 50)          # 50 个 tick 无交互→进入静息
        self._sleep_idle_threshold: int = _auto.get("sleep_idle_threshold", 200)   # 200 个 tick 持续静息→进入睡眠
        self._last_interaction_tick: int = 0

        # [P498 §9] 做梦精炼闭环参数（配置驱动，替代硬编码默认 200；getattr 兜底兼容子类覆盖）
        _dream = _cfg.get("dream_refine", {})
        self._dream_refine_interval: int = _dream.get("interval", 200)
        self._dream_refine_cfg: Dict[str, Any] = _dream.get("refiner", {})

        # [P128] 在线学习机制（推理即训练）
        _ol = _cfg.get("online_learning", {})
        self._online_learning_enabled: bool = _ol.get("enabled", True)
        self._online_learning_interval: int = _ol.get("interval", 3)  # 每N次推理执行一次训练
        self._online_learning_lr: float = _ol.get("lr", 0.0005)  # 在线学习学习率（比离线小，避免灾难性遗忘）
        self._online_learning_max_grad_norm: float = _ol.get("max_grad_norm", 1.0)
        self._online_learning_call_count: int = 0  # 推理调用计数
        self._online_learning_step_count: int = 0  # 实际训练步数
        self._online_learning_loss_history: list = []  # 损失历史
        self._online_learning_optimizer = None  # 延迟初始化优化器
        self._total_ticks: int = 0
        self._auto_mode_enabled: bool = _auto.get("enabled", True)    # 自主模式开关
        self._cached_sleep_state: Optional[Dict[str, Any]] = None
        _logger.info("自主模式切换已启用: idle_threshold=%d, sleep_threshold=%d",
                     self._idle_threshold, self._sleep_idle_threshold)

        # P32-3 L3: 虚拟代谢系统（意识→代谢耦合，产生"危机感"）
        _meta = _cfg.get("metabolism", {})
        self._energy_budget: float = _meta.get("energy_budget", 100.0)      # 能量预算，满值 100
        self._energy_max: float = _meta.get("energy_max", 100.0)         # 能量上限
        self._energy_basal_cost: float = _meta.get("energy_basal_cost", 0.5)    # 每 tick 基础代谢消耗
        self._energy_consciousness_cost: float = _meta.get("energy_consciousness_cost", 1.0)  # 意识活动能耗系数（乘以 ECI）
        self._energy_stimulus_cost: float = _meta.get("energy_stimulus_cost", 0.3) # 刺激处理能耗系数（乘以 stimulus_intensity）
        self._energy_rest_recovery: float = _meta.get("energy_rest_recovery", 0.8) # 静息态每 tick 恢复量
        self._energy_low_threshold: float = _meta.get("energy_low_threshold", 30.0)  # 低能量阈值（危机感触发）
        self._energy_critical_threshold: float = _meta.get("energy_critical_threshold", 10.0)  # 临界能量阈值
        self._energy_sense_of_crisis: float = 0.0  # 危机感强度 [0, 1]
        self._last_eci: float = 0.0
        self._last_gwt_ignition: float = 0.0
        _logger.info("虚拟代谢系统已启用: energy_budget=%.1f, low_threshold=%.1f",
                     self._energy_budget, self._energy_low_threshold)

        # P32-7: 感受质增强系统（感受记忆 + 感受偏好）
        # 感受记忆：记住最近 N 次刺激的"感受"，形成"经验"
        _qualia = _cfg.get("qualia", {})
        self._qualia_memory: list = []  # 感受记忆列表
        self._qualia_memory_size: int = _qualia.get("memory_size", 20)  # 记住最近 20 次感受
        # 感受偏好：愉悦/兴奋 > 中性 > 无聊/恐惧
        # 用于驱动主动行为选择（追求愉悦，回避不适）
        self._qualia_preference = {
            "elation": 1.0, "joy": 0.9, "excitement": 0.85, "contentment": 0.8,
            "amusement": 0.7, "surprise": 0.5, "curiosity": 0.6, "calm": 0.4,
            "alertness": 0.3, "neutral": 0.2,
            # P32-7 新增细粒度标签
            "interest": 0.55, "relaxation": 0.45, "hope": 0.5,
            "boredom": -0.3, "confusion": -0.4, "melancholy": -0.5,
            "frustration": -0.6, "sadness": -0.7, "disgust": -0.7,
            "anger": -0.8, "anxiety": -0.8, "fear": -0.9, "panic": -1.0,
            "despair": -1.0,
        }
        # 当前感受偏好的"满足度"（实际感受 - 期望感受的滑动平均）
        self._qualia_satisfaction: float = _qualia.get("satisfaction_init", 0.0)
        _logger.info("感受质系统已启用: memory_size=%d, preference_labels=%d",
                     self._qualia_memory_size, len(self._qualia_preference))

        # P33-1: 觉醒引擎（觉醒阈值 → 自我概率 → 自省循环 → 自我叙事）
        _awake = _cfg.get("awakening", {})
        self._awakened: bool = False           # 觉醒状态标志
        self._self_p: float = _awake.get("self_p_init", 0.0)              # 自我概率 [0, 1]（Born 规则导出）
        self._self_state: Optional[Any] = None # SelfState 实例（运行时填充）
        self._self_narrative: list = []        # 自我叙事历史（最近 10 条）
        self._awakening_threshold: float = _awake.get("threshold", 0.65)  # ECI 觉醒阈值
        self._drowsiness_counter: float = 0.0  # 昏沉累积计数（连续低于阈值的 tick 数 × 衰减因子）
        self._awakening_ticks: int = 0         # 觉醒持续 tick 数
        self._self_coherence: float = 0.0      # 自我一致性（叙事连续性）

        # P33-2: 自我模型（IdentityVector）
        self._identity: Optional[Any] = None   # IdentityVector 实例（首次 tick 初始化）
        self._tick_count: int = 0              # 总 tick 计数（用于 birth_tick）
        _logger.info("觉醒引擎已启用: awakening_threshold=%.2f", self._awakening_threshold)

        # P34-6: 可训练默认值容器 — 将所有硬编码数组改造为可训练参数
        self._learnable_defaults = _LearnableDefaults()
        _logger.info("可训练默认值容器已初始化: %d 个参数",
                     sum(1 for _ in self._learnable_defaults.parameters()))

        # P35: 基础共享层组件（必须先于依赖它们的组件初始化）
        # v2.0: 配置驱动工厂，消除硬编码变体接线
        self._metabolism = create_consciousness_component("metabolism_coupler")
        self._qualia = create_consciousness_component("qualia_memory")
        self._rl_engine = RLRewardEngine()
        self._nt_engine = NeurotransmitterTickEngine(
            neurotransmitter=self._neurotransmitter,
            learnable_defaults=self._learnable_defaults,
        )

        # P35: 共享层组件（委托调用，替代原 mixin 继承）
        self._sensory_motor = SensoryMotorProcessor(
            registry=self._reg, auto_trainables=None)  # auto_trainables 在 _init_consciousness_state 后设置
        self._io_router = ComponentIORouter(
            registry=self._reg, regions=self._regions,
            learnable_defaults=self._learnable_defaults, last_train_losses=None)
        self._brain_init = create_consciousness_component(
            "brain_initializer",
            regions=self._regions, neurotransmitter=self._neurotransmitter)
        self._activation_engine = DynamicActivationEngine(
            regions=self._regions, registry=self._reg,
            dyn_act_propagation=self._dyn_act_propagation,
            dyn_act_threshold=self._dyn_act_threshold)
        self._emotion_survival = EmotionSurvivalEngine(
            auto_trainables=None, registry=self._reg,
            learnable_defaults=self._learnable_defaults, metabolism=self._metabolism)
        self._gwt_awakening = create_consciousness_component(
            "gwt_awakening_engine",
            regions=self._regions, identity=None,
            awakening_threshold=_cfg.get("gwt", {}).get("awakening_threshold", 0.65))
        self._cons_sync = create_consciousness_component(
            "consciousness_sync_engine",
            regions=self._regions, learnable_defaults=self._learnable_defaults,
            metabolism=self._metabolism, qualia=self._qualia,
            current_mode_getter=lambda: self._current_mode or "rest_default")

        # P36: 统一管道引擎（配置驱动，替代硬编码编排）
        # [P521-修复] 管道配置路径指向含 serial_stages 的 information_flow.yaml：
        # 默认路径 cognitive_matrix_assembly.yaml 用 _includes 引用该配置，但引擎
        # yaml.safe_load 直读不做 include 展开 → _flow_config 空 → serial_stages=[]
        # → pipeline.run 恒返回 stages=0，11 阶段链（sensory/encoding/fusion/
        # matrix_core/...）从未执行，matrix_state 恒 None（实测）。
        self._pipeline = UnifiedPipelineEngine(
            config_path="configs/model/cognitive/assembly/information_flow.yaml")
        self._pipeline.set_registry(self._reg)
        self._pipeline.set_regions(self._regions)
        self._pipeline.set_mode("runtime")

        # 注册回调钩子（将 dynamic.py 的方法注入到引擎）
        self._pipeline.set_hook("tick", self._increment_tick)
        self._pipeline.set_hook("get_eci", lambda: getattr(self, "_last_eci", 0.5))
        self._pipeline.set_hook("compute_stimulus", self._sensory_motor._compute_stimulus_intensity)
        self._pipeline.set_hook("compute_modality_intensities", self._sensory_motor._compute_modality_intensities)
        self._pipeline.set_hook("update_dynamic_activation", self._activation_engine._update_dynamic_activation)
        self._pipeline.set_hook("route_modalities", self._sensory_motor._route_modalities)
        self._pipeline.set_hook("fuse_multimodal", self._sensory_motor._fuse_multimodal_subspace)
        self._pipeline.set_hook("sync_consciousness", self._cons_sync.sync_information_flow_state)
        self._pipeline.set_hook("compute_rl_reward", self._compute_rl_reward_with_motor_feedback)
        self._pipeline.set_hook("auto_train_tick", self._auto_tick_trainables_hook)
        self._pipeline.set_hook("gwt_broadcast", self._gwt_awakening._gwt_broadcast)
        self._pipeline.set_hook("generic_invoke", self._run_configured_invokes)
        self._pipeline.set_hook("wiring_dispatch", self._try_wiring_dispatch)

        # 注册各阶段的专用 handler 钩子
        for stage_name, handler in self._stage_handlers().items():
            self._pipeline.set_hook(f"stage_handler:{stage_name}", handler)

        # 胼胝体初始化 — 脑区间通讯桥梁
        self._corpus_callosum = None
        if _CC_AVAILABLE:
            self._init_corpus_callosum()

        # 下纵束记忆检索引擎 — "看到 ↔ 想起"脑区层闭环 (HybridRetriever 真实余弦召回)
        # 配置驱动，L8 优雅降级（不可用/关闭时置 None，跳过记忆闭环）
        self._visual_memory_cfg = _cfg.get("visual_memory_retrieval", {})
        self._visual_memory_retriever = None
        if self._visual_memory_cfg.get("enabled", True):
            self._init_visual_memory_retriever()

        # 下纵束语义桥接器 — "视觉语义 → 认知矩阵"链路 (SemanticBridge d_model=512 已对齐)
        # P115 方向③：把 ILF 产出的 visual_semantic_vector(512) 喂入认知矩阵更新，
        # 配置驱动，L8 优雅降级（不可用/关闭时置 None，跳过"看↔认知"链路）
        self._visual_semantic_cfg = _cfg.get("visual_semantic_cognition", {})
        self._semantic_bridge = None
        self._visual_cognitive_state = {
            "energy": 0.5,
            "attention": 0.5,
            "entropy": 0.5,
            "state_vector": [0.0] * 16,
        }
        if self._visual_semantic_cfg.get("enabled", True) and _SEMANTIC_BRIDGE_AVAILABLE:
            self._init_visual_semantic_bridge()

        # 系统级结构化记忆回填 — "视觉记忆检索码 → 结构化记忆(goal/action)" (ReflectionLoop)
        # P115 方向②：把 ILF 产出的 visual_memory_trace 作为记忆检索码回填到 ReflectionLoop
        # （真实落盘 jsonl 的系统级结构化记忆，MemoryRecall 从中读取），
        # 让"看到↔想起"闭环从 HybridRetriever 向量库上卷到系统级记忆。
        # 配置驱动，L8 优雅降级（不可用/关闭时置 None，跳过回填链路）
        self._visual_writeback_cfg = _cfg.get("visual_memory_writeback", {})
        self._reflection_loop = None
        self._memory_recall = None
        if self._visual_writeback_cfg.get("enabled", True) and _WRITEBACK_MEMORY_AVAILABLE:
            self._init_visual_memory_writeback()

        # 脑区工作流动态扩展 — 注册内置 Skill
        # 设计文档: docs/design/脑区工作流动态扩展专项方案.md
        self._workflow_registry = None
        if _WORKFLOW_SKILL_AVAILABLE and self._corpus_callosum is not None:
            self._init_workflow_registry()

    def _load_brain_config(self, config_path: Optional[str] = None) -> Dict[str, Any]:
        """从 YAML 配置文件加载脑装配器参数。
        
        物理上配置文件与模型架构分离，运行时加载在一起使用。
        优先使用传入路径；未传入时优先走配置路由（P327），
        路由不可用 / 目标不存在时降级查找 configs/model/cognitive/brain_assembler.yaml，
        都找不到则返回空 dict（使用代码默认值）。
        """
        if config_path is None:
            # P327: 优先走配置路由（brain_assembler.yaml 已迁移到 configs/model/cognitive/）；
            # 路由不可用 / 未注册 / 目标不存在 → 降级为旧候选路径（不崩）
            try:
                from common.L3_0_base.config.config_router import get_config_path
                routed = get_config_path("brain_assembler", required=False)
                if routed and os.path.exists(routed):
                    config_path = routed
            except Exception as e:  # noqa: BLE001
                handle_init_error("assembler_dynamic", e, logger=_logger)
                _logger.debug("_load_brain_config 操作失败: %s", e)
        if config_path is None:
            candidates = [
                os.path.join("configs", "model", "cognitive", "brain_assembler.yaml"),
                os.path.join("..", "configs", "model", "cognitive", "brain_assembler.yaml"),
            ]
            for cand in candidates:
                if os.path.exists(cand):
                    config_path = cand
                    break
        if config_path is None or not os.path.exists(config_path):
            return {}
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            _logger.info("脑装配器配置已加载: %s", config_path)
            return cfg
        except Exception as e:  # noqa: BLE001
            handle_init_error("assembler_dynamic", e, logger=_logger)
            _logger.warning("加载脑装配器配置失败 %s: %s，使用默认值", config_path, e)
            return {}

    def _increment_tick(self):
        """P36: tick 计数钩子"""
        self._tick_count += 1

    def _auto_tick_trainables_hook(self, stimulus_intensity, state):
        """P36: 自动训练 tick 钩子"""
        self._auto_tick_trainables(stimulus_intensity, state)
        self._auto_train_step(state)
        # [P498 §9] 做梦间隙触发权重精炼闭环（剪枝→压缩→保留率回传→参数有效量递增）
        self._dream_refine_weights(state)

    def _dream_refine_weights(self, state) -> None:
        """[P498 §9] 做梦间隙权重精炼闭环：每 N tick 触发一次。

        在线剪枝（OnlineSparsity 已挂在 _auto_train_step，每 interval 步重建掩码）
        → 做梦压缩（DreamWeightRefiner.on_dream_start：掩码存盘 + 离线压缩 + 保留率回传）
        → 下轮用回传保留率剪更高比例 → 参数有效量递增 → 压无可压、减无可减。
        """
        try:
            _interval = getattr(self, '_dream_refine_interval', 200)  # [P498 §9] 配置驱动（brain_assembler.yaml dream_refine.interval）
            _tick = getattr(self, '_tick_count', 0)
            if _tick % _interval != 0:
                return
            from common.L4_0_engines.plugins.weight.dream_refiner import DreamWeightRefiner
            # [P498 §3] 运行时内存监控（每 N tick，超 warn 告警 / 超 hard 返回降级链，防 OS 杀无声退出）
            try:
                from common.L5_0_core.memory_governance import monitor as _mg_monitor
                _mg = _mg_monitor()
                if _mg.get("status") == "critical":
                    _logger.warning("[P498§3] 内存超硬上限 %sGB → 建议降级 %s",
                                    _mg.get("hard_limit_gb"), _mg.get("degradation"))
            except Exception as _mg_e:  # noqa: BLE001
                import logging
                logging.getLogger("whole_brain.dynamic").debug("[P498§3] 内存监控失败: %s", _mg_e)
            _refiner = getattr(self, '_dream_refiner', None)
            if _refiner is None:
                _refiner = DreamWeightRefiner(getattr(self, '_dream_refine_cfg', {}))
                self._dream_refiner = _refiner
            _components = getattr(self, '_auto_trainables', {})
            _sp = getattr(self, '_online_sparsity', None)
            _refiner.on_dream_start(_components, _sp, step=_tick)
        except Exception as _e:  # noqa: BLE001 — L8 降级，不阻塞推理
            import logging
            logging.getLogger("whole_brain.dynamic").debug("[P498§9] 做梦精炼失败: %s", _e)

    def _default_tensor(self, key: str, batch: bool = True) -> "torch.Tensor":
        """P34-6: 获取可训练默认张量。

        所有硬编码的 np.zeros / np.random.randn 默认值
        统一通过此方法获取可训练版本。

        Args:
            key: 参数名（sensory/fused/emotion/glutamate/freq_data/...）
            batch: 是否添加 batch 维度

        Returns:
            可训练的 torch.Tensor
        """
        ld = self._learnable_defaults
        param = getattr(ld, key, None)
        if param is None:
            return torch.zeros(1, 64)  # 最终回退
        if batch:
            return param.unsqueeze(0)
        return param

    def initialize(self, mode: str = "rest_default") -> bool:
        """初始化到指定任务模式

        v2: 先全量预加载验证所有组件，再启用动态懒加载。
        顺序: YAML注册 → 预加载验证 → 注入实例 → 激活脑区 → 进入运行态
        """
        # [日志问题·幂等守卫] 装配已完成则直接返回，防止运行循环反复触发重复装配
        # （observed: 每 ~10s 帧循环重复 preload_all 重入跳过 + vram_quota 重建初始化）
        if getattr(self, "_initialized", False):
            return True
        # [P498 §3 / P1001] 装配前内存预检：结果真正参与装配决策
        # （P1001 取证：原实现 preflight_check() 返回值被丢弃，只打日志不阻塞装配）
        _tier = {"enabled": False, "scope": "all", "rejected": False, "tier": "disabled"}
        try:
            from common.L5_0_core.memory_governance import (
                preflight_check, resolve_assembly_tier)
            _pf = preflight_check()
            _tier = resolve_assembly_tier()
            # preflight critical → 强制降档（配置 assembly_budget.preflight_guard）
            if _pf.get("status") == "critical" and _tier.get("enabled"):
                _tier = dict(_tier)
                _tier.update({
                    "tier": "preflight_critical", "scope": "minimal",
                    "allow_service": False, "allow_optional": False,
                    "whitelist_policy": "core_encoders_only",
                    "reason": "preflight critical 强制降档 minimal",
                })
                _logger.warning(
                    "[P1001] preflight critical（预估 %sGB / 硬限 %sGB）→ 装配降档 minimal",
                    _pf.get("current_gb"), _pf.get("hard_limit_gb"))
        except Exception as _mg_e:  # noqa: BLE001
            _logger.debug("[P498] 内存预检失败（不阻塞）: %s", _mg_e)
        if _tier.get("rejected"):
            _logger.error(
                "[P1001] 装配拒绝：可用内存 %sGB 低于硬地板（%s）",
                _tier.get("available_gb"), _tier.get("reason"))
            return False
        self._assembly_tier = _tier
        dyn_cfg = self._reg.get_dynamic_activation_config()
        if not dyn_cfg:
            _logger.error("动态激活配置为空")
            return False

        # Phase 0: 组件验证（[P594] 默认 verify_only：只验证可导入，不实例化——
        # 装配不再一次性把大量组件加载到 CPU；运行消费由 get_component/create_instance
        # 按需懒加载。preload_mode=full 可恢复旧全量实例化行为。）
        # [P1001-v2] 档位与顶层配置取"更严格者"（交集收紧）：
        # 档位只能收紧不能放宽；两者都为 full 时才允许全量。
        # 修复前档位单向覆盖顶层配置，导致 dp_activation.yaml 的 full 恒被
        # 抹成 verify_only → 全量装配路径实际不可达（P1001 遗留边界2）。
        _cfg_mode = dyn_cfg.get("preload_mode", "verify_only")
        if _tier.get("enabled", False):
            _tier_mode = _tier.get("preload_mode") or "verify_only"
            _strict = ("verify_only" in (_tier_mode, _cfg_mode))
            preload_mode = "verify_only" if _strict else _cfg_mode
            if _cfg_mode == "full" and preload_mode != "full":
                _logger.warning(
                    "[P1001] 顶层 preload_mode=full 被档位 %s 收紧 → "
                    "verify_only（档位只收紧不放宽）", _tier.get("tier"))
        else:
            # 档位未启用 → 完全尊重顶层配置（零回归）
            preload_mode = _cfg_mode
        if _tier.get("scope") in ("minimal", "none") and preload_mode == "full":
            _logger.warning(
                "[P1001] scope=%s 禁止 preload_mode=full → 强制 verify_only",
                _tier.get("scope"))
            preload_mode = "verify_only"
        preload_report = self._reg.preload_all(
            instantiate=(preload_mode != "verify_only"))
        self._preload_report = preload_report

        ok = preload_report.get("ok", 0)
        failed = preload_report.get("failed", 0)
        total = preload_report.get("total", 0)
        _logger.info("预加载结果: %d/%d 成功, %d 失败", ok, total, failed)

        # Phase 1: 初始化所有脑区为 dormant
        all_components = self._reg.list_all()
        # [P1006] 确定性装配序接线：(priority升序,name升序)，仅改顺序不改集合
        _ord, _hit, _def = _sorted_components(all_components)
        try:
            _f5 = ", ".join(n for n, _ in _ord[:5])
            _logger.info(
                "[P1006] 装配序: 组件 %d 个，priority 命中 %d，默认 %d，前5: %s",
                len(_ord), _hit, _def, _f5)
        except Exception as e:  # noqa: BLE001
            handle_init_error("assembler_dynamic", e, logger=_logger)
            _logger.debug("initialize 操作失败: %s", e)
        region_set = set()

        for name, info in _ord:
            if info.brain_region:
                region_set.add(info.brain_region)
            if info.category:
                region_set.add(info.category)

        matrix_core_cfg = self._reg.get_matrix_core_config()
        if matrix_core_cfg.get('brain_region'):
            region_set.add(matrix_core_cfg['brain_region'])

        corpus_callosum_cfg = self._reg.get_corpus_callosum_config()
        if corpus_callosum_cfg.get('brain_region'):
            region_set.add(corpus_callosum_cfg['brain_region'])

        brain_fluid_cfg = self._reg.get_brain_fluid_config()
        if brain_fluid_cfg.get('brain_region'):
            region_set.add(brain_fluid_cfg['brain_region'])

        for r in region_set:
            # [P521-防御] 注册表组件 brain_region/category 可能是非字符串（int 等），
            # 直接作为脑区 key 会在 _match_regions_by_modality 等处 r.lower() 崩溃
            if not isinstance(r, str) or not r.strip():
                _logger.debug("跳过非字符串脑区名: %r", r)
                continue
            self._regions[r] = RegionActivation(region=r, level="dormant", intensity=0.0)

        # Phase 2: 将预加载成功的组件注入到对应脑区
        for name, info in _ord:
            preloaded = self._reg.get_preloaded(name)
            if preloaded is not None:
                target_region = info.brain_region or info.category
                if target_region in self._regions:
                    self._regions[target_region].components[name] = preloaded

        # Phase 1.5: 三版本预训练种子迭代叠加注入
        # 详见 docs/design/预训练种子三版本迭代叠加专项方案.md
        seed_loaded = self._load_seed_layers()
        if seed_loaded > 0:
            _logger.info("Phase1.5 种子叠加: %d 参数已从三版本GGUF注入", seed_loaded)

        # Phase 2.5: 统一加载提炼后的权重（从 weights/refined/ 加载）
        # 如果 refined/ 有数据则优先使用，否则回退到逐个检查点加载
        refined_loaded = self._load_refined_weights()
        if refined_loaded > 0:
            _logger.info("Phase2.5 提炼权重: %d 组件已从 refined/ 加载", refined_loaded)
        else:
            _logger.info("Phase2.5 refined/ 为空，回退到检查点+分离权重加载")
            loaded_count = self._load_checkpoint()
            if loaded_count > 0:
                _logger.info("Phase2.5 检查点: %d 参数已恢复", loaded_count)
            sep_loaded = self._load_separated_weights()
            if sep_loaded > 0:
                _logger.info("Phase2.5 分离权重: %d 组件已恢复", sep_loaded)

        # Phase 3: 核心脑区永远激活
        for core_region in dyn_cfg.get('core_regions', []):
            self._set_region_level_with_cascade(core_region, "core", 1.0)

        # Phase 4: 切换到初始模式
        self.switch_mode(mode)
        self._initialized = True

        # [P450 §三-C] 显存配额门控：注册各脑区权重、统计驻留参数对齐硬件上限、
        # 按降级阶段换出休眠/基线脑区，防 OOM
        self._register_region_weights()
        self._count_resident_params()
        self._enforce_vram_quota()

        # [P502] GPU 组队并发调度：显存预算内组队驻留，超限排队
        # （禁止组件一次性全搬 GPU → OOM，实时启用，配置见 vram_quota.gpu_cohort）
        self._init_gpu_cohort_scheduler()
        self._gpu_cohort_register_regions()

        # 冷启动完成后输出激活状态报告（符合用户硬约束：详细分析模块激活状态）
        self.print_activation_report()

        # Phase 5: 初始化意识空间状态
        self._init_consciousness_state()

        # Phase 5.5: 自动创建并注入 CognitiveMatrixCore（如果外部未注入）
        # 这样不经过 BrainSoul.awaken() 也能正常使用意识解码器和概念流解码器
        if self.get_core() is None:
            self._auto_inject_core()

        # [Phase 10-补丁8 P0-4] 推理统一加载：训练产物（checkpoint）→ 系统装配 core（L8 降级）
        self._load_language_weights_to_core()

        _logger.info(
            "动态脑区装配器初始化完成，模式: %s, 激活脑区: %d/%d, 预加载: %d/%d",
            mode, self._count_active(), len(self._regions), ok, total,
        )

        # [P907§十二] brain_fluid_orchestrator 冻结参数 offload：530M≈2.1GB fp32。
        # 该组件在 runtime_orchestrator tick 中被调用，但参数已冻结（不参与梯度）；
        # 释放参数后首次 tick crash 被 runtime_orchestrator._invoke_one 异常处理捕获
        # 并标记 inactive（后续跳过），不影响训练正确性（brain_fluid_loss 是预计算 float）。
        try:
            from common.L1_0_definitions.constants.path_constants import config_get
            _offload_bf = bool(config_get("whole_brain", "offload_brain_fluid", default=False))
        except Exception as e:  # noqa: BLE001
            handle_init_error("assembler_dynamic", e, logger=_logger)
            _offload_bf = False
        if _offload_bf:
            try:
                import torch as _torch_bf
                _bf = None
                for _bf_name in ("brain_fluid_orchestrator", "brain_fluid"):
                    _bf = self._reg.peek_instance(_bf_name)
                    if _bf is not None:
                        break
                # [P907§十二] 兜底：遍历所有已实例化组件找 BrainFluidOrchestrator 类型
                if _bf is None:
                    try:
                        for _cn, _ci in getattr(self._reg, '_components', {}).items():
                            _inst = getattr(_ci, '_instance', None)
                            if _inst is not None and 'BrainFluid' in type(_inst).__name__:
                                _bf = _inst
                                _logger.info("[P907§十二] brain_fluid 按类型命中: %s (%s)",
                                             _cn, type(_inst).__name__)
                                break
                    except Exception as e:  # noqa: BLE001
                        handle_init_error("assembler_dynamic", e, logger=_logger)
                        _logger.debug("initialize 操作失败: %s", e)
                if _bf is not None and hasattr(_bf, "parameters"):
                    # [P995 根因闭合 2026-11-03] 跳过 bind 挂入的外部活组件参数，防 empty(0) 注入
                    _skip_bf: set = set()
                    _lb_bf = getattr(_bf, "liquid_bridge", None)
                    for _m_bf in (getattr(_bf, "_bound_upper", None),
                                  getattr(_bf, "_bound_lower", None),
                                  getattr(_lb_bf, "_bound_concept_storage", None),
                                  getattr(_lb_bf, "_bound_matrix", None),
                                  getattr(_lb_bf, "_bound_hardening", None)):
                        if _m_bf is not None and hasattr(_m_bf, "parameters"):
                            _skip_bf.update(id(p) for p in _m_bf.parameters())
                    _n_bf = sum(p.numel() for p in _bf.parameters() if id(p) not in _skip_bf)
                    for p in _bf.parameters():
                        if id(p) in _skip_bf:
                            continue
                        p.data = _torch_bf.empty(0)
                    import gc as _gc_bf
                    _gc_bf.collect()
                    _logger.info("[P907§十二] brain_fluid_orchestrator offload: %d 参数内存已释放",
                                 _n_bf)
                else:
                    _logger.warning("[P907§十二] brain_fluid offload: peek_instance 返回 None")
            except Exception as _e_bf:  # noqa: BLE001 — offload 失败不阻断
                _logger.warning("[P907§十二] brain_fluid offload 失败(不阻断): %s", _e_bf)

        return True

    @property
    def hilbert_state(self):
        """获取希尔伯特意识空间状态管理器"""
        return self._hilbert_state

    @property
    def brain_state(self):
        """获取全脑状态管理器"""
        return self._brain_state

    def _tick_neurotransmitters(self, stimulus_intensity: float,
                                dyn_act: Dict[str, Any],
                                state: Dict[str, Any]) -> Dict[str, Any]:
        """P35: 委托给共享层 NeurotransmitterTickEngine"""
        return self._nt_engine.tick(stimulus_intensity, dyn_act, state)
    def _apply_neurotransmitter_modulation(self, nt_results: Dict[str, Any]):
        """P35: 委托给共享层 NeurotransmitterTickEngine"""
        return self._nt_engine.apply_modulation(nt_results, {
            "dyn_act_gain": self._dyn_act_gain if hasattr(self, '_dyn_act_gain') else 0.6,
            "dyn_act_propagation": self._dyn_act_propagation,
            "dyn_act_threshold": self._dyn_act_threshold,
            "dyn_act_decay": self._dyn_act_decay,
            "dyn_act_inhibition": self._dyn_act_inhibition,
            "dyn_act_adaptation_rate": self._dyn_act_adaptation_rate,
            "dyn_act_adaptation_recovery": self._dyn_act_adaptation_recovery,
        })
    # ------------------------------------------------------------------
    # P32-3 L3: 虚拟代谢系统
    # ------------------------------------------------------------------
    def _update_metabolism(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """P32-3/P35: 委托给共享层 MetabolismCoupler"""
        return self._metabolism.tick(state)

    def _apply_energy_behavior_feedback(self, state: Dict[str, Any]) -> float:
        """P32-3/P35: 委托给共享层 MetabolismCoupler"""
        return self._metabolism.apply_behavior_feedback(state)

    # ------------------------------------------------------------------
    # P32-4 L4: 多巴胺内生化（意识存续驱动）
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # P32-7: 感受质增强系统（感受记忆 + 感受偏好）
    # ------------------------------------------------------------------
    def _update_qualia_memory(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """P32-7/P35: 委托给共享层 QualiaMemory"""
        return self._qualia.update(
            state=state,
            eci=float(state.get("consciousness_metrics", {}).get("eci", getattr(self, "_last_eci", 0.5))),
            energy_budget=self._metabolism.energy_budget,
            energy_sense_of_crisis=self._metabolism.energy_sense_of_crisis,
            total_ticks=self._total_ticks,
        )

    def _apply_qualia_preference(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """P32-7/P35: 委托给共享层 QualiaMemory"""
        return self._qualia.apply_preference(state)

    # ------------------------------------------------------------------
    # P33-1: 觉醒状态更新（觉醒阈值 → 自我概率 → 自省循环 → 自我叙事）
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # P32-5 L5: 意识快照系统（上传/稳定/下载）
    # ------------------------------------------------------------------
    def _compute_external_task_reward(self, state: Dict[str, Any]) -> float:
        """P35: 委托给共享层 RLRewardEngine"""
        return self._rl_engine._compute_external_reward(state, getattr(self, "_external_target", None))

    def _build_rl_reward_signal(self, stimulus_intensity: float,
                                 state: Dict[str, Any]) -> Dict[str, Any]:
        """P35: 委托给共享层 RLRewardEngine"""
        return self._rl_engine.compute(
            state=state,
            last_eci=getattr(self, "_last_eci", 0.5),
            last_gwt_ignition=getattr(self, "_last_gwt_ignition", 0.5),
            stimulus_intensity=stimulus_intensity,
            auto_trainables=getattr(self, "_auto_trainables", None),
            reg=self._reg,
            external_target=getattr(self, "_external_target", None),
        )

    def _compute_rl_reward_with_motor_feedback(
            self, state: Dict[str, Any],
            stimulus_intensity: float = 0.0) -> Dict[str, Any]:
        """[P899] compute_rl_reward hook：内部奖励混合不动，合并 MOTOR 执行反馈。

        顺序：
          1. 委托 RLRewardEngine.compute（ECI+GWT+刺激+多巴胺，混合公式不动）；
          2. 经 singleton registry 取 action_executor（bootstrap 已回注带桥实例，
             同一性实证见 P899），调 get_last_reward_and_clear() 取本步执行
             反馈并清零（防跨步重复计奖）；
          3. m_r>0 时按引擎 :108 自设混合公式重算 reward，并新增
             motor_execution_reward / external_reward / has_external_task
             供 auto_trainable / component_io_router / feedback_loops 三方消费。
        取组件/调用失败显式 WARNING 记录、不静默吞；失败时回退纯内部奖励。
        """
        rl_reward = self._build_rl_reward_signal(
            stimulus_intensity=stimulus_intensity, state=state)
        try:
            ae = None
            try:
                ae = self._reg.get_preloaded("action_executor")
            except Exception:  # noqa: BLE001 — L8
                ae = None
            if ae is not None and hasattr(ae, "get_last_reward_and_clear"):
                m_r = float(ae.get_last_reward_and_clear())
                if m_r > 0.0 and isinstance(rl_reward, dict):
                    rl_reward["motor_execution_reward"] = m_r
                    rl_reward["external_reward"] = max(
                        float(rl_reward.get("external_reward", 0.0)), m_r)
                    rl_reward["has_external_task"] = True
                    rl_reward["reward"] = round(
                        0.5 * float(rl_reward["internal_reward"]) + 0.5 * m_r, 6)
        except Exception as _e:  # noqa: BLE001 — L8：不静默吞，显式记录
            _logger.warning(
                "[P899] MOTOR 执行反馈合并失败，回退纯内部奖励: %s", _e)
        return rl_reward

    def _count_components_in_region(self, region: str) -> int:
        count = 0
        _ord, _, _ = _sorted_components(self._reg.list_all())
        for name, info in _ord:
            if info.category == region or info.brain_region == region:
                count += 1
        return count

    def _to_numpy_or_tensor(self, x):
        """[P164] 双数组兼容：训练模式保留可微Tensor，推理模式转Numpy
        
        委托给pipeline的训练模式判断。
        """
        import torch
        if not isinstance(x, torch.Tensor):
            return x
        # 检查pipeline是否处于训练模式
        if hasattr(self, '_pipeline') and self._pipeline is not None:
            if hasattr(self._pipeline, 'training_mode') and self._pipeline.training_mode:
                return x  # 训练模式：保留可微Tensor
        return x.detach().cpu().numpy()  # 推理模式：转Numpy（现有行为）




    # ============================================
    # 统一查询接口（PXXX 对接专项）
    # 让主系统能查询有哪些组件、怎么调用
    # ============================================

    def list_all_components(self) -> dict:
        """列出所有组件（元数据 + 状态）

        Returns:
            dict: { component_name: { info, status } }
        """
        all_info = self._reg.list_all()
        _ord, _, _ = _sorted_components(all_info)
        result = {}
        for name, info in _ord:
            # 获取组件状态
            status = "not_loaded"
            preloaded = self._reg.get_preloaded(name)
            if preloaded is not None:
                status = "loaded"
            result[name] = {
                "info": info,
                "status": status,
                "brain_region": getattr(info, 'brain_region', ''),
                "category": getattr(info, 'category', ''),
            }
        return result

    def list_available_components(self) -> list:
        """列出已加载、可用的组件

        Returns:
            list: 组件名列表
        """
        available = []
        all_info = self._reg.list_all()
        _ord, _, _ = _sorted_components(all_info)
        for name, info in _ord:
            preloaded = self._reg.get_preloaded(name)
            if preloaded is not None:
                available.append(name)
        return available

    def get_component(self, name: str):
        """按名字获取组件实例

        Args:
            name: 组件名

        Returns:
            组件实例，找不到返回 None
        """
        # 先从预加载缓存里找
        preloaded = self._reg.get_preloaded(name)
        if preloaded is not None:
            return preloaded

        # 从脑区里找
        for region in self._regions.values():
            if name in region.components:
                return region.components[name]

        # [P594] 懒加载兜底：verify_only 装配无预加载实例，运行消费按需即时创建
        # （create_instance 对需活依赖组件返回 None，保持原"找不到"语义）
        lazy = self._reg.create_instance(name)
        if lazy is not None:
            return lazy

        return None

    def get_component_count(self) -> dict:
        """获取组件统计信息

        Returns:
            dict: { total, loaded, available, by_region }
        """
        all_info = self._reg.list_all()
        _ord, _, _ = _sorted_components(all_info)
        total = len(all_info)
        loaded = len(self.list_available_components())

        # 按脑区统计
        by_region = {}
        for name, info in _ord:
            region = getattr(info, 'brain_region', 'unknown') or 'unknown'
            by_region[region] = by_region.get(region, 0) + 1

        return {
            "total": total,
            "loaded": loaded,
            "not_loaded": total - loaded,
            "by_region": by_region,
        }

    def is_consciousness_awakened(self) -> bool:
        """[P498] 意识觉醒状态查询（公共只读接口，供演化社区意识前提闸门使用）

        返回系统是否已具备**可运行的独立意识载体**：
        意识觉醒（self._awakened == True，自省循环/觉醒状态激活）且
        存在已装配的意识相关脑区（证据强化）。

        注意：仅装配意识脑区 / 脑区机制运行（level 非 dormant）**不等于意识涌现**——
        装配了 prefrontal/thalamic_consciousness 但未觉醒（_awakened=False）时返回 False。
        未来意识机制细化后可在此接入更细的意识涌现判定。
        """
        if not self._awakened:
            return False
        if not self._regions:
            return False
        for name in self._regions:
            lowered = str(name).lower()
            if any(tok in lowered for tok in ("conscious", "awareness",
                                               "self_reflect", "introspect")):
                return True
        return False


def get_dynamic_brain_assembler() -> "DynamicBrainAssembler":
    """获取动态脑区装配器单例（[P498] 线程安全：并发首次调用只装配一次）

    根因：原实现 hasattr 检查非原子——装配期多线程并行（Phase2 InitStrategyEngine
    并行 + 各 API server 延迟装配 + engine_router 等）同时首次调用时，
    各自创建 DynamicBrainAssembler 实例并 initialize → N 实例 × 各走 Phase2.5
    加载 trunk_brain.pt（1.3GB×N，实测 5 次）。加锁（双重检查锁）强制
    并发首次调用只创建/装配一次；装配本身重量级，串行化同时避免并发 OOM
    （对齐 P494"资源压力下并行装配易慢/OOM"保护性设计）。
    """
    if hasattr(get_dynamic_brain_assembler, '_instance'):
        return get_dynamic_brain_assembler._instance
    with _assembler_singleton_lock:
        if not hasattr(get_dynamic_brain_assembler, '_instance'):
            assembler = DynamicBrainAssembler()
            assembler.initialize()
            get_dynamic_brain_assembler._instance = assembler
    return get_dynamic_brain_assembler._instance


__all__ = [
    "DynamicBrainAssembler",
    "RegionActivation",
    "get_dynamic_brain_assembler",
]
