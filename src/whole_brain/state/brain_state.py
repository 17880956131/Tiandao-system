# -*- coding: utf-8 -*-
"""
whole_brain.state.brain_state — 全脑状态统一管理

管理 22 脑区的全局状态，包括：
  - 各脑区激活状态
  - 工作记忆缓存
  - 反馈回路信号
  - 全脑同步状态

物理实现在 common/ 各层，本模块是魂层状态编排器。

内核填充记录：
  - 2026-07-15: 创建全脑状态管理器（T1.2）
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from whole_brain.state.slot_mixin import BrainStateSlotMixin, TYPE_CHECKING
import logging
import time

logger = logging.getLogger("BrainState")

# MEM1 参照专项（2026-08-30）：结构化工作记忆类型
# 延迟导入避免循环依赖，运行时通过 _lazy_import_working_memory() 获取
if TYPE_CHECKING:
    from common.L1_0_definitions.types.memory.working_memory_types import (
        WorkingMemorySlot,
        MemoryIntegrationResult,
    )

_working_memory_types_cache = None


def _lazy_import_working_memory():
    """延迟导入工作记忆类型，避免模块级循环依赖"""
    global _working_memory_types_cache
    if _working_memory_types_cache is not None:
        return _working_memory_types_cache
    try:
        from common.L1_0_definitions.types.memory.working_memory_types import (
            WorkingMemorySlot,
            MemoryIntegrationResult,
            compute_slot_value,
            prune_slots_by_value,
        )
        _working_memory_types_cache = (
            WorkingMemorySlot, MemoryIntegrationResult,
            compute_slot_value, prune_slots_by_value,
        )
    except ImportError as e:
        logger.warning("工作记忆类型导入失败，回退到 Dict 模式: %s", e)
        _working_memory_types_cache = (None, None, None, None)
    return _working_memory_types_cache


@dataclass
class BrainRegionState:
    """单个脑区状态

    MEM1 参照专项（2026-08-30 W2）：working_memory 从 Dict[str, Any] 升级为
    List[WorkingMemorySlot]（结构化六字段），保留 working_memory_legacy 兼容别名。
    过渡期内两者同步写入，旧代码读 legacy 不报错。
    """

    region_id: str                                   # 脑区标识（如 "BR5"）
    region_name: str                                 # 脑区名称
    active: bool = False                             # 是否激活
    activation_level: float = 0.0                    # 激活强度 [0,1]
    processing_load: float = 0.0                     # 处理负载 [0,1]
    last_update: float = 0.0                         # 最后更新时间戳
    # MEM1 W2：结构化工作记忆槽列表（六字段：goal/confirmed_facts/missing_info/failed_attempts/constraints/next_action）
    working_memory: List[Any] = field(default_factory=list)
    # MEM1 W2：向后兼容别名，旧代码写入 Dict 格式时同步到此字段
    working_memory_legacy: Dict[str, Any] = field(default_factory=dict)
    feedback_signals: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WholeBrainState:
    """全脑状态快照"""

    timestamp: float = 0.0
    regions: Dict[str, BrainRegionState] = field(default_factory=dict)
    global_synchronization: float = 0.0              # 全脑同步度 [0,1]
    consciousness_level: float = 0.0                 # 意识水平 [0,1]
    active_regions: Set[str] = field(default_factory=set)
    signal_flow: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    # P2-5: 五频段脑电波状态
    eeg_band_power: Dict[str, float] = field(default_factory=dict)
    eeg_dominant_band: str = "delta"
    consciousness_coherence: float = 0.0
    sleep_depth: float = 0.0
    default_mode_activity: float = 0.0
    cortical_wave_state: Dict[str, Any] = field(default_factory=dict)
    # P2-6: 意识验证指标
    phi_mixture: float = 0.0
    phi_geometric: float = 0.0
    phi_stochastic: float = 0.0
    phi_gaussian: float = 0.0
    eci: float = 0.0
    consciousness_level_code: str = "L0"
    consciousness_level_name: str = "无意识"
    quantum_coherence: float = 0.0
    quantum_purity: float = 0.0
    quantum_entropy: float = 0.0
    gwt_ignition: float = 0.0
    activation_ratio: float = 0.0
    composite_consciousness_score: float = 0.0


# 历史脑区列表 — 已废弃，仅作向后兼容参考
# 实际权威配置是 cognitive_matrix_assembly.yaml（22脑区129组件）
# BrainStateManager 初始化时从配置文件动态加载，不再使用此列表
BRAIN_REGIONS_21 = [
    ("BR1", "sensory_cortex"),
    ("BR2", "visual_processor"),
    ("BR3", "auditory_processor"),
    ("BR4", "multimodal_fusion"),
    ("BR5", "matrix_processors"),
    ("BR6", "language_center"),
    ("BR7", "memory_consolidator"),
    ("BR8", "emotion_regulator"),
    ("BR9", "decision_executor"),
    ("BR10", "motor_cortex"),
    ("BR11", "attention_controller"),
    ("BR12", "learning_engine"),
    ("BR13", "creativity_center"),
    ("BR14", "social_cognition"),
    ("BR15", "knowledge_graph"),
    ("BR16", "reasoning_engine"),
    ("BR17", "metacognition_system"),
    ("BR18", "reward_system"),
    ("BR19", "safety_monitor"),
    ("BR20", "communication_hub"),
    ("BR21", "dream_consolidator"),
    # dynamic_brain_assembly 扩展脑区（alignment with cognitive_matrix_assembly.yaml）
    ("BR22", "matrix_core"),
    ("BR23", "neuron_foundation"),
    ("BR24", "liquid_state_system"),
    ("BR25", "cerebellum"),
    ("BR26", "sleep_system"),
    ("BR27", "amygdala_system"),
    ("BR28", "world_model_system"),
    ("BR29", "executive_control"),
    ("BR30", "corpus_callosum"),
    ("BR31", "brain_fluid_orchestrator"),
    ("BR32", "reinforcement_system"),
    ("BR33", "decision_system"),
    ("BR34", "knowledge_memory_system"),
    ("BR35", "encoding_cortex"),
    ("BR36", "multimodal_association"),
    ("BR37", "attention_gating"),
    ("BR38", "motor_system"),
]


class BrainStateManager(BrainStateSlotMixin):
    """全脑状态管理器

    职责：
      1. 初始化和管理 22 脑区状态
      2. 管理全脑状态快照
      3. 追踪脑区间信号流
      4. 监控全脑同步度和意识水平

    注意：本管理器不执行脑区计算（前向传播等），
    那些由 DynamicBrainAssembler 装配的组件负责。
    本管理器只管理状态的存储、检索和监控。

    [T-04 技术债修复 2026-08-30] 全局单例模式：
    - 通过 get_instance() 获取全局唯一实例，避免调用方手动传入
    - 单例在首次调用时创建，后续调用返回同一实例
    - 线程安全：使用类级锁防止并发创建
    - 向后兼容：直接 BrainStateManager() 仍可创建独立实例
    """

    _instance: Optional["BrainStateManager"] = None
    _instance_lock = None  # 延迟初始化 threading.Lock

    @classmethod
    def get_instance(cls) -> "BrainStateManager":
        """获取全局单例（T-04 技术债修复）

        首次调用时创建实例并加载 memory_tiers.yaml 配置，
        后续调用返回同一实例。线程安全。

        Returns:
            BrainStateManager 全局唯一实例
        """
        if cls._instance is None:
            # 延迟初始化锁（避免模块级导入 threading）
            if cls._instance_lock is None:
                import threading
                cls._instance_lock = threading.Lock()
            with cls._instance_lock:
                # 双重检查锁定
                if cls._instance is None:
                    cls._instance = cls()
                    logger.info("BrainStateManager 全局单例已创建")
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """重置全局单例（用于测试/配置热更新）

        调用后下次 get_instance() 将创建新实例。
        """
        if cls._instance_lock is not None:
            with cls._instance_lock:
                cls._instance = None
        else:
            cls._instance = None
        logger.info("BrainStateManager 全局单例已重置")

    def __init__(self):
        self._state = WholeBrainState()
        self._history: List[WholeBrainState] = []
        self._max_history = 50

        self._name_to_id: Dict[str, str] = {}

        # 从权威配置文件动态加载脑区列表
        regions = self._load_regions_from_config()
        for i, region_name in enumerate(regions, 1):
            region_id = f"BR{i}"
            self._state.regions[region_id] = BrainRegionState(
                region_id=region_id,
                region_name=region_name,
            )
            self._name_to_id[region_name] = region_id

        logger.info("全脑状态管理器初始化: %d 脑区（从配置文件加载）", len(self._state.regions))

        # ── MEM1第二阶段：加载 memory_tiers.yaml 配置（解决配置悬空问题）──
        # 配置驱动：从 memory_tiers.yaml 加载三层记忆/价值评分/关键事实保护等配置
        # L8优雅降级：配置文件不存在/加载失败时使用默认值，不影响初始化
        self._memory_tiers_config = self._load_memory_tiers_config()
        if self._memory_tiers_config.get("memory_tiers", {}).get("enabled", False):
            self._apply_memory_tiers_config(self._memory_tiers_config)
            logger.info("memory_tiers.yaml 配置已加载并应用")
        else:
            logger.debug("memory_tiers.yaml 未启用（默认关零回归），使用默认参数")

    @staticmethod
    def _load_memory_tiers_config() -> Dict[str, Any]:
        """从 memory_tiers.yaml 加载三层记忆配置（MEM1第二阶段）

        配置文件路径：configs/model/memory/memory_tiers.yaml
        L8优雅降级：文件不存在/加载失败时返回空字典，使用默认值。
        """
        import os
        import yaml
        config_path = ""
        # [P327] 优先走配置路由（配置文件可能已迁移到子目录）；
        # 路由不可用时降级为原路径解析（L8 自护，不崩）。
        try:
            from common.L3_0_base.config.config_router import (
                get_config_path as _get_cfg)
            config_path = _get_cfg("memory_tiers", required=False) or ""
        except Exception:  # noqa: BLE001 — L8 路由不可用时走降级路径
            config_path = ""
        if not config_path:
            try:
                from common.L2_0_tools.path.manager import PathManager
                pm = PathManager()
                config_path = str(pm.get_configs_dir() / "memory" / "memory_tiers.yaml")
            except Exception:
                config_path = os.path.join(
                    os.path.dirname(__file__),
                    '..', '..', '..', 'configs', 'memory', 'memory_tiers.yaml',
                )
        try:
            if os.path.exists(config_path):
                with open(config_path, encoding="utf-8") as f:
                    return yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning("加载 memory_tiers.yaml 失败(使用默认值): %s", str(e)[:100])
        return {}

    def _apply_memory_tiers_config(self, config: Dict[str, Any]) -> None:
        """应用 memory_tiers.yaml 配置到 BrainStateManager

        将配置中的工作记忆容量、价值阈值、关键事实保护等参数应用到运行时。
        """
        mt = config.get("memory_tiers", {})
        wm = mt.get("working_memory", {})

        # 工作记忆容量配置
        self._default_max_slots = wm.get("max_slots_per_region", 20)
        self._default_value_threshold = wm.get("value_threshold", 0.15)

        # 价值驱动截断开关
        cfp = mt.get("critical_fact_protection", {})
        self._critical_fact_protection_enabled = cfp.get("enabled", True)

        # 数值漂移监控配置
        ndm = mt.get("numerical_drift_monitoring", {})
        self._drift_monitoring_enabled = ndm.get("enabled", False)
        self._drift_warning_threshold = ndm.get("thresholds", {}).get("warning_flip_rate", 0.2)
        self._drift_critical_threshold = ndm.get("thresholds", {}).get("critical_flip_rate", 0.4)

        logger.info(
            "memory_tiers 配置已应用: max_slots=%d, value_threshold=%.2f, "
            "critical_protection=%s, drift_monitoring=%s",
            self._default_max_slots, self._default_value_threshold,
            self._critical_fact_protection_enabled, self._drift_monitoring_enabled,
        )

    @staticmethod
    def _load_regions_from_config() -> List[str]:
        """从 cognitive_matrix_assembly.yaml 加载脑区列表（通过配置路由/PathManager 统一路径）"""
        import os
        import yaml
        config_path = None
        # P327 路由优先：优先经配置路由解析装配配置
        try:
            from common.L3_0_base.config.config_router import get_config_path
            routed = get_config_path("cognitive_matrix_assembly", required=False)
            if routed:
                config_path = routed
        except Exception as e:
            logger.debug("_load_regions_from_config 操作失败: %s", e)
        if config_path is None:
            # 通过 PathManager 统一解析配置路径，消灭硬编码
            try:
                from common.L2_0_tools.path.manager import PathManager
                pm = PathManager()
                config_path = str(pm.get_configs_dir() / "cognitive_matrix_assembly.yaml")
            except Exception:
                # fallback：保持原有逻辑确保兼容性
                config_path = os.path.join(
                    os.path.dirname(__file__),
                    '..', '..', '..', 'configs', 'cognitive_matrix_assembly.yaml',
                )
        meta_keys = {
            "version", "description",
            "dynamic_activation", "task_modes",
            "information_flow", "consciousness_space",
            "state_management",
        }
        try:
            with open(config_path, encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
            regions = [k for k in config.keys() if k not in meta_keys]
            if regions:
                return regions
            logger.warning("配置文件中未找到脑区定义，回退到历史列表")
        except Exception as e:
            logger.warning("加载配置文件失败: %s，回退到历史列表", e)
        # 回退：使用历史列表
        return [name for _, name in BRAIN_REGIONS_21]

    def _resolve_region_id(self, region_id: str) -> Optional[str]:
        """解析脑区标识：支持ID（BR22）和名称（matrix_core）两种格式
        遇到未知脑区时自动注册，避免警告降级为debug"""
        if region_id in self._state.regions:
            return region_id
        if region_id in self._name_to_id:
            return self._name_to_id[region_id]
        # 自动注册新脑区
        next_num = len(self._state.regions) + 1
        new_id = f"BR{next_num}"
        self._state.regions[new_id] = BrainRegionState(
            region_id=new_id,
            region_name=region_id,
        )
        self._name_to_id[region_id] = new_id
        logger.debug("自动注册新脑区: %s (%s)", new_id, region_id)
        return new_id

    @property
    def current(self) -> WholeBrainState:
        """获取当前全脑状态"""
        return self._state

    def get_region(self, region_id: str) -> Optional[BrainRegionState]:
        """获取指定脑区状态"""
        rid = self._resolve_region_id(region_id)
        if rid is None:
            return None
        return self._state.regions.get(rid)

    def update_region(
        self,
        region_id: str,
        active: bool = None,
        activation_level: float = None,
        processing_load: float = None,
        working_memory: Dict = None,
        feedback_signal: Dict = None,
    ):
        """更新脑区状态（遇到未知脑区自动注册）"""
        rid = self._resolve_region_id(region_id)
        region = self._state.regions[rid]

        if active is not None:
            region.active = active
            if active:
                self._state.active_regions.add(region_id)
            else:
                self._state.active_regions.discard(region_id)

        if activation_level is not None:
            region.activation_level = activation_level
        if processing_load is not None:
            region.processing_load = processing_load
        if working_memory is not None:
            # MEM1 W2：过渡期双写——结构化 slot 列表 + legacy Dict
            WorkingMemorySlot, _, _, _ = _lazy_import_working_memory()
            if WorkingMemorySlot is not None and isinstance(working_memory, list):
                # 已经是 slot 列表，直接赋值
                region.working_memory = working_memory
            elif isinstance(working_memory, dict):
                # 旧 Dict 格式：同步到 legacy，并尝试转换为 slot
                region.working_memory_legacy.update(working_memory)
                # 尝试从 Dict 构造一个 slot（如果包含 goal 字段）
                if "goal" in working_memory and WorkingMemorySlot is not None:
                    try:
                        slot = WorkingMemorySlot.from_dict(working_memory)
                        region.working_memory.append(slot)
                    except Exception as e:
                        logger.debug("update_region 操作失败: %s", e)  # 转换失败则只保留在 legacy
            else:
                # 其他格式，放入 legacy
                region.working_memory_legacy[str(working_memory)] = working_memory
        if feedback_signal is not None:
            region.feedback_signals.append(feedback_signal)
            # MEM1 F3：价值驱动截断（配置驱动，默认关回退 FIFO）
            # 检查是否启用价值驱动截断
            use_value_pruning = getattr(self, '_value_pruning_enabled', False)
            if use_value_pruning and len(region.feedback_signals) > 100:
                try:
                    # 按 feedback_signal 中的 importance/energy 字段评分，保留 top-50
                    scored = []
                    for sig in region.feedback_signals:
                        imp = sig.get('importance', sig.get('energy', 0.5))
                        recency = 1.0 - (len(region.feedback_signals) - region.feedback_signals.index(sig)) / max(len(region.feedback_signals), 1)
                        score = float(imp) * 0.6 + recency * 0.4
                        scored.append((score, sig))
                    scored.sort(key=lambda x: x[0], reverse=True)
                    region.feedback_signals = [s for _, s in scored[:50]]
                    logger.debug("脑区 %s feedback_signals 价值截断: %d→%d",
                                 region_id, 100, len(region.feedback_signals))
                except Exception as e:
                    # L8 降级：价值截断失败时回退 FIFO
                    logger.warning("脑区 %s 价值截断失败，回退FIFO: %s", region_id, e)
                    region.feedback_signals = region.feedback_signals[-50:]
            elif len(region.feedback_signals) > 100:
                # 默认 FIFO 截断（与原行为一致）
                region.feedback_signals = region.feedback_signals[-50:]

        region.last_update = time.time()

    def update_global_state(
        self,
        synchronization: float = None,
        consciousness_level: float = None,
        signal_flow: Dict = None,
        eeg_band_power: Dict[str, float] = None,
        eeg_dominant_band: str = None,
        consciousness_coherence: float = None,
        sleep_depth: float = None,
        default_mode_activity: float = None,
        cortical_wave_state: Dict[str, Any] = None,
        # P2-6: 意识验证指标
        phi_mixture: float = None,
        phi_geometric: float = None,
        phi_stochastic: float = None,
        phi_gaussian: float = None,
        eci: float = None,
        consciousness_level_code: str = None,
        consciousness_level_name: str = None,
        quantum_coherence: float = None,
        quantum_purity: float = None,
        quantum_entropy: float = None,
        gwt_ignition: float = None,
        activation_ratio: float = None,
        composite_consciousness_score: float = None,
    ):
        """更新全脑全局状态
        
        P2-5: 新增五频段脑电波状态参数
        P2-6: 新增意识验证指标（Φ、ECI、量子指标等）
        """
        if synchronization is not None:
            self._state.global_synchronization = synchronization
        if consciousness_level is not None:
            self._state.consciousness_level = consciousness_level
        if signal_flow is not None:
            self._state.signal_flow.update(signal_flow)
        if eeg_band_power is not None:
            self._state.eeg_band_power.update(eeg_band_power)
        if eeg_dominant_band is not None:
            self._state.eeg_dominant_band = eeg_dominant_band
        if consciousness_coherence is not None:
            self._state.consciousness_coherence = consciousness_coherence
        if sleep_depth is not None:
            self._state.sleep_depth = sleep_depth
        if default_mode_activity is not None:
            self._state.default_mode_activity = default_mode_activity
        if cortical_wave_state is not None:
            self._state.cortical_wave_state.update(cortical_wave_state)
        # P2-6: 意识验证指标
        if phi_mixture is not None:
            self._state.phi_mixture = phi_mixture
        if phi_geometric is not None:
            self._state.phi_geometric = phi_geometric
        if phi_stochastic is not None:
            self._state.phi_stochastic = phi_stochastic
        if phi_gaussian is not None:
            self._state.phi_gaussian = phi_gaussian
        if eci is not None:
            self._state.eci = eci
        if consciousness_level_code is not None:
            self._state.consciousness_level_code = consciousness_level_code
        if consciousness_level_name is not None:
            self._state.consciousness_level_name = consciousness_level_name
        if quantum_coherence is not None:
            self._state.quantum_coherence = quantum_coherence
        if quantum_purity is not None:
            self._state.quantum_purity = quantum_purity
        if quantum_entropy is not None:
            self._state.quantum_entropy = quantum_entropy
        if gwt_ignition is not None:
            self._state.gwt_ignition = gwt_ignition
        if activation_ratio is not None:
            self._state.activation_ratio = activation_ratio
        if composite_consciousness_score is not None:
            self._state.composite_consciousness_score = composite_consciousness_score
        self._state.timestamp = time.time()

    def snapshot(self) -> WholeBrainState:
        """创建全脑状态快照"""
        import copy
        snap = copy.deepcopy(self._state)
        self._history.append(snap)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]
        return snap

    def get_active_regions(self) -> Set[str]:
        """获取当前激活的脑区集合"""
        return self._state.active_regions.copy()

    def get_global_load(self) -> float:
        """获取全脑平均负载"""
        if not self._state.regions:
            return 0.0
        return sum(r.processing_load for r in self._state.regions.values()) / len(self._state.regions)

    def get_history(self, n: int = 5) -> List[WholeBrainState]:
        """获取最近n个全脑状态快照"""
        return self._history[-n:] if self._history else []

    # ──────────────────────────────────────────────────────────────────
    # MEM1 参照专项（2026-08-30）：工作记忆结构化 + 价值驱动遗忘
    # ──────────────────────────────────────────────────────────────────

    @property
    def value_pruning_enabled(self) -> bool:
        """F3/F4：价值驱动截断是否启用（配置驱动，默认关）"""
        return getattr(self, '_value_pruning_enabled', False)

    def enable_value_pruning(self, enabled: bool = True) -> None:
        """F3/F4：启用/禁用价值驱动截断

        启用后：feedback_signals 按价值评分保留 top-N，而非纯 FIFO。
        禁用后：回退到原 FIFO 行为（零回归）。
        """
        self._value_pruning_enabled = enabled
        logger.info("价值驱动截断 %s", "已启用" if enabled else "已禁用（回退FIFO）")

    def integrate_observation(self, region_id: str,
                              observation: Dict[str, Any],
                              current_goal: str = "",
                              consciousness_level: Optional[float] = None
                              ) -> Optional[Any]:
        """I2：整合新观察到工作记忆（对应 MEM1 的 (IS_t, query_t, info_t) → IS_{t+1}）

        输入：旧 slot 列表 + 新观察 + 当前目标
        输出：MemoryIntegrationResult（包含 created/modified/deleted/retained 决策）

        这是记忆整合融入信息流的核心接口。当前为规则驱动实现，
        远期可升级为 RL 训练的策略（F5 远期预留）。

        Args:
            region_id: 脑区标识
            observation: 新观察（环境反馈/工具返回/感知输入）
            current_goal: 当前目标
            consciousness_level: 意识水平

        Returns:
            MemoryIntegrationResult 或 None
        """
        WorkingMemorySlot, MemoryIntegrationResult, compute_slot_value, _ = \
            _lazy_import_working_memory()
        if WorkingMemorySlot is None or MemoryIntegrationResult is None:
            logger.warning("工作记忆类型不可用，integrate_observation 跳过")
            return None

        rid = self._resolve_region_id(region_id)
        if rid is None:
            return None
        region = self._state.regions[rid]

        if consciousness_level is None:
            consciousness_level = self._state.consciousness_level

        result = MemoryIntegrationResult(reason="规则驱动整合")

        # 规则1：如果观察包含新的事实，创建新 slot 或更新已有 slot
        obs_goal = observation.get('goal', current_goal)
        obs_facts = observation.get('facts', observation.get('confirmed_facts', {}))
        obs_missing = observation.get('missing', observation.get('missing_info', {}))
        obs_failed = observation.get('failed', observation.get('failed_attempts', []))
        obs_constraints = observation.get('constraints', {})
        obs_next = observation.get('next_action', observation.get('next', ''))

        # 查找是否已有相同 goal 的 slot
        existing_slot = None
        for slot in region.working_memory:
            if slot.goal == obs_goal:
                existing_slot = slot
                break

        if existing_slot:
            # 更新已有 slot
            updates = {}
            if obs_facts:
                existing_slot.confirmed_facts.update(obs_facts)
                updates['confirmed_facts'] = existing_slot.confirmed_facts
            if obs_missing:
                existing_slot.missing_info.update(obs_missing)
                updates['missing_info'] = existing_slot.missing_info
            if obs_failed:
                existing_slot.failed_attempts.extend(obs_failed)
                updates['failed_attempts'] = existing_slot.failed_attempts
            if obs_constraints:
                existing_slot.constraints.update(obs_constraints)
                updates['constraints'] = existing_slot.constraints
            if obs_next:
                existing_slot.next_action = obs_next
                updates['next_action'] = obs_next
            existing_slot.confirm()
            result.modified.append((existing_slot.slot_id, updates))
        else:
            # 创建新 slot
            new_slot = WorkingMemorySlot(
                goal=obs_goal,
                confirmed_facts=dict(obs_facts) if obs_facts else {},
                missing_info=dict(obs_missing) if obs_missing else {},
                failed_attempts=list(obs_failed) if obs_failed else [],
                constraints=dict(obs_constraints) if obs_constraints else {},
                next_action=obs_next,
                importance=observation.get('importance', 0.5),
            )
            new_slot.slot_id = f"slot_{int(time.time()*1000)}_{len(region.working_memory)}"
            region.working_memory.append(new_slot)
            if new_slot.goal:
                region.working_memory_legacy[new_slot.goal] = new_slot.to_dict()
            result.created.append(new_slot)

        # 规则2：低价值 slot 标记为可删除（不立即删除，返回决策供上层确认）
        for slot in region.working_memory:
            value = compute_slot_value(slot, current_goal, consciousness_level)
            if value < 0.1 and slot.slot_id not in [m[0] for m in result.modified]:
                result.deleted.append(slot.slot_id)
            elif slot not in result.created:
                result.retained.append(slot.slot_id)

        region.last_update = time.time()
        logger.debug("脑区 %s 记忆整合: %s", rid, result.summary())
        return result

    def get_working_memory_dict(self, region_id: str) -> Dict[str, Any]:
        """W2 兼容：获取指定脑区的工作记忆（legacy Dict 格式）

        旧代码如果期望 Dict 格式，调用此方法。
        新代码应使用 get_active_slots() 获取结构化 slot 列表。
        """
        rid = self._resolve_region_id(region_id)
        if rid is None:
            return {}
        region = self._state.regions[rid]
        # 如果 legacy 为空但有 slot，从 slot 重建
        if not region.working_memory_legacy and region.working_memory:
            for s in region.working_memory:
                if s.goal:
                    region.working_memory_legacy[s.goal] = s.to_dict()
        return dict(region.working_memory_legacy)

    # ═══════════════════════════════════════════════════════════
    # 第二阶段：长上下文数值漂移监控（知乎文章"AI本地部署不如官方版"问题应对）
    # 参考：Level1Techs thr3e 实验——INT4 KV缓存在88k上下文时Top-1翻转率逼近50%，
    # 注意力后端切换导致工具调用参数翻转，734个依赖包每个都可能引入数值差异。
    # 天道系统应对：在 BrainStateManager 中记录漂移指标，超阈值时触发告警/降级。
    # ═══════════════════════════════════════════════════════════

    def record_numerical_drift(
        self,
        context_length: int,
        top1_flip_rate: float,
        kl_divergence: float = 0.0,
        attention_backend: str = "",
        kv_cache_precision: str = "",
        weight_quantization: str = "",
        tensor_parallel: int = 1,
        affected_regions: Optional[List[str]] = None,
        note: str = "",
    ) -> Dict[str, Any]:
        """记录一次数值漂移观测（对应 thr3e 实验的 logit 采样）

        Args:
            context_length: 当前上下文长度（token）
            top1_flip_rate: Top-1 翻转率 (0-1)
            kl_divergence: KL 散度
            attention_backend: 注意力后端标识（如 "flash_attn_2" / "triton"）
            kv_cache_precision: KV 缓存精度（"BF16" / "INT8" / "INT4"）
            weight_quantization: 权重量化方案
            tensor_parallel: 张量并行度
            affected_regions: 受影响脑区ID列表
            note: 备注

        Returns:
            记录结果：{recorded: bool, severity: str, action: str}
        """
        try:
            from common.L1_0_definitions.types.memory.working_memory_types import NumericalDriftRecord
        except ImportError:
            logger.warning("NumericalDriftRecord 类型不可用，跳过漂移记录")
            return {"recorded": False, "severity": "unknown", "action": "skip"}

        # 判断严重程度（参考INT4在88k时逼近50%翻转率）
        if top1_flip_rate >= 0.4:
            severity = "critical"
        elif top1_flip_rate >= 0.2:
            severity = "warning"
        else:
            severity = "info"

        record = NumericalDriftRecord(
            context_length=context_length,
            top1_flip_rate=top1_flip_rate,
            kl_divergence=kl_divergence,
            attention_backend=attention_backend,
            kv_cache_precision=kv_cache_precision,
            weight_quantization=weight_quantization,
            tensor_parallel=tensor_parallel,
            affected_regions=affected_regions or [],
            severity=severity,
            note=note,
        )

        # 存储到全局状态的元数据中（不占用脑区工作记忆槽位）
        if not hasattr(self._state, "drift_history"):
            self._state.drift_history = []
        self._state.drift_history.append(record)
        # 只保留最近100条
        if len(self._state.drift_history) > 100:
            self._state.drift_history = self._state.drift_history[-100:]

        # 决定动作
        if severity == "critical":
            action = "degrade_to_conservative"  # 建议降级到保守推理配置（BF16 KV缓存）
            logger.critical("数值漂移临界: %s — 建议降级到BF16 KV缓存", record.summary())
        elif severity == "warning":
            action = "monitor_closely"  # 密切监控
            logger.warning("数值漂移告警: %s", record.summary())
        else:
            action = "normal"
            logger.debug("数值漂移记录: %s", record.summary())

        return {"recorded": True, "severity": severity, "action": action}

    def check_drift_threshold(
        self,
        flip_threshold: float = 0.3,
        recent_n: int = 10,
    ) -> Dict[str, Any]:
        """检查最近 N 次漂移记录是否超过阈值

        Args:
            flip_threshold: 翻转率阈值（默认0.3，介于warning和critical之间）
            recent_n: 检查最近N条记录

        Returns:
            {exceeded: bool, max_flip_rate: float, avg_flip_rate: float,
             critical_count: int, recommendation: str}
        """
        history = getattr(self._state, "drift_history", [])
        if not history:
            return {"exceeded": False, "max_flip_rate": 0.0, "avg_flip_rate": 0.0,
                    "critical_count": 0, "recommendation": "no_data"}

        recent = history[-recent_n:]
        flip_rates = [r.top1_flip_rate for r in recent]
        max_flip = max(flip_rates)
        avg_flip = sum(flip_rates) / len(flip_rates)
        critical_count = sum(1 for r in recent if r.severity == "critical")

        exceeded = max_flip >= flip_threshold

        if exceeded and critical_count > 0:
            recommendation = "立即降级到BF16 KV缓存 + 检查注意力后端一致性"
        elif exceeded:
            recommendation = "密切监控，准备降级方案"
        elif avg_flip > flip_threshold * 0.5:
            recommendation = "漂移趋势上升，建议检查量化配置"
        else:
            recommendation = "正常"

        return {
            "exceeded": exceeded,
            "max_flip_rate": max_flip,
            "avg_flip_rate": avg_flip,
            "critical_count": critical_count,
            "recommendation": recommendation,
        }

    def get_drift_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        """获取最近的数值漂移历史记录

        Args:
            limit: 返回最近N条

        Returns:
            漂移记录字典列表
        """
        history = getattr(self._state, "drift_history", [])
        return [
            {
                "timestamp": r.timestamp,
                "context_length": r.context_length,
                "top1_flip_rate": r.top1_flip_rate,
                "kl_divergence": r.kl_divergence,
                "kv_cache_precision": r.kv_cache_precision,
                "severity": r.severity,
                "note": r.note,
            }
            for r in history[-limit:]
        ]

    # ═══════════════════════════════════════════════════════════
    # 第二阶段：工具调用参数验证（防止数值漂移导致的单个token翻转）
    # 参考：thr3e 实验中 FlashAttention2 把 Cisco 接口名
    # GigabitEthernet0/0/1.201 翻转为 GigabitEthernet0/1/4，导致后续全部错误。
    # 天道系统应对：工具调用参数写入工作记忆 slot，执行前二次验证。
    # ═══════════════════════════════════════════════════════════

    def verify_tool_call(
        self,
        region_id: str,
        slot_id: str,
        generated_params: Dict[str, Any],
        strict_fields: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """验证工具调用参数（执行前二次确认）

        从指定脑区的工作记忆 slot 中读取 pending_tool_call，
        与当前生成的参数对比，不一致时返回告警。

        Args:
            region_id: 脑区ID
            slot_id: 工作记忆槽ID
            generated_params: 当前生成的工具调用参数
            strict_fields: 严格比对的字段名列表（默认全部）

        Returns:
            验证结果：{passed, mismatches, action, slot_found}
        """
        try:
            from common.L1_0_definitions.types.memory.working_memory_types import verify_tool_call_params
        except ImportError:
            logger.warning("verify_tool_call_params 函数不可用，跳过验证")
            return {"passed": True, "mismatches": [], "action": "execute", "slot_found": False}

        rid = self._resolve_region_id(region_id)
        if rid is None:
            return {"passed": False, "mismatches": [], "action": "abort",
                    "slot_found": False, "error": f"脑区 {region_id} 不存在"}

        region = self._state.regions[rid]
        slot = next((s for s in region.working_memory if s.slot_id == slot_id), None)
        if slot is None:
            return {"passed": False, "mismatches": [], "action": "abort",
                    "slot_found": False, "error": f"slot {slot_id} 不存在"}

        result = verify_tool_call_params(slot, generated_params, strict_fields)
        result["slot_found"] = True

        if not result["passed"]:
            logger.warning(
                "工具调用参数验证失败: slot=%s, action=%s, mismatches=%d",
                slot_id, result["action"], len(result["mismatches"])
            )

        return result
