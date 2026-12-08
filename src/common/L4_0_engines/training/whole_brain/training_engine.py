# -*- coding: utf-8 -*-
"""
WholeBrainTrainingEngine — 全脑统一训练引擎 (L4)

职责：
  1. 从 unified_training.yaml 读取训练配置
  2. 构建单一优化器 + 调度器（覆盖所有 73 组件的可训练参数）
  3. 实现课程学习策略（感知→语言→验证→知识注入→梦境探索）
  4. 提供统一的 train_step() 接口

架构定位（WHOLE_BRAIN §17）：
  L5 服务层（薄壳） → L4 引擎层（本文件） → L2 工具层（LossComputer）
  禁止: L5 直接从 L2 拉实现套壳

用法:
    engine = WholeBrainTrainingEngine(bootstrap_orchestrator, config_path="...")
    engine.build_optimizer()

    for phase in engine.phases:
        engine.switch_phase(phase.name)
        for step in range(phase.steps_per_epoch):
            loss = engine.train_step(text="...", sensory_vec=None)
"""

from __future__ import annotations

import logging
import os
import time
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from common.L4_0_engines.training.whole_brain.joint_batch_assembler_mixin import (
    JointBatchAssemblerMixin,
)
from common.L4_0_engines.training.strategies.basic_loss_strategy import (
    BasicLossStrategyMixin,
)
from common.L4_0_engines.training.strategies.generational_training_strategy import (
    GenerationalTrainingStrategyMixin,
)
from common.L4_0_engines.training.strategies.joint_training_strategy import (
    JointTrainingStrategyMixin,
)
from common.L4_0_engines.training.strategies.health_report_mixin import HealthReportMixin
from common.L4_0_engines.training.strategies.adaptive_interval_mixin import AdaptiveIntervalMixin
from common.L4_0_engines.training.strategies.merged_optimizer_mixin import MergedOptimizerMixin
from common.L4_0_engines.training.whole_brain.weight_safety_mixin import WeightSafetyMixin
from common.L4_0_engines.training.whole_brain.neural_activity_mixin import BrainActivityMixin
from common.L4_0_engines.training.strategies.gradient_diag_mixin import GradientDiagMixin
from common.L4_0_engines.training.strategies.unified_optimizer_mixin import UnifiedOptimizerMixin
from common.L4_0_engines.training.strategies.param_discovery_mixin import ParamDiscoveryMixin
from common.L4_0_engines.training.strategies.config_cache_mixin import ConfigCacheMixin
from common.L4_0_engines.training.strategies.optimizer_utils_mixin import OptimizerUtilsMixin
from common.L4_0_engines.training.strategies.param_group_mixin import ParamGroupMixin
from common.L4_0_engines.training.strategies.build_optimizer_mixin import BuildOptimizerMixin
from common.L4_0_engines.training.strategies.checkpoint_mixin import CheckpointMixin
from common.L3_0_base.mixins.device_mixin import DeviceUtilsMixin
from common.L3_0_base.mixins.tensor_mixin import TensorUtilsMixin
from common.L3_0_base.mixins.scope_mixin import ScopeUtilsMixin
from common.L3_0_base.mixins.config_loader_mixin import ConfigLoaderMixin
from common.L3_0_base.mixins.device_probe_mixin import DeviceProbeMixin
from common.L3_0_base.mixins.trainer.checkpoint_quant_codec_mixin import CheckpointQuantCodecMixin  # noqa: E501
from common.L3_0_base.mixins.trainer.checkpoint_persist_mixin import CheckpointPersistMixin  # noqa: E501
from common.L3_0_base.mixins.trainer.target_evolution_driver_mixin import TargetEvolutionDriverMixin  # noqa: E501
from common.L3_0_base.mixins.trainer.strategy_quantization_loop import QuantizationLoopMixin  # noqa: E501 [P316 执行b 接线]
from common.L4_0_engines.training.strategies.language_region_strategy import (
    LanguageRegionStrategyMixin,
)
from common.L4_0_engines.training.strategies.mtp_loss_strategy import (
    MTPLossStrategyMixin,
)
from common.L4_0_engines.training.strategies.replay_training_strategy import (
    ReplayTrainingStrategyMixin,
)
from common.L4_0_engines.training.strategies.train_infer_loop_strategy import (
    TrainInferLoopStrategyMixin,
)
from common.L4_0_engines.training.strategies.unified_language_loss_strategy import (
    UnifiedLanguageLossStrategyMixin,
)
from common.L4_0_engines.training.strategies.unified_step_strategy import (
    UnifiedStepStrategyMixin,
)
from common.L4_0_engines.training.strategies.whole_brain_loss_strategy import (
    WholeBrainLossStrategyMixin,
)
from common.L4_0_engines.training.strategies.whole_brain_training_step_strategy import (
    WholeBrainTrainingStepStrategyMixin,
)

_logger = logging.getLogger("WholeBrainTrainingEngine")

# 项目根（本文件 src/common/L4_0_engines/training/whole_brain/ → dirname 之上 5 级）
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))

# 阶段名 → (课程顺序, 描述)
_PHASE_ORDER = [
    (0, "perception_projection", "感知编码→投影对齐"),
    (1, "core_language", "核心语言模型训练"),
    (2, "verification_hilbert", "三线验证+Hilbert空间调制"),
    (3, "knowledge_injection", "知识图谱注入+创意桥接"),
    (4, "dream_exploration", "梦境时间膨胀探索"),
]


def _diag_merge_log(tag: str, msg: str) -> None:
    """全脑梯度合并诊断日志（写盘 data/training_cache/gradient_merge_diag.log）。

    用于在完整装配下定位 `_compute_whole_brain_loss` 的降级路径
    （extra_feats 收集 / 全脑前向 / wb_loss 可用性）。
    L8：诊断失败仅静默跳过，绝不影响训练主流程。
    """
    try:
        import datetime
        _dir = os.path.join(_ROOT, "data", "cache")
        os.makedirs(_dir, exist_ok=True)
        _path = os.path.join(_dir, "gradient_merge_diag.log")
        _ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        with open(_path, "a", encoding="utf-8") as _f:
            _f.write(f"[{_ts}] {tag}: {msg}\n")
    except Exception as e:  # noqa: BLE001 — L8 诊断失败不影响训练
        _logger.warning("_diag_merge_log 执行失败: %s", e)


# [P344 第七步] 静态导入的 11 个策略 Mixin：既作降级基准，也作注册表完整性校验基准。
_STRATEGY_MIXIN_FALLBACK: Tuple[type, ...] = (
    BasicLossStrategyMixin,
    GenerationalTrainingStrategyMixin,
    JointTrainingStrategyMixin,
    LanguageRegionStrategyMixin,
    MTPLossStrategyMixin,
    ReplayTrainingStrategyMixin,
    TrainInferLoopStrategyMixin,
    UnifiedLanguageLossStrategyMixin,
    UnifiedStepStrategyMixin,
    WholeBrainLossStrategyMixin,
    WholeBrainTrainingStepStrategyMixin,
)
_STRATEGY_MIXIN_BASELINE = frozenset(_c.__name__ for _c in _STRATEGY_MIXIN_FALLBACK)


def _load_strategy_mixin_classes() -> Tuple[type, ...]:
    """[P344 第七步] 经组件注册表加载训练策略 Mixin（配置驱动），替代硬编码基类列表。

    从 `configs/module_registry`（切片目录优先，单文件回退）读取
    `common.L4_0_engines.training.strategies.*` 命名空间下的组件，
    按 class_name 排序后返回，作为主类的动态基类。

    设计约束：
      - 只取 `...training.strategies.*` 命名空间，故 `JointBatchAssemblerMixin`
        （非策略组件，由主类硬编码继承）不参与本解析。
      - `QuantizationLoopMixin` 亦不参与本解析：[P316 执行b]（2026-10-31）起由
        主类静态基类硬编码接入训练引擎热路径（见类定义基类列表），不再依赖
        注册表动态加载；此前 P344 第七步注释「main.py 以组合方式使用，非基类」
        的断言已被该接线推翻。
      - 返回集为基线 11 个策略的超集时全部纳入 → 新增策略免改主引擎（§5.2 第三条）。

    L8 降级：注册表不可用、导入异常，或基线 11 个策略任一缺失时，
    回退到本文件顶部静态导入的基类元组，保证引擎始终可构建。
    """
    try:
        import importlib

        from common.L1_0_definitions.config.module_registry import sharding

        # [P344 修复 2026-11-07] 前缀必须精确到 strategies/ 子命名空间：
        # 原前缀 `common.L4_0_engines.training.` 会命中 whole_brain.* 下的
        # hook/scheduler/component 条目，包括 self-entry
        # `common.L4_0_engines.training.whole_brain.training_engine ::
        # WholeBrainTrainingEngine`。在模块顶层执行本函数时，该 self-entry
        # 经 importlib.import_module 拿到的是半初始化模块（class 定义尚未执行），
        # getattr 抛 AttributeError，被外层 except 吞成"降级为静态基类"。
        # 收窄到 strategies/ 后，self-entry 与 whole_brain.* 非策略条目均被排除。
        _prefix = "common.L4_0_engines.training.strategies."
        _found: Dict[str, type] = {}
        for _m in sharding.load_registry_modules():
            _py = str(_m.get("python_path") or "")
            _cn = str(_m.get("class_name") or "")
            if not _cn or not _py.startswith(_prefix):
                continue
            # [P344 修复 2026-11-07] 只取显式登记为 P344 策略基类的条目：
            # strategies/ 命名空间下除了显式策略 mixin，还有 auto_discovered 的
            # loss_components.*（VisionReconLoss/AudioReconLoss 等 13 个损失组件）。
            # 这些损失组件本应通过组合方式被策略调用，不应作为引擎基类——
            # 它们定义了 name/compute/description 等同名属性，若进入 MRO 会污染
            # 引擎实例命名空间（engine.name 会解析到损失组件的字符串属性）。
            # registry 里 P168 拆分的策略 mixin 均带 p344_registered: true 标记，
            # loss_components.* 不带此标记，按标记过滤可精确区分两类。
            if not _m.get("p344_registered", False):
                continue
            _found[_cn] = getattr(importlib.import_module(_py), _cn)

        _missing = _STRATEGY_MIXIN_BASELINE - set(_found)
        if _missing:
            _logger.warning(
                "[P344] 注册表策略不完整（缺 %s），降级为静态基类", sorted(_missing))
            return _STRATEGY_MIXIN_FALLBACK

        return tuple(_found[_cn] for _cn in sorted(_found))
    except Exception as _exc:  # noqa: BLE001 — L8 降级：任何异常均回退静态基类
        # [P344 修复 2026-11-07] 带 exc_info 输出栈帧，避免"静默降级"——
        # 历史上该 except 只打消息，self-reference 导致的循环导入误报被当成
        # 普通 ImportError 吞掉，难以定位。
        _logger.warning(
            "[P344] 从注册表加载策略失败（%s），降级为静态基类", _exc,
            exc_info=True)
        return _STRATEGY_MIXIN_FALLBACK


_STRATEGY_MIXIN_CLASSES: Tuple[type, ...] = _load_strategy_mixin_classes()


from common.L4_0_engines.training.whole_brain.whole_brain_language_mixin import WholeBrainLanguageMixin
from common.L4_0_engines.training.whole_brain.whole_brain_component_mixin import WholeBrainComponentMixin
from common.L4_0_engines.training.whole_brain.whole_brain_standard_lang_mixin import WholeBrainStandardLangMixin
from common.L4_0_engines.training.whole_brain.whole_brain_misc_mixin import WholeBrainMiscMixin
from common.L4_0_engines.training.whole_brain.whole_brain_self_supervised_mixin import WholeBrainSelfSupervisedMixin  # [P360]
from common.L4_0_engines.training.whole_brain.whole_brain_cold_start_mixin import WholeBrainColdStartMixin  # [P360]
from common.L4_0_engines.training.whole_brain.unified_optimizer_mixin import UnifiedOptimizerMixin  # [P361]
from common.L4_0_engines.training.whole_brain.brain_buffer_mixin import BrainBufferMixin  # [P430 A8]
from common.L4_0_engines.training.whole_brain.cognitive_regeneration_mixin import CognitiveRegenerationMixin  # [2026-10-08 下沉恢复]
from common.L4_0_engines.training.whole_brain.shared_backbone_link_mixin import SharedBackboneLinkMixin  # [共享参数] 先建后连接线
from common.L4_0_engines.training.whole_brain.precision_governance_mixin import PrecisionGovernanceMixin  # [P748-3]
from common.L4_0_engines.training.whole_brain.whole_brain_bus_mixin import WholeBrainBusMixin  # [P910] 全脑信息总线（kill switch 默认关） 逐叶子 fp16 cast


def _p604_exempt_force_cpu(op: str, cpu_ops, backend_exempt, current_backend) -> bool:
    """[P604 联动] 熔断决策纯函数：是否要把 op 钉死 CPU。

    规则：op ∈ cpu_ops 且 当前后端 ∉ backend_exempt.<op> → True（钉 CPU）。
    向后兼容：backend_exempt 段缺失/空 → exempt_list=[] → current_backend ∉ []=True，
    即与改造前行为完全一致（op ∈ cpu_ops 就钉 CPU）。
    """
    if op not in (cpu_ops or []):
        return False
    exempt_list = (backend_exempt or {}).get(op, []) or []
    return current_backend not in exempt_list


class WholeBrainTrainingEngine(WholeBrainLanguageMixin, WholeBrainComponentMixin, SharedBackboneLinkMixin, PrecisionGovernanceMixin, WholeBrainStandardLangMixin, WholeBrainMiscMixin, WholeBrainSelfSupervisedMixin, WholeBrainColdStartMixin, UnifiedOptimizerMixin,  # [P361]
    JointBatchAssemblerMixin,
    QuantizationLoopMixin,  # [P316 执行b] 量化压缩循环接入训练引擎热路径
    WholeBrainBusMixin,  # [P910] 全脑信息总线拓扑序 tick（bus_contract.enabled 默认 false=原路径零变化）
    # [P344 第七步] 训练策略 Mixin：经组件注册表动态加载（含 P168 新拆 11 个），
    # 失败降级为顶部静态导入
    *_STRATEGY_MIXIN_CLASSES,
    # [2026-09-18 P168] 共享层 Mixin（L3_0_base/mixins/，其他组件也可继承）
    DeviceUtilsMixin,
    TensorUtilsMixin,
    ScopeUtilsMixin,
    ConfigLoaderMixin,
    DeviceProbeMixin,
    WeightSafetyMixin,
    BrainBufferMixin,  # [P430 A8] 记忆回放训练
    CognitiveRegenerationMixin,  # [2026-10-08 下沉恢复] 认知再生纠正（度量→纠正闭环）
    BrainActivityMixin,  # [P449] 全脑神经活动流采集与可观察性
    CheckpointQuantCodecMixin, CheckpointPersistMixin,  # [P592] 自 CheckpointMixin 拆出（量化编解码+产物落盘）
    TargetEvolutionDriverMixin,  # [P822] 目标参数进化驱动回路（epoch 末接世代完成，kill switch 默认关）
):
    """(P37 审计：项目共约100个Engine类。WholeBrainTrainingEngine是全脑统一训练引擎，五阶段课程学习调度，是训练级核心引擎。与TrainingEngine(L2)功能重叠，此为权威实现。)

    全脑统一训练引擎

    封装：
      - 配置驱动优化器构建（替代 self._unified_init_optimizer）
      - 五阶段课程学习调度
      - 统一 train_step（委托给现有 train_step 或逐层组合 loss）
    """

    # [P269] 统一间隔表默认值（类常量）：__init__ 即生效，不依赖 load_config；
    #   load_config 从 unified_training.yaml 覆盖同名键（配置驱动，禁硬编码）。
    _INTERVAL_DEFAULTS: Dict[str, int] = {
        "fast_step": 1, "consolidate": 5, "writeback": 3,
        "compression": 20, "governance": 20,
        "checkpoint": 50, "grad_diag": 50,
    }

    def __init__(self, orchestrator=None, config_path: Optional[str] = None,
                 device: str = "auto"):
        self._orchestrator = orchestrator
        self._config_path = config_path
        self._device = device if device != "auto" else self._resolve_device()
        # [P510] 崩溃面隔离（第 1 层）：adaptive_device.yaml 的 cpu_ops 含 training
        #   → 训练强制 CPU（0xc06d007f 在训练 xpu 上下文周期性触发——钉死 CPU 降低崩溃概率）。
        try:
            # [P935-A] 走 config_router（P327），不再硬编码相对路径拼接。
            from common.L3_0_base.config.config_router import load_yaml_config as _load_cfg
            _p510_cfg = (_load_cfg("systems/adaptive_device", required=False) or {}).get("adaptive_device", {})
            # [P604 联动] 后端豁免：当前后端 ∉ backend_exempt.training 才钉 CPU；
            #   backend_exempt 段缺失/空 → 行为完全不变（向后兼容）。
            if "training" in _p510_cfg.get("cpu_ops", []) and self._device != "cpu":
                try:
                    from common.L3_0_base.hardware.capabilities import (
                        normalize_device as _p604_nd)
                    _p604_cur_be = _p604_nd(self._device)
                except Exception as e:
                    _logger.warning("__init__ 执行失败: %s", e)
                    _p604_cur_be = self._device
                if _p604_exempt_force_cpu("training", _p510_cfg.get("cpu_ops", []),
                                         _p510_cfg.get("backend_exempt", {}), _p604_cur_be):
                    _logger.info("[P510] 崩溃面隔离：训练强制 CPU（cpu_ops 含 training，"
                                 "原设备=%s，当前后端=%s，豁免=%s）",
                                 self._device, _p604_cur_be,
                                 (_p510_cfg.get("backend_exempt", {}) or {}).get("training", []))
                    self._device = "cpu"
                else:
                    _logger.info("[P604 联动] 后端豁免：training 当前后端 %s 在豁免列表 %s，"
                                 "不强制 CPU",
                                 _p604_cur_be,
                                 (_p510_cfg.get("backend_exempt", {}) or {}).get("training", []))
        except Exception as _e:  # noqa: BLE001 — 配置缺失不阻断训练引擎
            _logger.warning("[P510] 崩溃面隔离配置读取失败（不隔离，保持原设备）：%s", _e)

        # [P269] 统一间隔表：__init__ 即用类常量默认值初始化（不依赖 load_config），
        #   load_config 后用 unified_training.yaml 覆盖同名键（配置驱动）。
        self._intervals: Dict[str, int] = dict(self._INTERVAL_DEFAULTS)

        # CPU 性能优化（CPU 模式下自动启用）
        if self._device == "cpu":
            try:
                from common.L2_0_tools.perf import optimize_for_cpu
                optimize_for_cpu()
            except Exception as e:
                _logger.warning("__init__ 执行失败: %s", e)

        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler = None
        self._loss_computer = None

        self._current_phase: str = "core_language"
        self._current_phase_idx: int = 1
        self._global_step: int = 0
        self._phase_losses: Dict[str, List[float]] = {}
        self._phase_step_count: int = 0  # [2026-10-09 全脑训练] 当前相位已执行步数（五相位轮换）
        
        # [P337] 做梦模式配置
        self._dream_mode_enabled: bool = True  # 是否启用做梦模式
        self._dream_interval: int = 50  # 每N步做一次梦
        self._dream_counter: int = 0  # 做梦计数器
        
        # [2026-08-20 L8 防死循环] 全脑步连续失败隔离：某步全脑 backward 崩溃后
        # `_global_step` 卡在全脑间隔 → 每步重复触发全脑步 → 全部 None 死循环。
        # 连续失败达到阈值 → 临时隔离全脑（退化为纯语言 e2e），训练不中断。
        self._wb_fail_streak: int = 0
        self._wb_quarantined: bool = False

        self._phase_cfg: List[Dict[str, Any]] = []
        self._loaded = False
        # [P369] 安全默认值：旧 init_train_infer_loop 已删除，防止旧 mixin 方法崩溃
        self._train_infer_config = {
            "replay_buffer_size": 512, "train_interval_steps": 8, "batch_size": 16,
            "learning_rate": 1e-3, "infer_count": 0, "loop_running": False,
            "max_grad_norm": 1.0, "gradient_clipping": True,
            "hardware_adaptive_enabled": False, "use_multimodal_alignment": False,
        }
        self._train_infer_loss_history = {"visual_recon": [], "audio_recon": [], "tactile_recon": [], "language_mlm": [], "total": []}

        self._grad_clip: float = 1.0

        # [P414 修复] 组件注册表必须在 __init__ 就初始化
        self._trainable_components: Dict[str, Any] = {}

        # [P445-G4] 认知梯度回灌：最近一次振荡回归检测结果（供外部监控/回调消费）；
        # None=尚未检测。cognitive_gradient 配置缓存见 _get_cognitive_gradient_cfg。
        self._last_cognitive_regression: Optional[Dict[str, Any]] = None
        self._cognitive_gradient_cfg_cache: Optional[Dict[str, Any]] = None

        # [2026-10-08 修复] 以下属性原被 evaluate() 的 return 截断为死代码（永不执行），
        # 导致 load_config() 中 set_mtp_config 访问 _mtp_loss_stats 时 AttributeError，
        # 训练链完全无法启动。移回 __init__ 末尾执行。
        self._enable_amp: bool = False
        # [P48-R16] 熵正则（unified_engine.entropy_reg，默认 0=原行为；防坍缩用）
        self._entropy_reg: float = 0.0
        # [P84] 反思经验附加监督权重（unified_engine.reflection_loss_weight，
        # 默认 0.05 小权重；修复反思源架空——失败教训文本附加进语料批次）
        self._reflection_loss_weight: float = 0.05
        self._reflection_stats: Dict[str, Any] = {
            "steps": 0, "degraded": 0, "last_text": None}
        # [自动发现 2026-08-24] 运行时梯度白算诊断（替代手工白名单的兜底钳制）
        # 白算=参数进 e2e loss 图但不在统一优化器（梯度在算却从不 step）。
        # enabled 走 unified_engine.gradient_diag（默认 true）；interval 控制扫描频率
        # （默认 50 步，454M 候选池遍历开销可控）。_whitespace_grad_captures 记录
        # 捕获清单（审计用），_grad_diag_stats 记录累计。
        self._grad_diag: bool = False
        self._grad_diag_interval: int = 50
        # [自动发现 2026-08-24] auto_heal=true 时：捕获到白算参数后自愈——把该参数
        # 并入统一优化器（下次构建即含），使断点自动闭合而非静默延续。仅闭合并不动
        # 候选池，白算被闭环后不再触发，无增长循环。
        self._grad_diag_auto_heal: bool = True
        # [自动发现 2026-08-24] _whitespace_grad_captures：审计清单（name/numel/source，
        # 供 _diag_merge_log 与专项文档追溯）；_whitespace_grad_params：真正要并入优化器
        # 的 Parameter 引用（自愈重建用）；_grad_diag_stats：累计统计。
        self._whitespace_grad_captures: List[Dict[str, Any]] = []
        self._whitespace_grad_params: List[torch.nn.Parameter] = []
        self._grad_diag_stats: Dict[str, Any] = {
            "runs": 0, "captures": 0, "heals": 0}
        # [2026-08-25 统一训练引擎·scope] 训练范围（full/language/video/image）。
        # 由 unified_training.yaml unified_engine.training_scope 驱动，同时控制
        # 数据源选批（RealtimeTrainingData.next_batch_for_scope）与损失计算/合并
        # （该区域外损失禁用，只含该区域梯度）。默认 full（全脑全模态）。
        self._training_scope: str = "full"
        # [2026-09-13 三优化器并图] 合并优化器门控与实例（unified_engine.optimizer_merge，
        # 默认关）。开启后 ①self.optimizer / ②_unified_optimizer / ③_whole_brain_optimizer
        # 收敛为单一 _merged_optimizer（按来源分组建组保留各自 lr/wd），由 run_unified_step
        # 独占调度，调度器绑到合并优化器。语义见 docs/design/三优化器并图专项记录.md §四。
        self._merged_optimizer: Optional[optim.Optimizer] = None
        self._merged_scheduler = None
        self._opt_merge_cfg_cache: Optional[Dict[str, Any]] = None
        # [P145] TrainableComponent注册表 — 统一训练调度
        self._trainable_components: Dict[str, Any] = {}
        # [MTP 2026-08-30] 多 Token 预测推测解码 — 训练损失支持
        # mtp_loss_weight > 0 时启用 MTP 损失；[P348-P0B] 头由首次前向懒创建
        self._mtp_loss_weight: float = 0.0
        self._mtp_num_draft_tokens: int = 1
        self._mtp_num_heads: int = 8
        self._mtp_head: Optional[Any] = None  # MTP 头模块（懒创建后注册）
        self._mtp_loss_stats: Dict[str, Any] = {
            "steps": 0, "mtp_loss_sum": 0.0, "enabled": False}

        # [P316 执行b] 量化压缩循环接入训练引擎热路径（P145 Mixin 扩展点）
        # 参数由 unified_training.yaml `quantization_loop:` 段驱动（P363 配置化，
        # 2026-11-01；段缺失/异常 → 下方安全默认兜底）。
        # enable_hot_switch=False（安全默认，规则 W）：禁止热切换，防止首次循环
        # 全量权重 clone（全脑可训练参数 fp32 ≈ 5.9GB）击穿训练内存红线。
        # 量化/稀疏/剪裁为软记录——scale/mask 真实生成但不改权重（不影响梯度），
        # 每 quantize_interval 步在 train_step 内触发统计循环。
        try:
            from common.L3_0_base.config.config_router import load_yaml_config as _ql_cfg
            _ql = (_ql_cfg("unified_training", required=False) or {}).get(
                "quantization_loop", {}) or {}
            self._init_quantization_loop(
                quantize_interval=int(_ql.get("quantize_interval", 100)),
                quantize_bits=int(_ql.get("quantize_bits", 8)),
                sparsity_threshold=float(_ql.get("sparsity_threshold", 1e-4)),
                prune_ratio=float(_ql.get("prune_ratio", 0.1)),
                enable_dynamic_quant=bool(_ql.get("enable_dynamic_quant", True)),
                enable_sparsity=bool(_ql.get("enable_sparsity", True)),
                enable_pruning=bool(_ql.get("enable_pruning", True)),
                enable_hot_switch=bool(_ql.get("enable_hot_switch", False)),
            )
        except Exception as e:
            _logger.debug("__init__ 执行失败: %s", e)
            # 配置读取失败 → 安全默认（不阻断引擎构建，L8 降级）
            self._init_quantization_loop(enable_hot_switch=False)

    def train_step(self, batch: Any, optimizer: Any = None) -> Dict[str, float]:
        """[P408] Execute one training step (ported from WholeBrainTrainer)
        
        Compute multimodal loss:
        1. Vision reconstruction loss
        2. Audio reconstruction loss
        3. Language loss
        4. Cognitive alignment loss
        
        Returns:
            Loss components + total loss
        """
        try:
            import torch
            import torch.nn.functional as F

            losses = {}

            # [VISION-WIRE/规则R] 旧占位引擎不再用 randn_like 噪声造重建损失：视觉/音频
            # 真实重建由编排器 GenerativeVisionEncoder 统一优化器链承担；本回退路径无
            # 带权重、无 grad_fn、不 backward/step，不生成噪声 MSE 冒充学习信号
            # （原 :474/:481 randn_like 已移除）。

            # 3. Language loss
            input_ids = batch.get("input_ids")
            labels = batch.get("labels")
            if input_ids is not None and labels is not None:
                lm_loss = F.mse_loss(input_ids.float(), labels.float())
                losses["lm_loss"] = float(lm_loss)

            # 4. Cognitive alignment loss
            brain_state = batch.get("brain_state")
            latent_state = batch.get("latent_state")
            if brain_state is not None and latent_state is not None:
                if torch.is_tensor(brain_state) and torch.is_tensor(latent_state):
                    min_d = min(brain_state.shape[-1], latent_state.shape[-1])
                    cs_loss = F.mse_loss(brain_state[..., :min_d], latent_state[..., :min_d])
                    losses["cognitive_alignment"] = float(cs_loss)

            # Weighted sum
            total = 0.0
            for k, v in losses.items():
                total += v * 0.1  # Default weight 0.1

            # [P507] 世代 MoE 认知统筹 + gate 训练（真实训练循环接入：
            # Phase4a 训练步走的就是本方法（WholeBrainTrainer(WholeBrainTrainingEngine)
            # .train_step），此前误接入 TrainingStepMixin（WholeBrainSystem 系统层，
            # 不被训练循环调用——gate 从未执行））
            try:
                from common.L4_0_engines.language.era_moe_gate import get_era_moe_gate
                from common.L3_0_base.config.config_router import load_yaml_config
                _pd_cfg = load_yaml_config("language_model_tree").get(
                    "parameter_diffusion", {})
                # [P726] EraMoEGate 开关（unified_training.era_moe_gate.enabled）：
                # light 装配专家前向全失败+循环重建=内存大头，关闭则不注册专家
                _gate = None
                if (load_yaml_config("unified_training").get(
                        "era_moe_gate", {}) or {}).get("enabled", True):
                    _gate = get_era_moe_gate(
                        config_path="configs/model/language_model_tree.yaml")
                if _gate is not None and _gate.num_experts and losses:
                    _co = _gate.cognitive_orchestration(dict(losses))
                    if _co.get("dominant_expert"):
                        losses["era_moe_dominant"] = _co["dominant_expert"]
                _ids = batch.get("input_ids")
                _gti = max(1, int(_pd_cfg.get(
                    "era_moe_gate", {}).get("gate_train_interval") or 100))
                _step_n = getattr(self, "_p507_gstep", 0)
                self._p507_gstep = _step_n + 1
                # 步0跳过（避免热身首步卡在 4 专家切片装配）；步 4/8 触发
                if (_ids is not None and _gate is not None
                        and _gate.num_experts and _step_n > 0
                        and _step_n % _gti == 0):
                    _gt = _gate.train_gate_from_batch(
                        _ids, temperature=1.0, lr=0.05)
                    if _gt.get("applied") and _gt.get("expert_losses"):
                        _dom_e = min(_gt["expert_losses"],
                                     key=_gt["expert_losses"].get)
                        losses["era_moe_gate_train"] = round(
                            float(_gt.get("gate_loss") or 0.0), 4)
                        losses["era_moe_best_expert"] = _dom_e
            except Exception as _ge:
                # 零回归：gate 装配失败不影响原训练；一次性打印真实异常
                if getattr(self, "_p507_gstep", 0) <= 2:
                    _logger.info("[P507] gate装配/训练异常: %r", _ge)

            losses["total"] = total

            # [P316 执行b] 量化压缩循环热路径触发（每 quantize_interval 步一次）
            # 软记录：scale/mask 真实生成、不改权重；异常不阻断训练（内部已兜底）
            try:
                _qstep = getattr(self, "_p316_qstep", 0) + 1
                self._p316_qstep = _qstep
                _qm = getattr(self, "model", None)
                if _qm is not None and _qstep % self.quantize_interval == 0:
                    _qstats = self.run_quantization_loop(_qm, _qstep)
                    losses["quant_compression_ratio"] = round(
                        float(_qstats.get("compression_ratio") or 1.0), 4)
                    losses["quantized_params"] = int(
                        _qstats.get("quantized_params") or 0)
            except Exception as e:
                # 量化循环失败不阻断训练（与 P507 gate 同类零回归策略）
                _logger.error("train_step 执行失败: %s", e)

            return losses

        except Exception as e:
            return {"total": 0.0, "error": str(e)[:100]}

    # [P408] 从 WholeBrainTrainer 移植过来的接口方法
    @property
    def stage(self) -> str:
        """Return current stage (property)"""
        return getattr(self, "_current_phase", "core_language")

    @property
    def model(self) -> Any:
        """Return model"""
        return getattr(self, "_model", None)

    @property
    def config(self) -> Dict:
        """Return config"""
        return getattr(self, "_config", {})

    def set_pipeline_engine(self, engine: Any) -> None:
        """Inject pipeline engine"""
        self._pipeline = engine
        import logging
        logging.getLogger("WholeBrainTrainingEngine").info("Pipeline engine injected: %s", type(engine).__name__)

    def get_loss_weights(self) -> Dict[str, float]:
        """Return loss weights"""
        return getattr(self, "_loss_weights", {})

    def get_phases(self) -> list:
        """Return phases list"""
        return getattr(self, "_phase_cfg", [])

    def get_components(self) -> list:
        """Return components list"""
        return list(getattr(self, "_components", {}).keys())

    def get_stage_description(self, stage: str = None) -> str:
        """Return stage description"""
        return f"Stage: {stage or self._current_phase}"

    def evaluate(self, data: Any) -> Dict[str, float]:
        """Evaluate model (placeholder; real eval lives in WholeBrainMiscMixin)."""
        return {"total_loss": 0.0, "status": "not_implemented"}

    # ── 初始化与配置 ──

    def load_config(self, config: Optional[Dict[str, Any]] = None) -> bool:
        """加载 unified_training.yaml 的训练配置段（phases + optimizer + scheduler）。"""
        cfg = config
        if cfg is None:
            cfg = self._load_yaml_config()

        if cfg is None:
            _logger.warning("无法加载统一训练配置")
            return False

        self._phase_cfg = cfg.get("phases", [])
        orch_cfg = cfg.get("orchestrator", {})
        self._grad_clip = orch_cfg.get("grad_clip", 1.0)
        # [P223] 加载阶段异构精度调度配置
        self._phase_adaptive_cfg = cfg.get("phase_adaptive", {}) or {}
        # [P384] 加载优化注册中心配置（联动统筹）
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            opt_reg_cfg = load_yaml_config("optimization_registry") or {}
            self._optimization_registry = opt_reg_cfg.get("optimization_registry", {}) or {}
            self._optimization_scheduling = opt_reg_cfg.get("optimization_scheduling", {}) or {}
        except Exception as e:
            _logger.debug("[P384] 优化注册中心配置加载失败: %s", e)
            self._optimization_registry = {}
            self._optimization_scheduling = {}
        self._enable_amp = orch_cfg.get("enable_amp", False)
        self._device = self._resolve_device(orch_cfg.get("device", "auto"))
        # [P48-R16] 熵正则（unified_engine.entropy_reg，默认 0=原行为）
        self._entropy_reg = float(cfg.get("unified_engine", {}).get("entropy_reg", 0.0))
        # [P348-P0B] MTP 多 Token 预测损失（unified_engine.mtp，配置驱动）。
        # enabled=false 或缺省 → 损失权重 0（零回归，L8）。启用时头由
        # _ensure_mtp_head 在首次前向按隐藏态维度懒创建。
        _mtp_cfg = cfg.get("unified_engine", {}).get("mtp", {}) or {}
        self._mtp_num_heads = max(1, int(_mtp_cfg.get("num_heads", 8) or 8))
        _mtp_w = float(_mtp_cfg.get("loss_weight", 0.0) or 0.0)
        if bool(_mtp_cfg.get("enabled", False)) and _mtp_w > 0.0:
            self.set_mtp_config(
                loss_weight=_mtp_w,
                num_draft_tokens=max(1, int(_mtp_cfg.get("num_draft_tokens", 1) or 1)),
                mtp_head=None)
        else:
            self.set_mtp_config(loss_weight=0.0, num_draft_tokens=1, mtp_head=None)
        # [P84] 反思经验附加监督权重（unified_engine.reflection_loss_weight，默认 0.05）
        self._reflection_loss_weight = float(
            cfg.get("unified_engine", {}).get("reflection_loss_weight", 0.05))
        # [2026-08-25 统一训练引擎·scope] 训练范围（unified_engine.training_scope，
        # 默认 full 全脑全模态）。非法值回退 full（安全默认，零回归）。
        self._training_scope = self._normalize_scope(
            str(cfg.get("unified_engine", {}).get("training_scope", "full") or "full"))
        # [自动发现 2026-08-24] 运行时梯度白算诊断配置（unified_engine.gradient_diag）。
        # enabled 默认 true；interval 默认 50（候选池参照遍历开销可控）；auto_heal 默认
        # true（捕获到白算参数即并入统一优化器自愈）。L8 缺省安全降级。
        _gdiag = cfg.get("unified_engine", {}).get("gradient_diag", {}) or {}
        self._grad_diag = bool(_gdiag.get("enabled", True) if _gdiag else True)
        self._grad_diag_interval = max(1, int(_gdiag.get("interval", 50) if _gdiag else 50))
        self._grad_diag_auto_heal = bool(
            _gdiag.get("auto_heal", True) if _gdiag else True)

        # [P263] 统一计算图·双速间隔调度表（配置驱动，禁硬编码）。
        # 语义：快速层每步（fast_step=1），慢速机制按各自间隔触发——
        # consolidate（海马固化）/ writeback（TTT fast weight 落 Parameter）/
        # compression（迭代压缩）/ governance（稀疏剪枝）/ checkpoint（落盘）/
        # grad_diag（梯度诊断）。间隔过短 → 权重持续漂移/振荡（BEL 教训）。
        # [P269] 以类常量默认表为基底，yaml 覆盖同名键；__init__ 已初始化。
        _intervals = cfg.get("unified_engine", {}).get("intervals", {}) or {}
        for _k, _v in (_intervals or {}).items():
            try:
                self._intervals[str(_k)] = max(1, int(_v))
            except Exception as e:  # noqa: BLE001 — L8 非法值忽略
                _logger.warning("load_config 执行失败: %s", e)

        # [P270] 间隔自适应（P263 第 2 条）：读 interval_adapt 配置，
        #   enabled 时按硬件能力分缩放间隔表（SIOF 联动走 on_model_scale_change）。
        self._interval_adapt_cfg = (
            cfg.get("unified_engine", {}).get("interval_adapt", {}) or {})
        self._siof_link = bool(self._interval_adapt_cfg.get("siof_link", True))
        if bool(self._interval_adapt_cfg.get("enabled", True)):
            try:
                self.adapt_intervals()
            except Exception as e:  # noqa: BLE001 — L8 降级不阻塞
                _logger.debug("load_config 执行失败: %s", e)

        # [P271] 世代粒度对齐：读 epoch_alignment 配置，
        #   enabled 时按世代步数对齐 checkpoint/consolidate 间隔。
        self._epoch_alignment_cfg = (
            cfg.get("unified_engine", {}).get("epoch_alignment", {}) or {})
        if bool(self._epoch_alignment_cfg.get("enabled", True)):
            try:
                self.align_intervals_to_epoch()
            except Exception as e:  # noqa: BLE001 — L8 降级不阻塞
                _logger.debug("load_config 执行失败: %s", e)

        # [P145] TrainableComponent注册表 — 统一训练调度
        self._trainable_components = {}
        self._register_trainable_components()

        # [P144] OSAL自适应配置注入 — 用硬件扫描结果覆盖训练参数
        self._apply_osal_adaptive_config()

        # [P358] 在线稀疏化初始化（从 unified_training.yaml 读配置）
        try:
            from common.L4_0_engines.plugins.weight.online_sparsity import OnlineSparsity
            # cfg 可能是空 dict（main.py 传了 self.config={}），需要从 yaml 补加载
            sp_cfg = cfg.get("sparsification", {}) or {}
            if not sp_cfg:
                try:
                    import yaml
                    from pathlib import Path
                    _yaml_path = Path(__file__).parent.parent.parent.parent.parent.parent / "configs" / "services" / "training" / "unified_training.yaml"
                    if _yaml_path.exists():
                        _full = yaml.safe_load(_yaml_path.read_text(encoding="utf-8")) or {}
                        sp_cfg = _full.get("sparsification", {}) or {}
                except Exception as e:
                    _logger.warning("load_config 执行失败: %s", e)
            self._online_sparsity = OnlineSparsity({"online_sparsity": sp_cfg})
            _logger.info("[P358] OnlineSparsity 已初始化: enabled=%s, interval=%d, ratio=%.1f",
                         self._online_sparsity.enabled,
                         self._online_sparsity.interval,
                         self._online_sparsity.sparsity_ratio)
        except Exception as e:
            _logger.warning("[P358] OnlineSparsity 初始化失败: %s", e)
            self._online_sparsity = None

        self._loaded = True
        _logger.info("训练配置加载完成: %d 个阶段", len(self._phase_cfg))

        # [P226] 自动启用标准语言层（从配置文件读取）
        self._init_standard_language_from_config(cfg)

        # [P449] 初始化神经活动流采集（B1/B2/B5/B6，默认关零回归）
        try:
            self._init_neural_activity(cfg)
        except Exception as e:  # noqa: BLE001
            _logger.debug("load_config 执行失败: %s", e)
            _logger.debug("[P449] 神经活动初始化降级: 使用默认配置")

        return True
    # [P168] 标准语言配置初始化已提取到 whole_brain_standard_lang_mixin.py

    # [2026-10-09 全脑训练] 五相位轮换：按 steps_per_epoch 推进 _current_phase。
    # all_phases=false（运行时兼容默认）→ 恒 core_language（零回归）；
    # all_phases=true（正式训练）→ 感知/语言/验证/知识/梦境五相位轮换，
    # PhaseLossDispatcher 按 _current_phase 分发对应 loss（实现已存在，此前
    # 相位从未轮换 = 配置声明≠执行。补丁34 的 PhaseSelectorStep 挂在 P348
    # 工作流系统，run_unified_step 薄入口未走它 → 此处按同一语义直接推进）。
    def _advance_phase(self) -> None:
        try:
            from common.L4_0_engines.training.whole_brain.unified_phase_patch import (
                PhaseLossDispatcher,
            )
            if not PhaseLossDispatcher.get_instance().all_phases:
                return  # 运行时兼容：恒 core_language
        except Exception as e:  # noqa: BLE001 — L8 判定失败按不轮换（零回归）
            _logger.warning("_advance_phase 执行失败: %s", e)
            return
        cfg = self._phase_cfg
        if not cfg:
            return
        idx = self._current_phase_idx
        if not (0 <= idx < len(cfg)):
            return
        steps_per_epoch = int(cfg[idx].get("steps_per_epoch", 40) or 40)
        count = getattr(self, "_phase_step_count", 0)
        if count >= steps_per_epoch:  # 本相位已跑满 → 切换下一相位
            idx = (idx + 1) % len(cfg)
            self._current_phase_idx = idx
            self._current_phase = cfg[idx].get("name", "core_language")
            count = 0
            _logger.info("训练相位切换 → %s (steps_per_epoch=%d)",
                         self._current_phase, steps_per_epoch)
        self._phase_step_count = count + 1

    # [P168] 组件注册组已提取到 whole_brain_component_mixin.py

    def _compute_topo_order(self) -> List[str]:
        """[P204] 根据 wiring 依赖关系计算拓扑排序

        生产者（output_targets）必须在消费者（input_sources）之前执行，
        确保 SharedLatentSpace 中上游 latent 已就绪。

        完全由 YAML wiring 配置驱动，不硬编码任何脑区名。
        """
        components = self._trainable_components
        if not components:
            return []

        # 1. 构建 target → producer 映射（谁生产了什么）
        target_to_producer: Dict[str, str] = {}
        for name, comp in components.items():
            outputs = getattr(comp, "_wiring_output_targets", []) or []
            for t in outputs:
                if isinstance(t, str):
                    target_to_producer[t] = name

        # 2. 构建依赖图：consumer → set(producers)
        graph: Dict[str, set] = {name: set() for name in components}
        for name, comp in components.items():
            sources = getattr(comp, "_wiring_input_sources", []) or []
            for s in sources:
                if isinstance(s, str) and s in target_to_producer:
                    producer = target_to_producer[s]
                    if producer != name:  # 不依赖自己
                        graph[name].add(producer)

        # 3. Kahn 算法拓扑排序
        in_degree = {name: len(deps) for name, deps in graph.items()}
        queue = [name for name, deg in in_degree.items() if deg == 0]
        order: List[str] = []
        while queue:
            # 按 in_degree=0 的节点取出，保持稳定排序
            queue.sort()
            node = queue.pop(0)
            order.append(node)
            # 移除该节点的出边
            for name, deps in graph.items():
                if node in deps:
                    deps.discard(node)
                    in_degree[name] -= 1
                    if in_degree[name] == 0 and name not in order and name not in queue:
                        queue.append(name)

        # 4. 有环的节点追加到末尾（降级处理）
        if len(order) < len(components):
            for name in components:
                if name not in order:
                    order.append(name)

        return order

    # [P168] 杂项方法组已提取到 whole_brain_misc_mixin.py
    # ── 内部辅助 ──

    # ── 权重统一命名空间与保存/加载 ──

    # ── 世代叠加训练 (Generational Stack Training) ──────────

    def init_generational_stack(self, model_key: Optional[str] = None) -> bool:
        """初始化世代堆栈模式
        
        从 WeightRegistry 加载历史世代权重到 CognitiveWeightStack。
        
        Args:
            model_key: 模型键名（None则从配置读取）
        
        Returns:
            是否成功初始化
        """
        try:
            from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
            from common.L2_0_tools.modeling.losses.cognitive_consistency import CognitiveConsistencyLoss
            from common.L1_0_definitions.constants.path_constants import config_get
            
            # 从配置读取模型键（移除硬编码）
            if model_key is None:
                model_key = config_get('training', 'generational_model_key', 
                                       default='self_assembling_model')
            
            registry = WeightRegistry()
            
            if not registry.is_generational_enabled(model_key):
                _logger.info("世代叠加未启用: %s", model_key)
                self._generational_stack = None
                self._generational_loss = None
                return False
            
            # 加载世代堆栈
            self._generational_stack = registry.load_generational_stack(model_key)
            
            # 初始化认知一致性损失
            cfg = registry.get_generational_config(model_key)
            self._generational_loss = CognitiveConsistencyLoss(
                consistency_weight=cfg.get("consistency_loss_weight", 0.1),
                diversity_weight=cfg.get("diversity_weight", 0.01),
                ewc_weight=cfg.get("ewc_weight", 0.05),
                temperature=cfg.get("temperature", 2.0),
                history_decay=cfg.get("alpha_decay", 0.8),
            )
            
            self._generational_model_key = model_key
            
            _logger.info("世代堆栈初始化: %d 个世代", self._generational_stack.size)
            return True
            
        except Exception as e:
            _logger.warning("世代堆栈初始化失败: %s", e)
            self._generational_stack = None
            self._generational_loss = None
            return False

    def get_cognitive_gradient_info(self) -> Dict[str, Any]:
        """获取认知梯度信息
        
        Returns:
            包含认知梯度范数、方向余弦、Hilbert 重叠度等信息
        """
        if self._generational_stack is None or self._generational_stack.size < 2:
            return {"available": False}
        
        stack = self._generational_stack
        info = {"available": True, "stack_size": stack.size}
        
        # 最新认知梯度范数
        info["gradient_norm"] = stack.gradient_norm()
        
        # 梯度方向余弦（如果有3代以上）
        if stack.size >= 3:
            info["gradient_direction_cosine"] = stack.gradient_direction_cosine()
        
        # Hilbert 重叠度
        info["hilbert_overlap_latest"] = stack.hilbert_overlap()
        
        # 各世代摘要
        info["generations"] = [g.to_dict() for g in stack.generations]
        
        return info

    # ── [P375] 把可训练组件推到世代分片栈 ──

    def push_trainable_generation(self, phase: str = "unified",
                                   loss: float = 0.0) -> bool:
        """把所有可训练组件的权重推到世代分片栈。

        在 epoch 末调用，形成世代认知叠加态。
        """
        if getattr(self, '_generational_stack', None) is None:
            return False

        try:
            # 收集所有组件的 state_dict
            state_dict = {}
            comps = getattr(self, '_trainable_components', {})
            for name, comp in comps.items():
                if comp is not None and hasattr(comp, 'state_dict'):
                    try:
                        sd = comp.state_dict()
                        # 加前缀避免不同组件同名 key 冲突
                        for k, v in sd.items():
                            state_dict[f"{name}.{k}"] = v.detach().cpu()
                    except Exception as e:
                        # P543-包4b: 原裸吞 pass —— 组件权重不进世代栈，世代回滚时该组件回到旧值/初始值。
                        _logger.warning(
                            "[P543] 组件 state_dict 失败，该组件权重不进世代栈: name=%s err=%s",
                            name, str(e)[:120],
                        )

            if not state_dict:
                return False

            # 推到世代栈
            stack = self._generational_stack
            stack.push(
                weights=state_dict,
                phase=phase,
                loss=loss,
            )
            _logger.info("[P375] 世代分片: 推入 %d 个组件权重，世代数=%d",
                        len(comps), stack.size)
            # [训练留痕] 把当前世代权重写入 provenance 衍生链（证明权重是
            # 训练产物而非初始随机值）；独立开关，异常不阻断主流程。
            self._record_weight_provenance(state_dict, loss=loss, phase=phase)
            # [P445-G4] 梯度回灌：推代后立即消费演化方向（振荡回归检测 →
            # 写引擎状态/可选 LR 门控），闭环"认知梯度→训练反馈"。
            self._apply_cognitive_gradient_gate(stack, loss)
            return True

        except Exception as e:
            _logger.debug("[P375] 世代分片推送失败: %s", e)
            return False

    def _record_weight_provenance(self, state_dict: Dict[str, Any],
                                  loss: float = 0.0,
                                  phase: str = "unified") -> bool:
        """把当前世代权重写入 provenance 衍生链（训练留痕）。

        此前 ProvenanceTracker 仅在种子加载环节调用，全脑训练引擎零调用，
        存盘权重无法自证是训练产物。本方法在 epoch 末世代推送时：
        首次以当前权重注册基线节点，之后每代 derive 一条 SELF_IMPROVE
        节点（含权重哈希与相对父代的参数变化量 delta_norm）。

        开关：unified_training.weight_provenance.enabled（默认开）。
        性能：torch CPU 张量经 np.asarray 零拷贝转 numpy；哈希按张量逐个
        计算、随用随释放，峰值为单个最大张量，epoch 末一次性调用。
        """
        try:
            import time as _time
            import numpy as _np
            from common.L3_0_base.config.config_router import load_yaml_config
            _cfg = load_yaml_config("unified_training", required=False) or {}
            _prov_cfg = _cfg.get("weight_provenance", {}) or {}
            if not bool(_prov_cfg.get("enabled", True)):
                return False

            from common.L2_0_tools.weights.provenance import (
                ProvenanceTracker, DerivationMethod)
            if getattr(self, "_prov_tracker", None) is None:
                self._prov_tracker = ProvenanceTracker()
            tracker = self._prov_tracker

            model_key = getattr(self, "_generational_model_key",
                                "whole_brain")
            weights_np = {k: _np.asarray(v)
                          for k, v in state_dict.items()}
            prev_id = getattr(self, "_prov_last_id", None)
            step = int(getattr(self, "_prov_steps", 0)) + 1
            ts = int(_time.time())

            if prev_id is None or tracker.get_node(prev_id) is None:
                node_id = f"{model_key}-gen0"
                if tracker.get_node(node_id) is not None:
                    node_id = f"{model_key}-gen0-{ts}"
                tracker.register_seed(
                    node_id, source_model=model_key,
                    weights=weights_np,
                    metadata={"phase": phase, "loss": loss})
            else:
                parent_np = getattr(self, "_prov_last_weights", None)
                node_id = f"{model_key}-gen{step}"
                if tracker.get_node(node_id) is not None:
                    node_id = f"{model_key}-gen{step}-{ts}"
                tracker.derive(
                    node_id, parent_id=prev_id,
                    derivation_method=DerivationMethod.SELF_IMPROVE,
                    weights=weights_np, parent_weights=parent_np,
                    training_steps=1,
                    metadata={"phase": phase, "loss": loss})

            self._prov_last_id = node_id
            self._prov_last_weights = weights_np
            self._prov_steps = step
            _logger.info("[训练留痕] provenance 节点已记录: %s (delta 见链)",
                         node_id)
            return True
        except Exception as e:  # noqa: BLE001 — L8 不阻断
            _logger.debug("[训练留痕] provenance 记录失败(不阻断): %s", e)
            return False

    # ── [P445-G4] 认知梯度回灌训练反馈（控制闭环度≈0% 修复） ──

    def _get_cognitive_gradient_cfg(self) -> Dict[str, Any]:
        """读取 cognitive_gradient 配置段（P363 不硬编码；缺失→全默认=门控关，零回归）。

        走 config_router（unified_training.yaml 顶层 ``cognitive_gradient:``）。
        结果缓存于 self._cognitive_gradient_cfg_cache。
        """
        cached = getattr(self, "_cognitive_gradient_cfg_cache", None)
        if cached is not None:
            return cached
        cfg: Dict[str, Any] = {}
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            data = load_yaml_config("unified_training", required=False) or {}
            cfg = data.get("cognitive_gradient", {}) or {}
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("[P445-G4] cognitive_gradient 配置读取失败(用默认): %s", e)
            cfg = {}
        self._cognitive_gradient_cfg_cache = cfg
        return cfg

    def _decay_optimizer_lr(self, factor: float) -> None:
        """按 factor 衰减全部优化器参数组 lr（门控用）。

        只改 ``param_groups['lr']``，不重建优化器、不碰梯度图/计算图——
        P145「单组件独立优化器/独立 backward」红线不触；不加第二个 loss。
        """
        factor = max(0.05, min(float(factor), 1.0))  # 钳位：最多 ×0.05、不放大
        opts = []
        if getattr(self, "optimizer", None) is not None:
            opts.append(self.optimizer)
        if getattr(self, "_merged_optimizer", None) is not None:
            opts.append(self._merged_optimizer)
        for opt in opts:
            for pg in getattr(opt, "param_groups", []) or []:
                old = float(pg.get("lr", 0.0) or 0.0)
                pg["lr"] = old * factor

    def _apply_cognitive_gradient_gate(self, stack: Any, loss: float) -> None:
        """世代入栈后消费演化方向：振荡回归检测 → 写引擎状态/可选 LR 门控。

        闭环（P445「认知梯度算而不消费，控制闭环度≈0%」修复）：
          ① 状态回写 self._last_cognitive_regression（外部监控/回调可读）；
          ② 配置 ``cognitive_gradient.gate_lr_on_regression=true`` 且检测到
             oscillation_regression 时，按 ``factor`` 衰减优化器 lr（门控，
             不加第二 loss、不改统一训练损失本身）。
        L8：任何异常降级为 debug 日志，绝不阻断训练主循环。
        """
        try:
            if stack is None or getattr(stack, "size", 0) < 3:
                return
            report = stack.detect_cognitive_regression(allow_rollback=False)
            self._last_cognitive_regression = {
                "cosine": float(report.get("cosine", 0.0)),
                "state": str(report.get("state", "unknown")),
                "alert": bool(report.get("alert", False)),
                "generation": int(getattr(stack, "size", 0)),
                "loss": float(loss),
            }
            if not self._last_cognitive_regression["alert"]:
                return
            cfg = self._get_cognitive_gradient_cfg()
            # [2026-10-08 下沉恢复] 纠正端：认知振荡/萎缩时主动再生（revive），
            # 补上 P0 病灶"只度量不纠正"（CognitiveRegenerationMixin）
            if cfg.get("regenerate_on_regression", False) and stack is not None:
                try:
                    regen_report = self._regenerate_cognitive_stack(stack)
                    _logger.warning(
                        "[再生] 认知主动再生: regen=%s strategy=%s reason=%s",
                        regen_report.get("regen"), regen_report.get("strategy"),
                        regen_report.get("reason"))
                except Exception as _regen_exc:  # noqa: BLE001 — L8
                    _logger.debug("[再生] 认知再生降级(继续训练): %s", _regen_exc)
            if not cfg.get("gate_lr_on_regression", False):
                _logger.warning(
                    "[P445-G4] 认知振荡回归检测: cosine=%.3f state=%s "
                    "(LR门控未开启 cognitive_gradient.gate_lr_on_regression，仅记录状态)",
                    self._last_cognitive_regression["cosine"],
                    self._last_cognitive_regression["state"])
                return
            factor = float(cfg.get("factor", 0.5))
            self._decay_optimizer_lr(factor)
            _logger.warning(
                "[P445-G4] 认知振荡回归门控触发: cosine=%.3f → 优化器 lr × %.3f",
                self._last_cognitive_regression["cosine"], factor)
        except Exception as e:  # noqa: BLE001 — L8
            _logger.debug("[P445-G4] 梯度回灌降级(继续训练): %s", e)

    # ── [MTP 2026-08-30] 多 Token 预测推测解码 — 训练损失 ──

    def set_mtp_config(self, loss_weight: float = 0.0,
                        num_draft_tokens: int = 1,
                        mtp_head: Optional[Any] = None) -> None:
        """配置 MTP 多 Token 预测训练损失

        Args:
            loss_weight: MTP 损失权重（0.0 表示关闭，建议 0.1-0.3）
            num_draft_tokens: 预测未来 token 数量
            mtp_head: MTP 头模块（需要实现 forward 方法，输入隐藏状态，输出未来 token logits）
        """
        self._mtp_loss_weight = loss_weight
        self._mtp_num_draft_tokens = num_draft_tokens
        self._mtp_head = mtp_head
        self._mtp_loss_stats["enabled"] = loss_weight > 0 and mtp_head is not None
        _logger.info(
            "MTP 训练损失配置: weight=%.3f, draft_tokens=%d, head=%s",
            loss_weight, num_draft_tokens,
            "registered" if mtp_head is not None else "none")


    # ── [P155 2026-09-01] 训练推理循环引擎 — 在线持续学习闭环 ──

    # [P369] init_train_infer_loop() 旧方法已删除（350行死代码）
    # 新路径：load_trainable_components_from_config("unified_training") + unified_train_step()
    # 旧路径直接实例化独立编码器，已被配置化组件注册替代。


    # [P168] 语言组已提取到 whole_brain_language_mixin.py

__all__ = ["WholeBrainTrainingEngine"]
















