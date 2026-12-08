# -*- coding: utf-8 -*-
"""
认知矩阵核心 — 真正的主模型（PyTorch 可微版）

架构定位：
  认知矩阵（CognitiveMatrixCore）是核心，Transformer/视觉编码器/SNN 等
  都是它的编解码组件，负责把外部信息编码进矩阵，或从矩阵解码出输出。

  矩阵状态 = 动态数据（4D 张量 + 波 + 吸引子）
  模型权重 = 静态参数（编解码器的可训练参数 + 矩阵塑性参数）

数据流：
  输入 → 编码器 → 矩阵状态更新 → 波传播 → 吸引子形成 → 解码器 → 输出

关键改动 [2026-07-18]:
  - 4D 状态张量从 numpy 改为 torch.Tensor (float32)，支持 autograd
  - 塑性参数从 dict 改为 torch.nn.Parameter，支持反向传播
  - 波传播、吸引子动力学用可微操作重写
  - 新增矩阵状态预测损失接口: predict_next_state() / compute_matrix_prediction_loss()
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import logging
import time
import numpy as np
from typing import Dict, Any, Optional, List, Tuple

from common.L3_0_base import BaseModule, BaseSingleton
from common.L3_0_base.models_neural.module_builder import ModuleBuilder


def _vocab_capacity() -> int:
    """概念流解码器词表容量（统一配置读取，缺省 500 兼容旧链路）

    [Phase 9-词汇 P0-2] 旧硬编码 vocab_size=500 → 读 configs/model/language_vocab.yaml
    的 initial_capacity（2026-08-02 频率重建后 2048）。
    [Phase 10-补丁5] 消灭散落硬编码 → 统一委托 vocab_config.get_vocab_capacity。
    """
    from common.L1_0_definitions.config.vocab_config import get_vocab_capacity
    return get_vocab_capacity()

from ._types import MatrixState
# [P288] 自主空闲回路 Mixin（记忆回放 + 波演化，P168 Mixin 模式）
from .autonomous_mixin import AutonomousLoopMixin
# [P447] 念头生成 Mixin（触发源枚举 + 通路优先级 → 行为倾向，P168 Mixin 模式）
from .thought_mixin import ThoughtGenerationMixin
# [P301] Delta-rule状态更新Mixin（增量更新替代完全替换）
from .delta_rule_mixin import DeltaRuleStateMixin
# [P301] 时间队列状态Mixin（中期记忆）
from .temporal_queue_mixin import TemporalQueueMixin
# [P168] 状态工具 Mixin（导出/导入/几何转换）
from .state_mixin import StateUtilsMixin
# [P168] 组件注册与权重分离 Mixin
from .component_registry_mixin import ComponentRegistryMixin
# [2026-10-02] 空间感知融合 Mixin（空间注意力梯度 → 矩阵4D状态，P168 Mixin 模式）
from .spatial_attention_fusion_mixin import SpatialAttentionFusionMixin
# [P492] 自适应波传播循环 Mixin（语言区 P182 机制扩散到认知矩阵，P168 Mixin 模式）
from .adaptive_wave_mixin import CognitiveMatrixAdaptiveWaveMixin

logger = logging.getLogger("CognitiveMatrixCore")


from common.L4_1_models.matrix.matrix_concept_decoder_mixin import MatrixConceptDecoderMixin
from common.L4_1_models.matrix.compression_compat_mixin import CompressionCompatMixin
# [P752] matrix 断裂恢复：恢复 compute_end_to_end_loss / train_consciousness_step
# （768aa141 移出后 4 处活调用点悬空；恢复源 git 768aa141^ 快照）
from common.L4_1_models.matrix.matrix_e2e_consciousness_mixin import MatrixE2EConsciousnessMixin
# [P757] 意识反馈回注 Mixin：把读出的 7 维意识指标调制回 spontaneous_evolve 演化
# （涌现→自读→调制→再涌现闭环；enabled 默认 false，配置化，零回归）
# 编号冲突：P756 被他线分布式 C 档第四步占用，本线改用 P757。
from common.L4_1_models.matrix.consciousness_feedback_mixin import ConsciousnessFeedbackMixin

# [P768] TSN 潜在偏置注入 spontaneous_evolve + 学习先验生成源替换 imagine
# （O1: TSN 128D 演化潜在投影偏置注入 4D 状态；O3: sample_prior 替换 N(0,I) 落 imagination 槽）
from common.L4_1_models.matrix.p768_tsn_imagination_mixin import P768TsnImaginationMixin


class CognitiveMatrixCore(SpatialAttentionFusionMixin, CompressionCompatMixin, MatrixE2EConsciousnessMixin, ConsciousnessFeedbackMixin, P768TsnImaginationMixin, MatrixConceptDecoderMixin, AutonomousLoopMixin, ThoughtGenerationMixin, DeltaRuleStateMixin, TemporalQueueMixin, CognitiveMatrixAdaptiveWaveMixin, nn.Module,
                     BaseModule, BaseSingleton, StateUtilsMixin, ComponentRegistryMixin):
    """
    认知矩阵核心 — 系统的真正主模型（支持反向传播）

    职责：
    1. 持有 4D 认知状态张量（动态数据）— 可训练
    2. 管理编解码器（静态权重组件）
    3. 驱动波传播/吸引子/塑性等矩阵动力学 — 可微
    4. 统一注册和调用所有认知组件

    关键设计:
      - state.tensor: torch.nn.Parameter(float32) — 状态张量支持反向传播
      - plasticity 参数: torch.nn.Parameter — 塑性参数支持反向传播
      - 波传播用可微操作：torch.roll + 软阈值
      - 吸引子形成用可微操作：torch.sign + torch.clamp
    """

    _instance = None

    @staticmethod
    def _get_default_layer_config() -> List[Dict[str, Any]]:
        """扩展层配置：6层深度网络 + 残差连接 + 层归一化

        架构：input_proj → norm → gelu → hidden → norm → gelu → hidden → norm → output
        比3层默认配置具有更强的表达能力和梯度流动
        """
        return [
            {
                'name': 'input_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${input_dim}',
                    'out_features': '${hidden_dim}',
                }
            },
            {
                'name': 'norm_1',
                'type': 'LayerNorm',
                'args': {
                    'normalized_shape': '${hidden_dim}',
                }
            },
            {
                'name': 'activation_1',
                'type': 'GELU',
                'args': {}
            },
            {
                'name': 'hidden_1',
                'type': 'Linear',
                'args': {
                    'in_features': '${hidden_dim}',
                    'out_features': '${hidden_dim}',
                }
            },
            {
                'name': 'norm_2',
                'type': 'LayerNorm',
                'args': {
                    'normalized_shape': '${hidden_dim}',
                }
            },
            {
                'name': 'activation_2',
                'type': 'GELU',
                'args': {}
            },
            {
                'name': 'hidden_2',
                'type': 'Linear',
                'args': {
                    'in_features': '${hidden_dim}',
                    'out_features': '${hidden_dim}',
                }
            },
            {
                'name': 'norm_3',
                'type': 'LayerNorm',
                'args': {
                    'normalized_shape': '${hidden_dim}',
                }
            },
            {
                'name': 'output_projection',
                'type': 'Linear',
                'args': {
                    'in_features': '${hidden_dim}',
                    'out_features': '${output_dim}',
                }
            },
        ]

    def __init__(self, time_steps: int = 16,
                 entity_dim: int = 128,
                 relation_dim: int = 64,
                 state_dim: int = 256,
                 hardware_profile: Any = None,
                 separation_manager: Any = None,
                 layer_config: Optional[List[Dict[str, Any]]] = None):
        # [系统侧跑通 2026-08-10] 统一维度强制对齐 arch_dims（单一来源真正落地）。
        # 根因：多个构造点（model_registry 早期路径/dynamic 注入/dual_camera_learner
        # 重置单例等）曾以历史硬编码 entity=64 实例化 core，且早于注册中心预热 → 装配
        # core (64) 与训练产物/注册中心 (128) 漂移 → e2e loss 每 tick 失败 + 权重整体拒载。
        # 修复：任何路径构造 core 都以 arch_dims 为权威（L8：注册中心不可用保留显式参数）。
        try:
            from common.L4_1_models.matrix.dim_registry import ArchitectureDims
            _dims = ArchitectureDims.get_instance()
            if getattr(_dims, "ok", False):
                _before = (time_steps, entity_dim, relation_dim, state_dim)
                time_steps = int(getattr(_dims, "time_steps", time_steps) or time_steps)
                entity_dim = int(getattr(_dims, "entity_dim", entity_dim) or entity_dim)
                relation_dim = int(getattr(_dims, "relation_dim", relation_dim) or relation_dim)
                state_dim = int(getattr(_dims, "state_dim", state_dim) or state_dim)
                if _before != (time_steps, entity_dim, relation_dim, state_dim):
                    # [P494 修复] 统一维度机制生效（构造维度对齐注册中心防漂移），
                    # 非缺陷；原每次构造打 warning → 降级为 debug（同空种群/子空间模式）。
                    logger.debug("[统一维度] core 参数对齐 arch_dims: %s → (%d, %d, %d, %d)",
                                   _before, time_steps, entity_dim, relation_dim, state_dim)
        except Exception as e:  # noqa: BLE001 — L8 降级保留显式参数
            logger.debug("__init__ 执行失败: %s", e)
        if getattr(self, '_initialized', False):
            return
        nn.Module.__init__(self)
        BaseModule.__init__(self, name='CognitiveMatrixCore')
        self._initialized = True
        # [P492] 初始化自适应波传播循环配置（语言区 P182 机制扩散；默认 adaptive_loops=False 安全）
        self._init_adaptive_wave()

        if layer_config is None:
            layer_config = self._get_default_layer_config()
            logger.debug("使用默认层配置，建议通过 layer_config 参数注入")

        context = {
            'input_dim': state_dim,
            'hidden_dim': state_dim * 2,
            'output_dim': state_dim,
        }
        self._layer_config = layer_config
        self._built_layers = ModuleBuilder.build_layers(self, layer_config, context)

        self.time_steps = time_steps
        self.entity_dim = entity_dim
        self.relation_dim = relation_dim
        self.state_dim = state_dim

        # === 状态（动态数据）—— 改为可训练参数 ===
        state_tensor = torch.zeros(
            (time_steps, entity_dim, relation_dim, state_dim),
            dtype=torch.float32, requires_grad=True
        )
        # [P287-3 设备调度] 矩阵主路径设计留在 CPU（用户约束 2026-09-13）：
        # 利用 CPU 分支预测 + 状态张量小（8MB）同步开销低；训练重计算
        # （concept_decoder/four_head 等）由 DeviceRole 注册表
        # （configs/common/hardware/device_role_registry.yaml）分流 XPU（Arc 130T 实测可用）。
        self._state_param = nn.Parameter(state_tensor)

        self._state_meta = {
            'updates': 0,
            'wave_cycles': 0,
            'coherence': 0.0,
            'grounding_source': 'external',  # [P465] 外部感知=external / 内源梦境=internal
        }
        self._time_idx = 0
        self._attention_weights = None
        self._history = []

        # === 塑性参数（可学习的矩阵参数）—— 改为可训练参数 ===
        self.plasticity = nn.ParameterDict({
            'alpha': nn.Parameter(torch.tensor(0.3, dtype=torch.float32), requires_grad=True),
            'beta': nn.Parameter(torch.tensor(0.4, dtype=torch.float32), requires_grad=True),
            'gamma': nn.Parameter(torch.tensor(0.3, dtype=torch.float32), requires_grad=True),
            'decay': nn.Parameter(torch.tensor(0.01, dtype=torch.float32), requires_grad=True),
            'learning_rate': nn.Parameter(torch.tensor(0.001, dtype=torch.float32), requires_grad=True),
        })

        # === 状态融合门控层（可微更新）===
        # 关键：让输入特征通过可训练的门控与当前状态融合，
        # 而不是硬写入。这样梯度可以从 loss 流回 state_param。
        state_total_dim = time_steps * entity_dim * relation_dim * state_dim
        self._state_flat_dim = state_total_dim
        # 修复: 原始 Linear(state_total_dim, state_total_dim) 参数量>1万亿，不可行
        # 改用低维门控 + 广播方式
        input_feat_dim = entity_dim + relation_dim + state_dim
        self._fusion_gate = nn.Sequential(
            nn.Linear(input_feat_dim + state_dim, state_dim),
            nn.Sigmoid()
        )
        # 输入投影：将多模态输入映射到状态空间
        self._input_proj = nn.Linear(input_feat_dim, state_dim)
        # 波传播演化网络（可微）
        self._wave_evolver = nn.Sequential(
            nn.Conv3d(in_channels=state_dim, out_channels=state_dim, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=state_dim),
            nn.GELU(),
            nn.Conv3d(in_channels=state_dim, out_channels=state_dim, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=state_dim),
        )

        # === 意识解码器（阶段3：训练驱动的意识涌现）===
        # 设计要点：直接 flatten 4D 状态会产生 ~2M 维输入，导致 Linear 层参数爆炸（10亿+）。
        # 解决方案：用 mean+std 双池化把 (T, E, R, S) 压缩到 2*S 维紧凑表征，
        # 既保留了时序+空间分布信息，又把参数降到 ~1M 量级，CPU 可训练。
        hidden_size = state_dim * 2
        compact_dim = state_dim * 2  # mean_pool + std_pool 各 state_dim 维
        self.consciousness_decoder = nn.Sequential(
            nn.Linear(compact_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, state_dim),  # 输出到语义空间
        )
        # 意识特征预测器：从紧凑表征预测意识指标（不是手工公式）
        self.consciousness_predictor = nn.Sequential(
            nn.Linear(compact_dim, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 7),  # eci, phi, gwt, activation, coherence, valence, arousal
        )
        # 初始化为预训练前的基础值
        self._decoder_trained = False

        # [P152优化] 序列输出投影：将compact表征投影到序列维度，用于LM Head
        # 解决从四维state提取hidden state导致的梯度消失问题
        self.sequence_projection = nn.Sequential(
            nn.Linear(compact_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        # [P152优化] 意识解码投影：将prediction投影到序列维度
        self.prediction_projection = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        # [P152优化] 概念解码投影：将concept_logits投影到序列维度
        self.concept_projection = nn.Sequential(
            nn.Linear(2048, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        # [P152优化] 序列融合门控：自适应融合多源信息
        self.sequence_fusion_gate = nn.Sequential(
            nn.Linear(128 * 4, 128),
            nn.Sigmoid(),
        )

        # === 概念流解码器（输出侧：从矩阵状态生成字级语言输出）===
        # 关键：端到端可微，支持反向传播训练认知矩阵核心
        # [补丁41] 骨架配置驱动（_build_concept_decoder：lstm / transformer）
        # [P118-修复 2026-08-29] 多候选路径自动回退，避免单一路径缺失导致随机初始化
        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', '..', '..', '..')
        )
        pretrained_path = self._find_pretrained_weights(project_root)
        if pretrained_path is None:
            logger.warning("未找到预训练权重（所有候选路径均缺失），概念流解码器将随机初始化")
        self.concept_decoder = self._build_concept_decoder(pretrained_path, state_dim)
        self._concept_decoder_optimizer = None
        # [补丁40] BPE 解码器懒加载缓存 + 知识底座注入（qwen_bpe 模式）
        self._bpe_decoder = None
        self._init_concept_decoder_knowledge()

        # === 四分离管理中心（可选，通过依赖注入传入）===
        self._separation_manager = separation_manager

        self._hardware = hardware_profile

        # === 无明慢变量调制器（可选，通过依赖注入传入）===
        self._avidya_modulator = None

        # P1-1: 将 concept_decoder 注册到 OpenVINO 推理调度器（NPU/GPU 推理）
        self._register_concept_decoder_to_inference_backend()

        logger.info(
            "认知矩阵核心初始化完成: [%d, %d, %d, %d] (PyTorch可微版)",
            time_steps, entity_dim, relation_dim, state_dim
        )

    # [P168] 概念解码器组已提取到 matrix_concept_decoder_mixin.py

    # ═══════════════════════════════════════════
    # 无明慢变量调制器接口
    # ═══════════════════════════════════════════

    def set_avidya_modulator(self, modulator: Any) -> None:
        """注入无明慢变量调制器"""
        self._avidya_modulator = modulator
        logger.info("无明慢变量调制器已注入: %s", type(modulator).__name__ if modulator else None)

    def get_avidya_modulator(self) -> Optional[Any]:
        """获取无明慢变量调制器"""
        return self._avidya_modulator

    def get_avidya_decay_scale(self) -> float:
        """获取无明调制的衰减系数缩放比例"""
        if self._avidya_modulator is not None and hasattr(self._avidya_modulator, 'get_decay_scale'):
            return self._avidya_modulator.get_decay_scale()
        return 1.0

    def get_avidya_learning_rate_scale(self) -> float:
        """获取无明调制的学率缩放比例"""
        if self._avidya_modulator is not None and hasattr(self._avidya_modulator, 'get_learning_rate_scale'):
            return self._avidya_modulator.get_learning_rate_scale()
        return 1.0

    # ═══════════════════════════════════════════
    # 状态属性（兼容旧接口）
    # ═══════════════════════════════════════════

    @property
    def state(self):
        """兼容旧接口的状态对象"""
        class _StateProxy:
            def __init__(self, core):
                self._core = core
            @property
            def tensor(self):
                return self._core._state_param
            @tensor.setter
            def tensor(self, value):
                if isinstance(value, np.ndarray):
                    value = torch.from_numpy(value)
                with torch.no_grad():
                    self._core._state_param.copy_(value.to(torch.float32))
            @property
            def time_idx(self):
                return self._core._time_idx
            @time_idx.setter
            def time_idx(self, value):
                self._core._time_idx = value
            @property
            def attention_weights(self):
                return self._core._attention_weights
            @attention_weights.setter
            def attention_weights(self, value):
                self._core._attention_weights = value
            @property
            def history(self):
                return self._core._history
            @history.setter
            def history(self, value):
                self._core._history = value
            @property
            def meta(self):
                return self._core._state_meta
            @meta.setter
            def meta(self, value):
                self._core._state_meta = value
        return _StateProxy(self)

    # ═══════════════════════════════════════════
    # 组件注册（编解码器 + 辅助组件）
    # ═══════════════════════════════════════════

    # ═══════════════════════════════════════════
    # 核心操作：编码 → 更新 → 演化 → 解码（可微版）
    # ═══════════════════════════════════════════

    def encode(self, data: Any, encoder_name: str = 'text',
               **kwargs) -> torch.Tensor:
        # [P3 收口 2026-08-18] 降级零向量跟随参数设备（防 core 在 xpu 时 cpu 零向量混用）
        _dev = next(self.parameters()).device
        enc_entry = getattr(self, '_encoders', {}).get(encoder_name)
        if enc_entry is None:
            logger.warning("编码器不存在: %s", encoder_name)
            return torch.zeros(self.entity_dim, dtype=torch.float32, device=_dev)

        encoder = enc_entry['obj']
        try:
            if hasattr(encoder, 'encode'):
                feat = encoder.encode(data, **kwargs)
            elif hasattr(encoder, 'forward'):
                feat = encoder.forward(data, **kwargs)
            else:
                feat = encoder(data, **kwargs)

            # 修复: 某些编码器 (如 SelfAssemblingModel) 返回 tuple (logits, ...)，取第一个元素
            if isinstance(feat, (tuple, list)):
                feat = feat[0]

            if hasattr(feat, 'detach'):
                feat = feat.detach().cpu()
            if hasattr(feat, 'flatten'):
                feat = feat.flatten()
            if isinstance(feat, np.ndarray):
                feat = torch.from_numpy(feat)
            return feat.to(torch.float32)
        except Exception as e:
            logger.warning("编码失败 [%s]: %s", encoder_name, e)
            return torch.zeros(self.entity_dim, dtype=torch.float32, device=_dev)

    def update(self, *args, **kwargs) -> Dict[str, Any]:
        """[P494 修复] 对齐 wiring bootstrap_dual_cognitive 的 call_method=update 激活契约。

        原 CognitiveMatrixCore 主链无 update 方法（仅 multimodal variant 有），
        runtime_orchestrator 激活时调 update → "方法不可调用"（写了≠接上）。
        作为认知矩阵反射弧入口：有感知输入则编码入态，否则触发自主认知循环 tick，
        均代理到已存在的机制（encode / AutonomousLoopMixin.autonomous_tick），不引入新逻辑。
        """
        try:
            if args or kwargs:
                _inp = args[0] if args else kwargs.get("data", kwargs.get("input"))
                if _inp is not None and hasattr(self, "encode"):
                    _feat = self.encode(_inp)
                    _shape = list(_feat.shape) if hasattr(_feat, "shape") else None
                    return {"status": "encoded", "feat_shape": _shape}
            if hasattr(self, "autonomous_tick"):
                return self.autonomous_tick(force=True)
            return {"status": "noop"}
        except Exception as e:
            return {"status": "degraded", "error": str(e)}

    def _flatten_feat(self, feat, target_dim: int = None):
        """将输入特征展平为 1D tensor/array，并可选压缩到目标维度

        Args:
            feat: 输入特征（numpy或torch）
            target_dim: 目标维度，超过则mean pooling，不足则zero padding
        """
        if feat is None:
            return None
        if isinstance(feat, np.ndarray):
            if feat.ndim > 1:
                flat = feat.reshape(-1)
            else:
                flat = feat
            if target_dim is not None and len(flat) != target_dim:
                if len(flat) > target_dim:
                    chunk_size = len(flat) // target_dim
                    flat = flat[:chunk_size * target_dim].reshape(target_dim, chunk_size).mean(axis=1)
                else:
                    padded = np.zeros(target_dim, dtype=flat.dtype)
                    padded[:len(flat)] = flat
                    flat = padded
            return flat
        if isinstance(feat, torch.Tensor):
            if feat.dim() > 1:
                flat = feat.reshape(-1)
            else:
                flat = feat
            if target_dim is not None and flat.shape[0] != target_dim:
                if flat.shape[0] > target_dim:
                    chunk_size = flat.shape[0] // target_dim
                    flat = flat[:chunk_size * target_dim].reshape(target_dim, chunk_size).mean(dim=1)
                else:
                    padded = torch.zeros(target_dim, device=flat.device, dtype=flat.dtype)
                    padded[:flat.shape[0]] = flat
                    flat = padded
            return flat
        return feat

    def _fuse_state(self, input_feat_flat: torch.Tensor) -> torch.Tensor:
        """可微状态融合：输入特征通过门控与当前状态融合

        关键：整个过程在计算图中，梯度可从 loss 流回 _state_param。
        这是让矩阵"活"起来的核心——不再是硬写入，而是可训练的融合。

        Args:
            input_feat_flat: [entity_dim + relation_dim + state_dim] 输入特征
        Returns:
            融合后的新状态张量 (time_steps, entity_dim, relation_dim, state_dim)
        """
        current_state = self._state_param  # (T, E, R, S) 带梯度
        self._state_meta['grounding_source'] = 'external'  # [P465] 外部感知驱动标记

        # Lazy init: 单例守卫可能跳过 __init__，补充创建 _input_proj 和 _fusion_gate
        if not hasattr(self, '_input_proj'):
            state_total_dim = self.time_steps * self.entity_dim * self.relation_dim * self.state_dim
            self._state_flat_dim = state_total_dim
            # 修复: 原始设计 _fusion_gate 的 Linear(state_total_dim, state_total_dim) 参数量>1万亿
            # 改用低维门控 + 广播方式，参数量从1.1万亿降到几万
            input_feat_dim = self.entity_dim + self.relation_dim + self.state_dim
            self._input_proj = nn.Linear(input_feat_dim, self.state_dim)
            self._fusion_gate = nn.Sequential(
                nn.Linear(input_feat_dim + self.state_dim, self.state_dim),
                nn.Sigmoid()
            )
            # [P152修复] lazy创建后立即移到当前设备，避免CPU/XPU设备不兼容
            self._input_proj = self._input_proj.to(current_state.device)
            self._fusion_gate = self._fusion_gate.to(current_state.device)
            logger.warning("_input_proj/_fusion_gate 通过 lazy init 补充创建（低维门控优化版）")

        # 投影输入到状态空间 (state_dim,)
        projected_input = self._input_proj(input_feat_flat)

        # 用状态均值计算门控 (避免万亿参数的Linear)
        state_mean = current_state.mean(dim=(0, 1, 2))  # (state_dim,)
        gate_input = torch.cat([input_feat_flat, state_mean], dim=-1)
        gate = self._fusion_gate(gate_input)  # (state_dim,)

        # 广播融合: (T, E, R, S) * (S,) + (1-S,) * (S,)
        fused_state = gate * current_state + (1.0 - gate) * projected_input

        # 历史衰减（也是可微的）——使用可训练参数参与计算图
        decay = torch.clamp(self.plasticity['decay'], min=0.0, max=0.5)
        fused_state = fused_state * (1.0 - decay)

        return fused_state

    def _wave_evolve(self, state_tensor: torch.Tensor, steps: int = 1) -> torch.Tensor:
        """可微波传播演化

        使用 3D 卷积网络模拟波的扩散和干涉，完全在计算图中。

        Args:
            state_tensor: (T, E, R, S) 状态张量
            steps: 演化步数
        Returns:
            演化后的状态张量
        """
        # Lazy init: 单例守卫可能跳过 __init__，补充创建 _wave_evolver
        if not hasattr(self, '_wave_evolver'):
            state_dim = getattr(self, 'state_dim', 256)
            self._wave_evolver = nn.Sequential(
                nn.Conv3d(in_channels=state_dim, out_channels=state_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv3d(in_channels=state_dim, out_channels=state_dim, kernel_size=3, padding=1),
            )
            logger.warning("_wave_evolver 通过 lazy init 补充创建（单例守卫跳过了 __init__）")

        # 变换形状以适配 Conv3d: (T, E, R, S) -> (1, S, T, E, R)
        # Conv3d 输入: (batch, channels, depth, height, width)
            self._wave_evolver = self._wave_evolver.to(state_tensor.device)
        # [P492] 自适应波传播循环：adaptive_loops 开启时按状态复杂度动态计算步数
        #（语言区 P182 机制扩散）；默认关闭时 steps 保持调用方传入（数学等价）。
        steps = self.resolve_wave_steps(state_tensor, steps)
        x = state_tensor.permute(3, 0, 1, 2).unsqueeze(0)  # (1, S, T, E, R)

        for _ in range(steps):
            residual = x
            x = self._wave_evolver(x)
            x = x + residual  # 残差连接
            # 软阈值（可微）
            threshold = torch.mean(torch.abs(x)) * 0.3
            x = torch.sign(x) * torch.clamp(torch.abs(x) - threshold, min=0)

        # 恢复形状: (1, S, T, E, R) -> (T, E, R, S)
        evolved = x.squeeze(0).permute(1, 2, 3, 0)
        return evolved

    def decode(self, decoder_name: str = 'text',
               query: Optional[torch.Tensor] = None,
               **kwargs) -> Any:
        dec_entry = getattr(self, '_decoders', {}).get(decoder_name)
        if dec_entry is None:
            logger.warning("解码器不存在: %s", decoder_name)
            return None

        if query is not None:
            self._compute_attention(query)

        state_vec = self.get_current_state()

        decoder = dec_entry['obj']
        try:
            if hasattr(decoder, 'decode'):
                return decoder.decode(state_vec, **kwargs)
            elif hasattr(decoder, 'forward'):
                return decoder.forward(state_vec, **kwargs)
            else:
                return decoder(state_vec, **kwargs)
        except Exception as e:
            logger.warning("解码失败 [%s]: %s", decoder_name, e)
            return None

    def generate_concept_stream(self, max_len: int = 64, temperature: float = 0.8,
                                top_k: int = 50, enable_world_model: bool = False,
                                external_semantic=None, **kwargs) -> dict:
        """[P558] 概念流生成接口（对齐多模态时间同步器契约）

        从认知状态自回归生成概念流 token（内部默想语言——非外部对话通道）：
        起始 token → 解码器 forward(input_ids, state_condition) → 采样下一 token
        → 循环 max_len。与语言核心（FourHeadLanguageModel.generate，token 驱动）
        为两条通道：本方法由认知状态（latent）驱动，模拟人脑默想时语言文字同步涌现。
        L8：解码器缺失/异常 → 返回空文本不 crash。
        词表映射：tokenizer 未接入 → 降级紧凑数字表示（_decode_tokens_to_text，
        真实文本待接入 char/BPE 词表后替换，登记待办）。
        """
        try:
            dec = None
            if hasattr(self, "_decoders"):
                _d = getattr(self, "_decoders", {}) or {}
                dec = _d.get("text", {}).get("obj")
            if dec is None:
                dec = getattr(self, "concept_decoder", None)
            if dec is None:
                return {'text': "", 'world_model_active': False,
                        'world_model_prediction': None}
            # [契约解包] dec 子树若被 apply_checkpointing 包成 CheckpointWrapper，
            #   其内部 ParameterList/ModuleList[i] 会抛 not subscriptable；遇包装器即
            #   setattr 重挂同一 .module（Parameter 不复制）。不吞业务异常，交外层 L8 兜底。
            from common.L2_0_tools.training.train_system.gradient_checkpoint import (
                CheckpointWrapper as _CW,
            )
            if _CW is not None:
                def _uw_ckpt(_m):
                    if not isinstance(_m, torch.nn.Module):
                        return
                    for _n, _c in list(_m.named_children()):
                        if isinstance(_c, _CW):
                            setattr(_m, _n, _c.module)
                            _uw_ckpt(_c.module)
                        else:
                            _uw_ckpt(_c)
                _uw_ckpt(dec)
            state_cond = self._get_compact_state().unsqueeze(0)  # (1, 2*S) 紧凑状态
            device = next(dec.parameters()).device
            input_ids = torch.full((1, 1), 0, dtype=torch.long, device=device)
            toks = []
            with torch.no_grad():
                for _ in range(max(1, int(max_len))):
                    out = dec.forward(input_ids, state_cond)
                    logits = out["logits"][:, -1, :]
                    logits = logits / max(float(temperature), 1e-6)
                    if int(top_k) > 0:
                        v, _ = torch.topk(logits, min(int(top_k), logits.size(-1)))
                        logits[logits < v[..., -1:]] = -float("inf")
                    probs = torch.softmax(logits, dim=-1)
                    nxt = torch.multinomial(probs, 1)
                    tok = int(nxt.item())
                    toks.append(tok)
                    if tok == 0:  # 起始符/停止符
                        break
                    input_ids = torch.cat([input_ids, nxt], dim=1)
            text = self._decode_tokens_to_text(toks)
            return {'text': text or "", 'world_model_active': False,
                    'world_model_prediction': None}
        except Exception as e:  # noqa: BLE001 — L8 概念流生成失败不阻断
            logger.warning("概念流生成失败: %s", e)
            return {'text': "", 'world_model_active': False,
                    'world_model_prediction': None}

    # ═══════════════════════════════════════════
    # 状态查询
    # ═══════════════════════════════════════════

    def _decode_tokens_to_text(self, token_ids: Any) -> Optional[str]:
        """兼容接口：把 token id 序列解码为文本（e2e_language_bridge:700 / weight_hot_switch:253 调用）。

        [P558] 真实词表映射：unified_vocab_freq.json tokens（char 2048，id→字符）。
        特殊符（<PAD>/<UNK>/<CLS> 等）跳过不进入文本；文件缺失/解析失败 → 降级紧凑数字表示。
        """
        try:
            if token_ids is None:
                return None
            if isinstance(token_ids, torch.Tensor):
                token_ids = token_ids.tolist()
            if isinstance(token_ids, (list, tuple)):
                vocab = self._load_char_vocab()
                if not vocab:
                    return ",".join(str(int(t)) for t in token_ids)
                parts = []
                for t in token_ids:
                    ch = vocab.get(str(int(t)))
                    if ch is None or ch.startswith("<"):
                        continue  # 特殊符不进入文本
                    parts.append(ch)
                return "".join(parts)
            return str(token_ids)
        except Exception as e:
            logger.warning("token 解码失败: %s", e)
            return None

    def _load_char_vocab(self) -> Dict[str, str]:
        """懒加载 char 词表（unified_vocab_freq.json tokens：id→字符）。

        L8：文件缺失/解析失败 → 空表（调用方降级数字表示）。
        """
        if getattr(self, "_char_vocab_cache", None) is not None:
            return self._char_vocab_cache
        vocab: Dict[str, str] = {}
        try:
            from common.L5_0_core.path_canon import path_canon
            import json
            p = path_canon.canonicalize(
                "data/datasets/text/vocab/unified_vocab_freq.json")
            with open(p, "r", encoding="utf-8") as f:
                vocab = json.load(f).get("tokens") or {}
        except Exception as e:  # noqa: BLE001 — L8 词表缺失降级
            logger.warning("char 词表加载失败（降级数字表示）: %s", str(e)[:60])
            vocab = {}
        self._char_vocab_cache = vocab
        return vocab

    def get_current_state(self) -> torch.Tensor:
        """获取当前认知状态（时间维度平均 + 展平）"""
        aggregated = torch.mean(self.state.tensor, dim=0)
        return aggregated.flatten()

    # ═══════════════════════════════════════════════════════════════
    # 意识解码器接口（阶段3：训练驱动的意识涌现）
    # ═══════════════════════════════════════════════════════════════

    def _get_compact_state(self) -> torch.Tensor:
        """4D(T,E,R,S)→2S 双池化；[P995] 维度压扁时 reshape(-1,S) 防御（4-D 数值等价）"""
        t = self.state.tensor
        t = t.reshape(1, 1) if t.dim() == 0 else t.reshape(-1, t.shape[-1])
        return torch.cat([torch.mean(t, dim=0), torch.std(t, dim=0)], dim=0)

    # [P444修复] 意识解码/特征预测胶水方法（A4/A5 断点：子模块已建但方法缺失）
    def decode_consciousness(self) -> torch.Tensor:
        """把矩阵紧凑表征解码为语义向量（consciousness_decoder 前向）。

        P444-A4：brain_soul 白日梦调用本方法但从未实现，consciousness_decoder
        子模块（本类 262 行建成）从未被前向调用，白日梦 semantic 恒 None。
        现补胶水方法接通子模块（紧凑表征 → 语义空间 state_dim 维）。
        """
        compact = self._get_compact_state()
        return self.consciousness_decoder(compact)

    def predict_consciousness_features(self) -> torch.Tensor:
        """预测意识指标（eci/phi/gwt/activation/coherence/valence/arousal）。

        P444-A5：同 A4，consciousness_predictor 子模块从未被前向调用，
        脑魂情绪指标（eci/valence/arousal）从不产出。现补胶水方法。
        """
        compact = self._get_compact_state()
        return self.consciousness_predictor(compact)

    # [P752] 意识训练损失 train_consciousness_step / compute_consciousness_loss
    #   已恢复到 matrix_e2e_consciousness_mixin.MatrixE2EConsciousnessMixin（本类基类之一）；
    #   generate_concept_stream / decode_consciousness / predict_consciousness_features
    #   由本文件 P558/P444 内联版本提供。

    # [P752] 端到端训练组 compute_end_to_end_loss / train_end_to_end_step
    #   已恢复到 matrix_e2e_consciousness_mixin.MatrixE2EConsciousnessMixin
    #   （768aa141 移出致 matrix_bridge/dual_camera x2/brain_soul 4 处调用悬空，现接回）

    def get_temporal_pattern(self) -> torch.Tensor:
        """获取时序变化模式"""
        if len(self.state.history) < 2:
            # [P3 收口 2026-08-18] 空返回跟随参数设备
            _dev = next(self.parameters()).device
            return torch.zeros(self.entity_dim * self.relation_dim * self.state_dim,
                               dtype=torch.float32, device=_dev)
        diff = torch.diff(self.state.tensor, dim=0)
        return torch.mean(torch.abs(diff), dim=0).flatten()

    def set_grounding_source(self, source: str) -> None:
        """[P465] 设置状态来源: 外部感知 external / 内源梦境 internal"""
        if source in ('external', 'internal'):
            self._state_meta['grounding_source'] = source

    def get_grounding_source(self) -> str:
        """[P465] 当前状态来源（区分现实感知驱动 vs 内源梦境）"""
        return self._state_meta.get('grounding_source', 'external')

    def spontaneous_evolve(self, noise_level: float = 0.1,
                           steps: int = 1,
                           consciousness_feedback: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """内源性自发演化 — 无外部输入时，矩阵状态自主动力学。

        模拟大脑默认模式网络（DMN）的静息态活动：
        - 内部噪声驱动自发激活（类似神经噪声）
        - 波传播维持动力学（类似脑波振荡）
        - 吸引子动力学形成暂态模式（类似自发思维）

        这是意识自主性的关键：即使没有外部输入，
        系统的内部状态也在持续演变，产生内在体验。

        Args:
            noise_level: 内源性噪声强度（越大活动越剧烈）
            steps: 演化步数
            consciousness_feedback: [P757] 外部传入的意识反馈向量（source=external 时用）；
                None 且 p756.enabled=true 时内部自预测 7 维 MLP 指标。

        Returns:
            包含 evolved_state 和 activity_metrics 的字典
        """
        s = self.state
        decay_scale = self.get_avidya_decay_scale()
        diffusion_coeff = max(0.1, 1.0 - decay_scale * 0.3)

        current = s.tensor.clone()

        for step in range(steps):
            noise = torch.randn_like(current) * noise_level

            rolled_t = torch.roll(current, 1, dims=0)
            rolled_e = torch.roll(current, 1, dims=1)
            diffused = (
                diffusion_coeff * current
                + (1.0 - diffusion_coeff) * 0.25 * (
                    rolled_t + torch.roll(current, -1, dims=0)
                    + rolled_e + torch.roll(current, -1, dims=1)
                )
            )

            current = diffused + noise

            # [P757] 意识反馈回注：把读出的意识指标作为调制注入演化。
            # enabled=false 时 _apply_consciousness_feedback_modulation 原样返回（零回归）。
            current = self._apply_consciousness_feedback_modulation(
                current, feedback_vec=consciousness_feedback)

            # [P768 O1] TSN 演化潜在偏置注入：TSN(柱2)学到的 128D 潜在演化算子结果
            # 投影为 4D 状态偏置。tsn_bias_weight=0（默认）时提前返回零回归；
            # 与 P757 意识反馈均 additive，线性叠加不冲突。
            current = self._apply_tsn_latent_bias(current)

            threshold = torch.mean(torch.abs(current)) * 0.3
            current = torch.sign(current) * torch.clamp(
                torch.abs(current) - threshold, min=0
            )

        with torch.no_grad():
            s.tensor.copy_(current)
            s.time_idx = (s.time_idx + steps) % self.time_steps
            self._state_meta['grounding_source'] = 'internal'  # [P465] 内源梦境标记
            if hasattr(s, 'history') and isinstance(s.history, list):
                if len(s.history) >= getattr(s, 'max_history', 10):
                    s.history.pop(0)
                s.history.append(current.clone())

        activity = float(torch.mean(torch.abs(current)).item())
        coherence = float((torch.std(current) / (torch.mean(torch.abs(current)) + 1e-8)).item())

        return {
            'steps': steps,
            'activity': activity,
            'coherence': coherence,
            'noise_level': noise_level,
        }

    def _compute_attention(self, query: torch.Tensor) -> torch.Tensor:
        flat = self.state.tensor.flatten()
        if isinstance(query, np.ndarray):
            query = torch.from_numpy(query)
        q = query.to(torch.float32)

        flat_3d = self.entity_dim * self.relation_dim * self.state_dim
        if len(q) == flat_3d:
            q = torch.tile(q, (self.time_steps,))
        else:
            q = q[:len(flat)]
            if len(q) < len(flat):
                q = torch.nn.functional.pad(q, (0, len(flat) - len(q)))

        scores = flat * q
        max_s = torch.max(torch.abs(scores))
        if max_s > 0:
            attn = torch.exp(scores / max_s) / (torch.sum(torch.exp(scores / max_s)) + 1e-8) * len(scores)
        else:
            attn = torch.ones_like(scores) / len(scores)
        self.state.attention_weights = attn.reshape(self.state.tensor.shape)
        return self.state.attention_weights

    def get_focused_state(self, query: Optional[torch.Tensor] = None) -> torch.Tensor:
        if query is not None:
            self._compute_attention(query)
        if self.state.attention_weights is not None:
            focused = self.state.tensor * self.state.attention_weights
            return focused.flatten()
        return self.get_current_state()

    # [P444修复] 外部反馈通道（A3 断点：auditor 调用本方法但全库从未实现）
    def receive_external_feedback(self, source: str, feedback: dict) -> None:
        """接收外部系统反馈（审计/执行经验等），记录供规划消费。

        补实现前：ManusExecutionAuditor._feedback_to_cognitive_matrix 调用
        receive_external_feedback 抛 AttributeError 并被 except pass 静默吞掉，
        声称的"知行合一数据已写入认知矩阵"从未落地。现写入独立缓冲
        （不侵入 4D 状态机，保持主状态行为不变），可被规划/复盘组件读取。
        """
        if not hasattr(self, "_external_feedback"):
            self._external_feedback = []
        entry = {
            "source": source,
            "feedback": dict(feedback or {}),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self._external_feedback.append(entry)
        self._external_feedback = self._external_feedback[-200:]

    def get_external_feedback(self, source: str = "",
                              limit: int = 50) -> List[Dict[str, Any]]:
        """读取外部反馈记录（P444 配套读取接口）"""
        if not hasattr(self, "_external_feedback"):
            return []
        items = self._external_feedback
        if source:
            items = [x for x in items if x.get("source") == source]
        return items[-limit:]

    # ═══════════════════════════════════════════
    # 序列化（状态持久化，与权重分离）
    # ═══════════════════════════════════════════

    # [P168] 多模态组已提取到 matrix_multimodal_mixin.py
        return total_loss, loss_dict


def get_cognitive_matrix_core(**kwargs) -> CognitiveMatrixCore:
    return CognitiveMatrixCore(**kwargs)


CognitiveConsciousnessMatrix = CognitiveMatrixCore
EmergentConsciousnessMatrix = CognitiveMatrixCore
ConsciousCognitiveMatrix = CognitiveMatrixCore
CognitiveMatrix = CognitiveMatrixCore
MockCognitiveMatrix = CognitiveMatrixCore
MockConsciousnessMatrix = CognitiveMatrixCore


















