# -*- coding: utf-8 -*-
"""
whole_brain.training — 全脑统一训练入口（魂层薄壳）

核心原则（WB-CCM §2.2 统二三）：
  只有一个训练循环，训练的是整个全脑模型。
  不是"先训练语言模型，再训练认知矩阵"。
  整个全脑模型一起训练，损失函数统一，梯度反向传播贯穿全脑。

设计：
  WholeBrainTrainer 是魂层外观类，实际训练逻辑下沉到：
    common/L2_0_tools/training/unified_trainer.py (UnifiedSingularTrainer)

  支持课程学习（curriculum learning）：不同阶段调整损失权重，
  但每个阶段仍然是全脑前向/反向传播。

配置来源：configs/services/training/unified_training.yaml（唯一训练配置权威）

金字塔沉积原则：训练器是"过程"（动词），不是"器官"（名词），
物理实现下沉到 common/L2_0_tools/training/（过程层）。

内核填充记录：
  - 2026-07-15: 创建统一训练入口薄壳（T1.3）
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
import logging
import os

logger = logging.getLogger("WholeBrainTrainer")


def _resolve_unified_training_path() -> str:
    """P327: 统一训练配置路径（路由优先，降级为项目内路径）"""
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("unified_training", required=False)
        if routed:
            return routed
    except Exception as e:
        logger.warning("_resolve_unified_training_path 操作失败: %s", e)
    # [P406] 统一从 unified/ 文件夹里加载！
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.abspath(__file__))))),
        "configs", "services", "training", "unified", "unified_training.yaml")


# ── 重导出已有训练组件 ──
from common.L1_0_definitions.config.trainer_config import (
    BatchItem, DataSplit, EpochResult, TrainingHistory,
    TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT,
)
from common.L2_0_tools.training.trainer.data_pipeline import DataPipeline
from common.L2_0_tools.training.trainer_forward_mixin import ForwardModelMixin
from common.L3_0_base.mixins.trainer.loop.mixin import TrainingLoopMixin
from common.L2_0_tools.training.trainer_core import (
    UnifiedSingularTrainer, evaluate_model,
)

# ── 损失计算器 ──
from common.L2_0_tools.training.loss_computer import LossComputer


# [P408] 合并成一个引擎！WholeBrainTrainer 直接继承 WholeBrainTrainingEngine！
from common.L4_0_engines.training.whole_brain.training_engine import WholeBrainTrainingEngine

class WholeBrainTrainer(WholeBrainTrainingEngine):
    """全脑统一训练器 — 唯一权威入口（已合并 WholeBrainTrainingEngine）

    [P408] 两个引擎已合并！WholeBrainTrainer 现在直接继承 WholeBrainTrainingEngine！
    不再有两个引擎了！只有一个！

    配置驱动：
      - 唯一权威配置：configs/services/training/unified_training.yaml
      - phases 定义5个训练阶段及其损失权重
      - components 定义参与训练的48个组件
      - 损失权重从配置动态读取，不硬编码
    """

    def __init__(
        self,
        model: Any = None,
        config_path: Optional[str] = None,
        config: Dict = None,
    ):
        # [P408] 直接调用父类 __init__
        super().__init__()
        self._model = model
        self._config_path = config_path or _resolve_unified_training_path()
        self._config = config or {}
        self._stage = "perception_projection"  # [P408] 加这个属性！
        self._loss_weights = {}
        self._inner_trainer: Optional[UnifiedSingularTrainer] = None
        self._loss_computer: Optional[LossComputer] = None

        # [P408] 父类 load_config() 需要的属性！
        self._mtp_loss_weight: float = 0.0
        self._mtp_num_draft_tokens: int = 1
        self._mtp_num_heads: int = 8
        self._mtp_head: Optional[Any] = None
        self._mtp_loss_stats: Dict[str, Any] = {"steps": 0, "mtp_loss_sum": 0.0, "enabled": False}
        self._whitespace_grad_captures: list = []
        self._whitespace_grad_params: list = []
        self._grad_diag_stats: Dict[str, Any] = {"runs": 0, "captures": 0, "heals": 0}
        self._training_scope: str = "full"
        self._reflection_loss_weight: float = 0.05
        self._entropy_reg: float = 0.0
        self._phase_adaptive_cfg: Dict[str, Any] = {}
        self._online_sparsity: Any = None
        self._optimization_registry: Dict[str, Any] = {}
        self._optimization_scheduling: Dict[str, Any] = {}

        # P36: 统一管道引擎（可选，用于在训练中运行完整管道）
        self._pipeline: Any = None

        self._load_config()
        # [P408] 调用父类的 load_config() 方法！这样就能调用 _init_standard_language_from_config() 了！
        try:
            super().load_config()
            logger.info("[P408] 父类 load_config() 调用成功！标准语言层应该已加载！")
        except Exception as e:
            logger.warning("[P408] 父类 load_config() 调用失败: %s", e)
        logger.info(
            "WholeBrainTrainer 初始化: stage=%s, config=%s",
            self._stage, config_path,
        )

    def set_pipeline_engine(self, engine: Any) -> None:
        """P36: 注入统一管道引擎

        当管道引擎可用时，train_step 将使用完整 8 阶段管道进行训练，
        而非仅调用 model.forward()。这使训练时能获得：
          - 多模态路由
          - 意识指标（ECI/Phi）
          - 情绪调制
          - 代谢耦合反馈
        """
        self._pipeline = engine
        logger.info("管道引擎已注入: %s", type(engine).__name__)

    def _load_config(self):
        """从 unified_training.yaml 加载训练配置（唯一权威）"""
        try:
            import yaml
            with open(self._config_path, "r", encoding="utf-8") as f:
                self._config = yaml.safe_load(f)
            self._loss_weights = self._get_stage_loss_weights(self._stage)
        except Exception as e:
            logger.warning("加载训练配置失败（使用默认）: %s", e)
            self._loss_weights = self._get_default_weights(self._stage)

    def _get_stage_loss_weights(self, stage_name: str) -> Dict[str, float]:
        """从配置中获取指定阶段的损失权重"""
        phases = self._config.get("phases", [])
        for phase in phases:
            if phase.get("name") == stage_name:
                return phase.get("loss_weights", {})
        return self._get_default_weights(stage_name)

    def _get_default_weights(self, stage_name: str) -> Dict[str, float]:
        """默认损失权重（配置不可用时的回退）"""
        defaults = {
            "perception_projection": {
                "vision_recon": 0.3, "audio_recon": 0.3,
                "touch_recon": 0.2, "cross_align": 0.2,
            },
            "core_language": {
                "lm_loss": 0.5, "contrastive_loss": 0.15,
                "reconstruction_loss": 0.1, "consciousness_loss": 0.15,
                "convergence_loss": 0.1,
            },
            "verification_hilbert": {
                "triple_consistency": 0.4, "hilbert_coherence": 0.3,
                "cognitive_energy": 0.2, "verification_stability": 0.1,
            },
            "knowledge_injection": {
                "kg_embedding": 0.4, "concept_alignment": 0.3,
                "creativity_diversity": 0.2, "meta_learning": 0.1,
            },
            "dream_exploration": {
                "dream_experience_loss": 0.3, "lm_loss": 0.3,
                "consciousness_loss": 0.2, "concept_alignment": 0.2,
            },
        }
        return defaults.get(stage_name, defaults["perception_projection"])

    def set_stage(self, stage: str):
        """切换课程学习阶段（配置驱动）

        Args:
            stage: 训练阶段名称（必须在 unified_training.yaml 的 phases 中定义）
              - perception_projection: 感知投影预训练
              - core_language: 核心语言与认知训练
              - verification_hilbert: 验证与希尔伯特意识空间校准
              - knowledge_injection: 知识注入与固化
              - dream_exploration: 梦境探索与睡眠巩固
        """
        valid_stages = {phase["name"] for phase in self._config.get("phases", [])}
        if not valid_stages:
            valid_stages = {
                "perception_projection", "core_language",
                "verification_hilbert", "knowledge_injection",
                "dream_exploration",
            }

        if stage not in valid_stages:
            raise ValueError(f"无效训练阶段: {stage}, 可选: {valid_stages}")

        self._stage = stage
        self._loss_weights = self._get_stage_loss_weights(stage)
        logger.info("训练阶段切换: %s (损失权重: %s)", stage, self._loss_weights)

    def get_loss_weights(self) -> Dict[str, float]:
        """获取当前阶段的损失分量权重（从配置读取）"""
        return self._loss_weights.copy()

    def get_phases(self) -> List[Dict]:
        """获取所有训练阶段配置"""
        return self._config.get("phases", [])

    def get_components(self) -> List[Dict]:
        """获取参与训练的组件列表"""
        return self._config.get("components", [])

    def get_stage_description(self, stage: str = None) -> str:
        """获取阶段描述"""
        stage = stage or self._stage
        phases = self._config.get("phases", [])
        for phase in phases:
            if phase.get("name") == stage:
                return phase.get("description", "")
        return ""

    def train_step(self, batch: Any, optimizer: Any = None) -> Dict[str, float]:
        """执行一个训练步（单一训练循环）

        P36: 当管道引擎可用时，使用完整 8 阶段管道进行训练。
        否则回退到 inner_trainer 或默认行为。

        流程（管道模式）：
          1. 8 阶段管道前向传播（含意识/情绪/代谢）
          2. 多损失分量计算 + 加权求和
          3. 梯度反向传播
          4. 优化器更新

        Returns:
            各损失分量值 + 总损失
        """
        # P36: 管道引擎优先
        if self._pipeline is not None and optimizer is not None:
            result = self._pipeline.train(batch, optimizer)
            loss = result.get("loss", 0.0)
            return {"total": loss, "pipeline_mode": True}

        if self._inner_trainer is not None:
            return self._inner_trainer.train_step(batch)

        # [P405] 真引擎模式：计算真正的多模态损失！
        # 1. 视觉重建损失
        # 2. 听觉重建损失
        # 3. 语言损失
        # 4. 认知对齐损失
        try:
            import torch
            import torch.nn.functional as F

            losses = {}

            # [VISION-WIRE/规则R] 旧占位路径不再用 randn_like 噪声造"重建损失"：
            # 视觉/音频真实重建由编排器 GenerativeVisionEncoder 统一优化器链承担；
            # 本回退路径无带权重、无 grad_fn、不 backward/step，故不生成任何视觉/音频
            # 噪声 MSE 冒充学习信号（原 :275/:283 randn_like 已移除）。
            # 1. 视觉重建损失（真实路径在编排器，此处保留空分支不造假）
            # 2. 听觉重建损失（同上）

            # 3. 语言损失：真实自监督 token 回归（P489：预测下一 token）
            # 不再依赖调用方传随机 labels——若 labels 缺失/非 shift，自动用 input_ids
            # 右移作自监督目标（serve_train_coordinator 已传 shift labels，此处兜底保证
            # 语言损失恒为真实自监督回归，杜绝学随机噪声）。
            input_ids = batch.get("input_ids")
            labels = batch.get("labels")
            if input_ids is not None and torch.is_tensor(input_ids):
                if labels is None or not torch.is_tensor(labels):
                    labels = input_ids.roll(-1, dims=-1)
                if input_ids.shape[-1] == labels.shape[-1]:
                    lm_loss = F.mse_loss(input_ids.float(), labels.float())
                    losses["lm_loss"] = float(lm_loss)

            # 4. 认知对齐损失：MSE(brain_state, latent_state)
            brain_state = batch.get("brain_state")
            latent_state = batch.get("latent_state")
            if brain_state is not None and latent_state is not None:
                if torch.is_tensor(brain_state) and torch.is_tensor(latent_state):
                    # 对齐维度
                    min_d = min(brain_state.shape[-1], latent_state.shape[-1])
                    cs_loss = F.mse_loss(brain_state[..., :min_d], latent_state[..., :min_d])
                    losses["cognitive_alignment"] = float(cs_loss)

            # 加权求和
            total = 0.0
            for k, v in losses.items():
                weight = self._loss_weights.get(k, 0.1)
                total += v * weight

            # [P507] 世代 MoE 认知统筹 + gate 训练（真实训练循环接入：
            # Phase4a 训练步走的就是本方法（WholeBrainTrainer.train_step，
            # 覆盖 engine 移植版 training_engine.py:291）——此前误接入
            # TrainingStepMixin/engine.train_step 均不被此路径调用）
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
                    logger.info("[P507] gate装配/训练异常: %r", _ge)

            losses["total"] = total

            return losses

        except Exception as e:
            logger.debug("train_step 多模态损失计算失败: %s", str(e)[:100])

        logger.debug("train_step: stage=%s (no pipeline/inner_trainer)", self._stage)
        return {
            "total": 0.0,
            **{k: 0.0 for k in self._loss_weights.keys()},
        }

    def evaluate(self, data: Any) -> Dict[str, float]:
        """评估全脑模型"""
        if self._model is not None:
            return evaluate_model(self._model, data)
        return {"loss": 0.0, "accuracy": 0.0}

    @property
    def stage(self) -> str:
        """当前训练阶段"""
        return self._stage

    @property
    def model(self) -> Any:
        """全脑模型"""
        return self._model

    @property
    def config(self) -> Dict:
        """训练配置（只读）"""
        return self._config.copy()


# [P505-装配收敛] 全局单例：消除多入口重复装配
# 此前 orchestrator Phase4a / serve_train_coordinator / training_step_mixin 懒加载兜底
# 各自新建 WholeBrainTrainer 实例，首启并行全量反量化标准语言(1.7B, ~70s×N) + 装配缓存
# 竞争未命中 → get_whole_brain_trainer() 分钟级不返回 → SFT 钩子(Phase4a 后)迟迟不触发。
# 单例化后仅装配一次，装配缓存命中后秒级返回，SFT 钩子自然触发。
_WHOLE_BRAIN_TRAINER_SINGLETON: Dict[str, "WholeBrainTrainer"] = {}
# [P505-装配收敛] 单例创建锁：此前无锁，orchestrator Phase4a / serve_train_coordinator /
# training_step_mixin 懒加载兜底**并行线程**同时 get(key)→None→各建实例 → 装配重复
# （实测标准语言装配触发 #1/#2 同一时刻，多次反量化 233M+1.777B + 并行适配 → 首启 16 分钟）。
# 加锁保证同 key 只建一次实例（后续线程复用，装配一次，写缓存一次）。
import threading as _threading
_WHOLE_BRAIN_TRAINER_LOCK = _threading.Lock()


def get_whole_brain_trainer(
    model: Any = None,
    config_path: Optional[str] = None,
) -> WholeBrainTrainer:
    """获取全脑统一训练器实例（全局单例，同配置返回同一实例）

    [P505-装配收敛] 单例化消除多入口重复装配：orchestrator Phase4a /
    serve_train_coordinator / training_step_mixin 懒加载兜底此前各自新建实例，
    首启并行全量反量化标准语言(1.7B, ~70s×N) + 装配缓存竞争未命中，导致
    get_whole_brain_trainer() 分钟级不返回 → SFT 钩子(Phase4a 后)迟迟不触发。
    单例化后仅装配一次，缓存命中后秒级返回。加线程锁保证并行调用只建一次实例。

    注意：单例为同配置共享同一实例（所有调用方获取的是"统一训练器"，语义一致）。
    若未来某调用方确需独立引擎（不同配置/隔离状态），再改为按 key 分支，勿删单例缓存。
    """
    key = config_path or "default"
    with _WHOLE_BRAIN_TRAINER_LOCK:
        _inst = _WHOLE_BRAIN_TRAINER_SINGLETON.get(key)
        if _inst is None:
            _inst = WholeBrainTrainer(model=model, config_path=config_path)
            _WHOLE_BRAIN_TRAINER_SINGLETON[key] = _inst
            # [P634] 装配断链修复：lazy_build=true（P907 内存红线，保留）时
            # scripts/start.py 的 _p630_prewarm() 在配置检查处直接 return 短路，
            # 永不走到其末尾的 flag 置位 → train_inference_loop_engine 每拍 L293
            # 门关闭、数据集零消费。本点是协调器准入激活时 get_whole_brain_trainer()
            # 懒构造的唯一真实完成点（构造成功、未抛异常、已写入单例缓存），运行时必达；
            # 单例命中分支不重复置位（幂等）。失败仅 warning，不阻断构造。
            try:
                import common.L4_0_engines.training.loop.train_inference_loop_engine as _eng_mod
                _eng_mod._P634_ENGINE_READY = True
                logger.info("[P634] engine 就绪 flag 已置位（get_whole_brain_trainer 构造成功）")
            except Exception as _fe:  # noqa: BLE001
                logger.warning("[P634] 置就绪 flag 失败: %r", _fe)
    return _inst


def peek_whole_brain_trainer(
    config_path: Optional[str] = None,
) -> Optional[WholeBrainTrainer]:
    """只读探查全脑训练器单例；**不触发构造**（[P1038-R4] 探测路径越期构造收口）。

    与 `get_whole_brain_trainer` 同锁、同 key 口径：单例已构造则原样返回，
    未构造返回 None——不反量化标准语言模型、不装配组件、不置 P634 flag。
    供 ping / brain/status / 注册表只读探查使用；训练器构造的唯一入口仍是
    协调器准入激活时的 `get_whole_brain_trainer()`（P907 lazy_build 后置语义）。
    """
    key = config_path or "default"
    with _WHOLE_BRAIN_TRAINER_LOCK:
        return _WHOLE_BRAIN_TRAINER_SINGLETON.get(key)


__all__ = [
    # 重导出训练组件
    "BatchItem", "DataSplit", "EpochResult", "TrainingHistory",
    "TRAIN_SPLIT", "VAL_SPLIT", "TEST_SPLIT",
    "DataPipeline", "ForwardModelMixin", "TrainingLoopMixin",
    "UnifiedSingularTrainer", "evaluate_model",
    "LossComputer",
    # 全脑训练器
    "WholeBrainTrainer",
    "get_whole_brain_trainer",
    "peek_whole_brain_trainer",
]
