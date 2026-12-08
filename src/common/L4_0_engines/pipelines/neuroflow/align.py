"""neuroflow.align — 神经对齐模块

[2026-07-31 阶段6] 架构-品牌分离:
  NeuroGuard / NeuroTianwang 从品牌层动态加载,
  不硬编码 systems.tianyan / systems.tianwang。

8 个感知循环类型从 unified_perception_loop_types 再导出（避免重复定义）。

[跨模态对齐实现线 2026-10-25]
  NeuroVisualAlignment —— 视觉↔文本图文对齐（含图像型文字/象形文本），
                         CLIP 式双向 InfoNCE，可训练投影头，接入统一训练。
  NeuroAlign          —— 音频↔语义对齐（环境音 mel ↔ 语义/语言表征），
                         同一对比框架；同时保留 NeuroOrchestrator 运行时
                         认知桥接的 bind_*/align()/get_state_dict() 兼容接口。

复用决策（P326/P504，先查 quick_reference.yaml 后裁决，已查证）：
  - 对比损失复用 P156 登记的 MultimodalAlignmentLoss.contrastive_loss
    （src/common/L4_1_models/multimodal/alignment_engine.py，双向 InfoNCE：
    归一化→相似度矩阵/温度→对角线正样本→双向 cross_entropy），
    不在本文件另写一套 InfoNCE。
  - MultimodalAlignmentEngine 自带 optimizer/backward（P360 训练孤岛），
    本线只取其纯损失对象，绝不调用 .align(train=True)/.align_e2e()。
  - 投影头为组件本地架构（输入维度由 config_section 配置，P363），
    SharedSemanticSpace 因三模态耦合/固定 triple-dim 未整体复用，仅参考其结构。
  - 无真实配对数据时返回带 grad_fn 的零损失并置 paired=False 告警，
    禁止 randn 假配对冒充（数据真实性闸门）。
"""

import importlib
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.brand import get_c4_brand_path
from common.L4_0_engines.pipelines.neuroflow.unified_perception_loop_types import (
    LoopPhase,
    LoopResult,
    PerceptionData,
    CognitiveState,
    ActionPlan,
    FeedbackData,
    VerificationReport,
    InputVerificationReport,
)
from common.L4_0_engines.pipelines.neuroflow.verify import NeuroVerify
from common.L4_0_engines.pipelines.neuroflow.visual_pipeline import NeuroVisualPipeline
from common.L1_0_definitions.types.world_model.sensor_types import VisualFeature
from common.L4_0_engines.pipelines.neuroflow.loop_engine import UnifiedPerceptionLoopEngineMixin
from common.L3_0_base.base.trainer.trainable_component import BaseTrainableComponent
from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger(__name__)


def _load_neuro_guard():
    path = get_c4_brand_path("MonitoringLayer")
    if not path:
        return None
    try:
        mod = importlib.import_module(f"{path}.neuro_guard")
        return getattr(mod, "NeuroGuard", None)
    except ImportError as e:
        logger.debug("_load_neuro_guard 执行失败: %s", e)
        logger.warning("MonitoringLayer neuro_guard not available")
        return None


def _load_neuro_tianwang():
    path = get_c4_brand_path("PerceptionGateway")
    if not path:
        return None
    try:
        mod = importlib.import_module(f"{path}.neuro")
        return getattr(mod, "NeuroTianwang", None)
    except ImportError as e:
        logger.debug("_load_neuro_tianwang 执行失败: %s", e)
        logger.warning("PerceptionGateway neuro not available")
        return None


# ────────────────────────── 复用：P156 双向 InfoNCE 纯损失 ──────────────────────────
def _load_contrastive_loss(temperature: float, alignment_weight: float):
    """[P504] 懒加载复用 MultimodalAlignmentLoss.contrastive_loss（纯损失，无优化器）。

    加载失败时返回 None：train_step 走诚实零损失降级，不在此另写 InfoNCE。
    """
    try:
        from common.L4_1_models.multimodal.alignment_engine import MultimodalAlignmentLoss
        return MultimodalAlignmentLoss(
            temperature=temperature, alignment_weight=alignment_weight
        )
    except Exception as e:  # noqa: BLE001 — L8 降级
        logger.warning("[对齐] MultimodalAlignmentLoss 不可用，本步零损失降级: %s", e)
        return None


# ────────────────────────── 特征整形工具（确定性，不造数据）──────────────────────────
def _pool_to_2d(x: torch.Tensor) -> torch.Tensor:
    """把任意真实特征整理为 [B, 最后一维]，仅降维/展平，不生成新数值。

    - [B, C, H, W] 真实图像帧 → 展平空间维为 [B, C*H*W]（真实像素，
      不依赖 encode_vision feat；后续 _fit_dim 截断/补零到配置维度）；
    - [B, T, D] 语言隐藏 / [B, C, T] 频谱 → 对序列/时间维均值池化 → [B, D]；
    - 已经是 [B, D] 直接返回。
    """
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x, dtype=torch.float32)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if x.dim() == 4:
        # 图像：保留真实像素（展平），不做通道均值以免抹掉画面信息
        x = x.reshape(x.shape[0], -1)
    elif x.dim() > 2:
        x = x.mean(dim=tuple(range(1, x.dim() - 1)))
    return x.float()


def _fit_dim(x: torch.Tensor, dim: int) -> torch.Tensor:
    """把最后一维对齐到 dim：过长截断，过零补零（确定性 padding，非随机）。"""
    d = x.shape[-1]
    if d == dim:
        return x
    if d > dim:
        return x[..., :dim]
    pad = dim - d
    return F.pad(x, (0, pad))


def _pick(batch: dict, keys):
    """按候选键顺序取第一个存在且为 Tensor 的真实特征，取不到返回 None。"""
    for k in keys:
        v = batch.get(k)
        if isinstance(v, torch.Tensor) and v.numel() > 0:
            return v
    return None


class _PairwiseContrastiveBase(BaseTrainableComponent):
    """两模态对比对齐组件公共骨架（组件本地，非独立模块/训练器）。

    子类只需声明两侧候选键、输入维度与组件名；投影头 + 复用 InfoNCE 在本基类。
    组件内不写优化器/训练循环/backward（P145），梯度由全脑统一引擎回传。
    """

    # 子类覆盖：(侧A候选键, 侧B候选键)
    side_a_keys: tuple = ()
    side_b_keys: tuple = ()
    _label_a = "A"
    _label_b = "B"

    def __init__(self,
                 input_dim_a: int = 128,
                 input_dim_b: int = 128,
                 shared_dim: int = 128,
                 temperature: float = 0.07,
                 loss_weight: float = 1.0,
                 learning_rate: float = 1e-3,   # [P911 R3] 配置化 lr（P363）
                 side_a_keys=None,
                 side_b_keys=None,
                 **_ignored):  # 吸收配置段多余键（P721 范式）
        BaseTrainableComponent.__init__(self)
        self.input_dim_a = int(input_dim_a)
        self.input_dim_b = int(input_dim_b)
        self.shared_dim = int(shared_dim)
        self.temperature = float(temperature)
        self.loss_weight = float(loss_weight)
        self._lr = float(learning_rate)   # [P911 R3] 配置化 lr
        if side_a_keys:
            self.side_a_keys = tuple(side_a_keys)
        if side_b_keys:
            self.side_b_keys = tuple(side_b_keys)

        # 可训练投影头（克制规模：单层瓶颈 MLP，P866）
        self.proj_a = nn.Sequential(
            nn.Linear(self.input_dim_a, self.shared_dim),
            nn.LayerNorm(self.shared_dim),
            nn.ReLU(),
            nn.Linear(self.shared_dim, self.shared_dim),
            nn.LayerNorm(self.shared_dim),
        )
        self.proj_b = nn.Sequential(
            nn.Linear(self.input_dim_b, self.shared_dim),
            nn.LayerNorm(self.shared_dim),
            nn.ReLU(),
            nn.Linear(self.shared_dim, self.shared_dim),
            nn.LayerNorm(self.shared_dim),
        )
        self._contrastive = _load_contrastive_loss(self.temperature, self.loss_weight)
        self._steps = 0
        self._skipped = 0

    def get_component_name(self) -> str:
        """TrainableComponent 契约方法；子类覆盖为各自语义名。"""
        return self.__class__.__name__.lower()

    def get_default_train_config(self):
        """[P911 R3] 配置化 lr（P363），默认 1e-3 向后兼容。"""
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(),
            enabled=True,
            learning_rate=self._lr,
            weight_decay=1e-5,
            freeze=False,
            grad_clip=1.0,
            loss_weight=self.loss_weight,
        )

    def _extract_pair(self, batch: dict):
        a = _pick(batch, self.side_a_keys)
        b = _pick(batch, self.side_b_keys)
        a_key = next((k for k in self.side_a_keys
                      if isinstance(batch.get(k), torch.Tensor) and batch[k].numel() > 0), None)
        b_key = next((k for k in self.side_b_keys
                      if isinstance(batch.get(k), torch.Tensor) and batch[k].numel() > 0), None)
        return a, b, a_key, b_key

    def _diag_on(self) -> bool:
        import os as _os_d
        if _os_d.environ.get("TIANDAO_ALN_DIAG", "0") == "1":
            return True
        try:
            from common.L3_0_base.config.config_router import load_yaml_config
            cfg = load_yaml_config("unified_training", required=False) or {}
            return bool((cfg.get("alignment_diag") or {}).get("enabled", False))
        except Exception as e:
            logger.warning("_diag_on 执行失败: %s", e)
            return False

    def _row_diversity(self, x: torch.Tensor):
        """返回 (max_offdiag_cos, max_pairwise_l2, n_rows)；用于判定 B 行是否全等。"""
        try:
            y = x.detach().float().reshape(x.shape[0], -1)
            if y.shape[0] < 2:
                return (0.0, 0.0, y.shape[0])
            y = y / (y.norm(dim=1, keepdim=True) + 1e-8)
            sim = y @ y.t()
            off = sim[~torch.eye(y.shape[0], dtype=torch.bool, device=sim.device)]
            l2 = torch.cdist(y, y, p=2)[
                ~torch.eye(y.shape[0], dtype=torch.bool, device=y.device)]
            return (float(off.max().item()), float(l2.max().item()), y.shape[0])
        except Exception as e:
            logger.warning("_row_diversity 执行失败: %s", e)
            return (-1.0, -1.0, -1)

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """单步对比对齐训练。

        无真实配对（任一侧缺失/批大小不一致/非有限值）→ 带 grad_fn 零损失，
        paired=False 并记录 skip_reason，不构造假配对。
        """
        # P337：初始 loss 带 grad_fn，保证无数据时 grad_flow 仍有效
        zero = 0.0 * sum(p.pow(2).sum() for p in self.parameters())
        metrics = {}

        a_raw, b_raw, a_key, b_key = self._extract_pair(batch)
        if self._diag_on():
            _dcpu = lambda t: (tuple(t.shape), str(t.dtype)) if isinstance(t, torch.Tensor) else None
            _div_a = self._row_diversity(a_raw) if isinstance(a_raw, torch.Tensor) else (0, 0, 0)
            _div_b = self._row_diversity(b_raw) if isinstance(b_raw, torch.Tensor) else (0, 0, 0)
            _line = (
                "[ALN-DBG] comp=%s step=%d a_key=%s a_shape=%s b_key=%s b_shape=%s "
                "div_a(max_cos=%.4f max_l2=%.4f n=%d) div_b(max_cos=%.4f max_l2=%.4f n=%d) "
                "batch_keys=%s" % (
                    self.get_component_name(), global_step, a_key, _dcpu(a_raw),
                    b_key, _dcpu(b_raw),
                    _div_a[0], _div_a[1], _div_a[2],
                    _div_b[0], _div_b[1], _div_b[2],
                    [k for k in batch.keys() if not k.startswith("_")][:20]))
            logger.warning(_line)
            try:
                import os as _os_dbg
                _dp = _os_dbg.path.join(_os_dbg.getcwd(), "tmp", "aln_diag.log")
                with open(_dp, "a", encoding="utf-8") as _f:
                    _f.write(_line + "\n")
            except Exception as e:
                logger.error("train_step 执行失败: %s", e)
        if a_raw is None or b_raw is None:
            self._skipped += 1
            metrics["paired"] = False
            metrics["skip_reason"] = "missing_side"
            # [P721 2026-11-09] 缺侧可观测：生产只打「跳过训练(无配对数据)」时无法区分
            # 是侧A缺还是侧B缺，恒零组件排查只能靠猜（P721 前两轮即因此漏修 side_a）。
            metrics["missing_a"] = a_raw is None
            metrics["missing_b"] = b_raw is None
            metrics["skipped_steps"] = self._skipped
            return TrainStepResult(loss=zero, metrics=metrics, auxiliary_losses={})

        try:
            a = _fit_dim(_pool_to_2d(a_raw), self.input_dim_a)
            b = _fit_dim(_pool_to_2d(b_raw), self.input_dim_b)
            if a.shape[0] != b.shape[0] or a.shape[0] < 2:
                self._skipped += 1
                metrics["paired"] = False
                metrics["skip_reason"] = "batch_size_mismatch_or_single"
                metrics["skipped_steps"] = self._skipped
                return TrainStepResult(loss=zero, metrics=metrics, auxiliary_losses={})
            if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                self._skipped += 1
                metrics["paired"] = False
                metrics["skip_reason"] = "non_finite_input"
                return TrainStepResult(loss=zero, metrics=metrics, auxiliary_losses={})

            if self._contrastive is None:
                self._skipped += 1
                metrics["paired"] = False
                metrics["skip_reason"] = "contrastive_loss_unavailable"
                return TrainStepResult(loss=zero, metrics=metrics, auxiliary_losses={})

            pa = self.proj_a(a)
            pb = self.proj_b(b)
            # [P504] 复用 P156 双向 InfoNCE（返回带 grad_fn 张量）
            align_loss = self._contrastive.contrastive_loss(pa, pb)
            if align_loss is None or not torch.isfinite(align_loss):
                self._skipped += 1
                metrics["paired"] = False
                metrics["skip_reason"] = "non_finite_align_loss"
                return TrainStepResult(loss=zero, metrics=metrics, auxiliary_losses={})

            loss = self.loss_weight * align_loss
            self._steps += 1
            metrics["paired"] = True
            metrics["align_loss"] = float(align_loss.item())
            metrics["loss"] = float(loss.item())
            metrics["train_steps"] = self._steps
            metrics["skipped_steps"] = self._skipped
            return TrainStepResult(loss=loss, metrics=metrics, auxiliary_losses={})
        except Exception as e:  # noqa: BLE001 — L8 降级，不炸训练循环
            logger.debug("[对齐] train_step 降级: %s", e)
            self._skipped += 1
            return TrainStepResult(
                loss=zero,
                metrics={"paired": False, "skip_reason": f"error:{str(e)[:80]}",
                         "skipped_steps": self._skipped},
                auxiliary_losses={},
            )


class NeuroVisualAlignment(_PairwiseContrastiveBase):
    """视觉↔文本图文对齐（含图像型文字/象形文本）。

    运行时配对（弱监督，真实数据）：
      视觉侧 = 截屏/真实视觉帧经视觉编码器得到的 visual_features（P761 帧槽）；
      文本侧 = 同时刻系统内真实文本流/语料编码（standard_hidden_states/
      text_features/language_features）。图像型文字/象形字形作为视觉帧输入，
      与对应文本在共享语义空间拉近。
    无配对时诚实零损失，不 randn 造假。
    """

    side_a_keys = ("visual_features", "visual_embedding", "image_flat", "images")
    side_b_keys = ("text_features", "language_features", "standard_hidden_states",
                   "text_embeddings")
    _label_a = "visual"
    _label_b = "text"

    def get_component_name(self) -> str:
        return "neuro_visual_alignment"


class _LegacyAlignResult:
    """NeuroOrchestrator 运行时认知桥接结果占位容器（非训练产物）。"""

    def __init__(self, z_vis_to_neuro=None, z_neuro_to_vis=None, phi_after: float = 0.0):
        self.z_vis_to_neuro = z_vis_to_neuro
        self.z_neuro_to_vis = z_neuro_to_vis
        self.phi_after = phi_after


class NeuroAlign(_PairwiseContrastiveBase):
    """音频↔语义对齐（环境音 mel ↔ 语义/语言表征）。

    训练侧：audio_features/mel_spectrogram ↔ brain_state/standard_hidden_states，
    复用 P156 双向 InfoNCE。
    运行侧：保留 NeuroOrchestrator 的认知桥接兼容接口（bind_*/align/get_state_dict），
    该路径不参与梯度训练，仅做引用绑定与确定性镜像。
    """

    side_a_keys = ("audio_features", "mel_spectrogram", "audio_embedding", "mel")
    side_b_keys = ("brain_state", "semantic_features", "standard_hidden_states",
                   "language_features", "latent_state")
    _label_a = "audio"
    _label_b = "semantic"

    def __init__(self, audio_dim: int = 128, semantic_dim: int = 128,
                 **kwargs):
        # 兼容旧参数名 audio_dim/semantic_dim → 基类 input_dim_a/input_dim_b
        kwargs.setdefault("input_dim_a", audio_dim)
        kwargs.setdefault("input_dim_b", semantic_dim)
        super().__init__(**kwargs)
        # ── 运行时认知桥接引用（仅持有，不训练）──
        self._xfm = None
        self._hilbert_bridge = None
        self._cognitive_matrix = None
        self._iit = None
        self._world_model = None
        self._causal_engine = None
        self._causal_inference = None

    def get_component_name(self) -> str:
        return "neuro_align"

    # ── NeuroOrchestrator 兼容绑定（no-op 存引用，绝不抛异常阻断编排）──
    def bind_xfm(self, xfm=None):
        self._xfm = xfm

    def bind_cognitive(self, hilbert_bridge=None, cognitive_matrix=None, iit=None):
        self._hilbert_bridge = hilbert_bridge
        self._cognitive_matrix = cognitive_matrix
        self._iit = iit

    def bind_world(self, world_model=None):
        self._world_model = world_model

    def bind_causal(self, causal_engine=None, causal_inference=None):
        self._causal_engine = causal_engine
        self._causal_inference = causal_inference

    def align(self, z_vis=None, z_neuro=None, steps: int = 20,
              capture_world: bool = False, record_causal: bool = False):
        """运行时认知桥接（非训练）：返回编排器所需的双向镜像与 phi_after。

        仅做 detach 透传与确定性余弦对齐度，不构建计算图、不更新参数。
        """
        def _detach(z):
            if isinstance(z, torch.Tensor):
                return z.detach()
            return z

        v = _detach(z_vis)
        n = _detach(z_neuro)
        phi = 0.0
        if isinstance(v, torch.Tensor) and isinstance(n, torch.Tensor) and v.numel() and n.numel():
            try:
                vv = _pool_to_2d(v).reshape(-1)
                nn = _pool_to_2d(n).reshape(-1)
                m = min(vv.numel(), nn.numel())
                cos = F.cosine_similarity(vv[:m].unsqueeze(0), nn[:m].unsqueeze(0), dim=-1)
                phi = float(cos.item())
            except Exception as e:  # noqa: BLE001 — L8
                logger.warning("align 执行失败: %s", e)
                phi = 0.0
        return _LegacyAlignResult(z_vis_to_neuro=n, z_neuro_to_vis=v, phi_after=phi)

    def get_state_dict(self):
        """编排器状态快照（训练参数 + 运行时桥接元信息）。"""
        return {
            "component": self.get_component_name(),
            "train_steps": self._steps,
            "skipped_steps": self._skipped,
            "projection": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "bound": {
                "xfm": self._xfm is not None,
                "cognitive": self._cognitive_matrix is not None,
                "world": self._world_model is not None,
                "causal": self._causal_engine is not None,
            },
        }


class AttentionDirection: pass
class EEGFeature: pass
class FusionConfig: pass
class FusionState: pass
NeuroGuard = _load_neuro_guard()
NeuroTianwang = _load_neuro_tianwang()
class FusionMode: pass
from common.L3_0_base.base.encoder.encoder import VisualEncoder  # noqa: F401
# [占位状态: deprecated] 零引用废弃登记（治理收尾 2026-08-05，用户拍板登记不删；删除清单见 治理收尾专项方案.md）
class GuardConfig: pass
class VerifyResult: pass


__all__ = [
    # 再导出（从 unified_perception_loop_types）
    "LoopPhase", "LoopResult", "PerceptionData", "CognitiveState",
    "ActionPlan", "FeedbackData", "VerificationReport", "InputVerificationReport",
    # 神经特有
    "NeuroAlign", "AttentionDirection", "EEGFeature", "FusionConfig",
    "FusionState", "NeuroVisualAlignment", "NeuroGuard", "NeuroTianwang",
    "NeuroVerify", "NeuroVisualPipeline", "UnifiedPerceptionLoopEngineMixin",
    "FusionMode", "VisualFeature", "VisualEncoder", "GuardConfig", "VerifyResult",
]
