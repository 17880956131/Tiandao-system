# -*- coding: utf-8 -*-
"""MCGM 认知桥接组件 — MCGMCognitiveBridge

定位（P443）：MCGM 与项目认知体系（认知意识矩阵 + 认知演化四件套）的
**任务级 ↔ 演化级**桥接。把三个对接点编码进一个可学习决策器：

  1. 需求→调度：SelfDemandPerception 的需求向量（data/resource/knowledge）
     → 认知调度模式选择（LOW_POWER/NORMAL/ACTIVE/HIGH_LOAD）
  2. 梯度→反馈：CognitiveWeightStack 的梯度范数 + 方向余弦
     （演化幅度/方向一致性）→ 影响调度模式
  3. 损失→景观：MCGM 生成损失 → 影响调度模式（高损失→活跃/高负载）

设计：输入 [需求3 + 梯度norm + 梯度cos + 生成损失] = 6 维演化-需求状态，
输出 4 类调度模式概率。train_step 用监督交叉熵训练，把"演化状态 + 任务
需求"映射到"最优调度模式"，是**真实可训练组件**（P373 协议、接入
WholeBrainTrainingEngine，不自 backward）。

[P445 G5 修复] 显式监督缺失（batch 无 bridge_features/mode_labels）时，
train_step **不再零损失空转**，而是自动从通用 batch 键（visual_features/
audio_features/brain_state/world_state/cognitive_input/tactile/action/
concept_embeddings）自监督构造 6 维演化-需求特征，并按"资源紧张度调度先验"
生成伪标签做交叉熵训练（+ 熵正则防坍缩），保证 loss 恒为真实非零、参数真实更新。
显式 bridge_features/mode_labels 存在时仍走原交叉熵路径（向后兼容）。

约束：P373 五项接口；自监督开关/权重走配置（unified_training.yaml
mcgm_cognitive_bridge.ss_*）；可配置阈值/权重。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger("MCGMCognitiveBridge")

# 调度模式顺序（与 CognitiveMode 枚举对应）
MODE_NAMES = ["low_power", "normal", "active", "high_load"]
NUM_MODES = len(MODE_NAMES)
# 桥接输入特征维度：需求3 + 梯度norm + 梯度cos + 生成损失
BRIDGE_FEATURE_DIM = 6
# 特征索引
IDX_DEMAND_DATA, IDX_DEMAND_RES, IDX_DEMAND_KNOW = 0, 1, 2
IDX_GRAD_NORM, IDX_GRAD_COS, IDX_GEN_LOSS = 3, 4, 5


class MCGMCognitiveBridge(nn.Module):
    """MCGM 认知桥接（需求→调度 / 梯度→反馈 / 损失→景观 可训练决策器）

    网络：6 维演化-需求状态 → 隐层(GELU) → 4 类调度模式 logits。
    训练目标：学出"何种演化状态+任务需求下应切换到哪个调度模式"。
    """

    def __init__(self, hidden_dim: int = 32, feature_dim: int = BRIDGE_FEATURE_DIM,
                 num_modes: int = NUM_MODES,
                 ss_enabled: bool = True, ss_load_weight: float = 1.0,
                 ss_entropy_reg: float = 0.01):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_modes = int(num_modes)
        # [P445 G5] 自监督分支配置（P363：走 unified_training.yaml mcgm_cognitive_bridge.ss_*）
        #   ss_enabled:       显式监督缺失时是否启用自监督（False → 退回零损失降级）
        #   ss_load_weight:   调度先验伪标签中"需求能量"项的权重
        #   ss_entropy_reg:   熵正则权重（防模式坍缩，使 loss 长期保持非退化梯度；0=关闭）
        self._ss_enabled = bool(ss_enabled)
        self._ss_load_weight = float(ss_load_weight)
        self._ss_entropy_reg = float(ss_entropy_reg)
        # 可学习映射：演化-需求状态 → 调度模式
        self._net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, num_modes),
        )
        # 统计
        self._stats = {"inferences": 0, "trained_steps": 0,
                       "mode_counts": {m: 0 for m in MODE_NAMES}}

    # ── P373 五接口 ──
    def get_component_name(self) -> str:
        return "mcgm_cognitive_bridge"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(), enabled=True,
            learning_rate=1e-3, weight_decay=1e-5, freeze=False,
            grad_clip=1.0, loss_weight=1.0,
        )

    def get_default_train_config(self):
        """[P441] 协议4方法契约：默认训练配置"""
        return self.get_train_config()

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        """训练桥：演化-需求状态 → 调度模式（显式监督优先，缺失时自监督）

        batch 契约:
            "bridge_features": (N, 6) 演化-需求状态        ─┐ 显式监督路径
            "mode_labels":     (N,)   调度模式类别 (0..3)  ─┘ 存在即走交叉熵（向后兼容）

        [P445 G5] 显式监督缺失时：从通用 batch 键自监督构造 6 维特征 +
        "资源紧张度调度先验"伪标签做交叉熵（+熵正则），保证 loss 真实非零。
        """
        dev = self._first_dev()
        feats = batch.get("bridge_features")
        labels = batch.get("mode_labels")

        # ── 路径一：显式监督（保留原行为，bridge_features/mode_labels 优先）──
        if feats is not None and labels is not None and len(feats) > 0:
            x = torch.as_tensor(np.asarray(feats, dtype=np.float32), device=dev)
            y = torch.as_tensor(np.asarray(labels, dtype=np.int64), device=dev)
            logits = self._net(x)
            loss = F.cross_entropy(logits, y)
            self._stats["trained_steps"] += 1
            acc = float((logits.argmax(dim=1) == y).float().mean().detach())
            return TrainStepResult(
                loss=loss,
                metrics={"loss": float(loss.detach()),
                         "bridge_acc": acc, "train_mode": "supervised"})

        # ── 路径二：自监督（显式监督缺失，P445 G5 修复）──
        if not self._ss_enabled:
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "missing_bridge_input"})

        x, pseudo = self._build_self_supervised(batch, dev)
        if x is None:
            # 连通用模态张量都没有 → 仍零损失降级（不阻塞联合训练）
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "ss_unavailable"})

        logits = self._net(x)
        ce = F.cross_entropy(logits, pseudo)
        loss = ce
        # 熵正则：惩罚高置信 → 推动模式分布不坍缩，使 loss 长期保持非退化梯度
        if self._ss_entropy_reg > 0:
            logp = F.log_softmax(logits, dim=1)
            ent = -(logp.exp() * logp).sum(dim=1).mean()  # 平均熵 H≈ln4
            loss = loss - self._ss_entropy_reg * ent       # 最小化 -H ⇒ 最大化熵
        self._stats["trained_steps"] += 1
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.detach()),
                     "ce": float(ce.detach()),
                     "train_mode": "self_supervised"})

    def _dev_tensor(self, batch: dict, key: str) -> Optional[torch.Tensor]:
        """从 batch 取 key，统一转 float 张量到组件设备；缺失/非法返回 None（L8 降级）。"""
        t = batch.get(key)
        if t is None:
            return None
        try:
            if not isinstance(t, torch.Tensor):
                t = torch.as_tensor(np.asarray(t, dtype=np.float32))
            t = t.float().to(self._first_dev())
        except Exception as e:  # noqa: BLE001
            logger.warning("_dev_tensor 执行失败: %s", e)
            return None
        return t if t.dim() >= 2 else None

    def _build_self_supervised(self, batch: dict, dev):
        """[P445 G5] 从通用 batch 键自监督构造 (X(N,6), pseudo_labels(N,))。

        6 维特征与 BRIDGE_FEATURE_DIM 对齐：
          f0 demand_data   = visual_features 平均绝对能量（数据/视觉信号存在度）
          f1 demand_res    = tactile + action 平均绝对能量（资源/执行负载）
          f2 demand_know   = cognitive_input + concept_embeddings 能量（知识/认知需求）
          f3 grad_norm     = brain_state 的逐样本 RMS（演化幅度代理）
          f4 grad_cos      = world_state ↔ cognitive_input 余弦相似度（方向一致性代理）
          f5 gen_loss      = audio_features 平均绝对能量（生成景观/重建难度代理）

        伪标签：批内标准化后按"资源紧张度 load"min-max→[0,1]，4 档分桶成调度先验。
        X 全程 detach（数据不回传），梯度只经 self._net 流入本组件参数。

        Returns:
            (X, pseudo)；无任何可用模态张量时返回 (None, None)。
        """
        vf = self._dev_tensor(batch, "visual_features")
        af = self._dev_tensor(batch, "audio_features")
        brs = self._dev_tensor(batch, "brain_state")
        wst = self._dev_tensor(batch, "world_state")
        if wst is None:
            wst = self._dev_tensor(batch, "state")
        cin = self._dev_tensor(batch, "cognitive_input")
        tac = self._dev_tensor(batch, "tactile")
        act = self._dev_tensor(batch, "action")
        cemb = self._dev_tensor(batch, "concept_embeddings")

        # 任一可用模态张量确定 N
        N = None
        for t in (vf, af, brs, wst, cin, tac, act, cemb):
            if t is not None:
                N = int(t.shape[0])
                break
        if not N:
            return None, None

        def _energy(t: Optional[torch.Tensor]) -> torch.Tensor:
            """(N,D) → (N,) 平均绝对能量；缺失返回 0。"""
            if t is None:
                return torch.zeros(N, device=dev)
            # [P714] 批大小广播：批次内各模态张量批维不一致（如 brs (1,D) vs 其它 (4,D)）时取首行扩展
            if t.shape[0] != N:
                t = t[:1].expand(N, t.shape[-1])
            return t.detach().abs().mean(dim=1)

        def _rms(t: Optional[torch.Tensor]) -> torch.Tensor:
            if t is None:
                return torch.zeros(N, device=dev)
            if t.shape[0] != N:
                t = t[:1].expand(N, t.shape[-1])
            return t.detach().norm(dim=1) / (float(t.shape[-1]) ** 0.5)

        f0 = _energy(vf)
        f1 = _energy(tac) + _energy(act)
        f2 = _energy(cin) + _energy(cemb)
        f3 = _rms(brs)
        # [P879-11] F.cosine_similarity(dim=1) 要求两边特征维（最后一维）相等；
        #   跨源张量（如 state=64 / cognitive_input=128）来自不同投影空间，
        #   维度天然不同，余弦无定义 → 仅批维相等不够，须同时校验特征维，
        #   否则降级 f4=0（与批维不一致的降级口径一致，不强行对齐/改上游）。
        if (wst is not None and cin is not None
                and wst.shape[0] == cin.shape[0]
                and wst.shape[-1] == cin.shape[-1]):
            f4 = F.cosine_similarity(wst.detach(), cin.detach(), dim=1)
        else:
            f4 = torch.zeros(N, device=dev)
        f5 = _energy(af)

        X = torch.stack([f0, f1, f2, f3, f4, f5], dim=1).detach()  # (N,6)

        # 批内标准化（稳定伪标签阈值；std≈0 时保护为 1）
        mean = X.mean(dim=0, keepdim=True)
        std = X.std(dim=0, keepdim=True)
        std = torch.where(std < 1e-6, torch.ones_like(std), std)
        Xn = (X - mean) / std

        # 调度先验伪标签：资源紧张度 → 4 档
        w = float(self._ss_load_weight)
        load = (Xn[:, 0] + Xn[:, 1] + Xn[:, 2]) * w + Xn[:, 3] + Xn[:, 5] - Xn[:, 4]
        lo, hi = load.min(), load.max()
        if float(hi - lo) < 1e-6:
            score = torch.full_like(load, 0.5)
        else:
            score = (load - lo) / (hi - lo)
        pseudo = torch.bucketize(
            score, torch.tensor([0.25, 0.5, 0.75], device=dev, dtype=score.dtype)
        ).long()
        return X, pseudo

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    # ── 推理接口 ──
    @torch.no_grad()
    def suggest_mode(self, demand: Dict[str, float],
                     grad_norm: float = 0.0, grad_cos: float = 0.0,
                     gen_loss: float = 0.0) -> Dict[str, Any]:
        """演化-需求状态 → 调度模式建议

        Args:
            demand: SelfDemandPerception.aggregate_demand 输出
                    {"data","resources","knowledge"}
            grad_norm: CognitiveWeightStack.gradient_norm（演化幅度）
            grad_cos:  CognitiveWeightStack.gradient_direction_cosine（方向一致性）
            gen_loss:  MCGM 生成损失（进入景观/调度）
        Returns:
            {"mode": str, "mode_index": int, "probs": Dict[str,float],
             "features": List[float]}
        """
        self.eval()
        feat = np.array([
            float(demand.get("data", 0.0)),
            float(demand.get("resources", 0.0)),
            float(demand.get("knowledge", 0.0)),
            float(grad_norm), float(grad_cos), float(gen_loss),
        ], dtype=np.float32).reshape(1, -1)
        logits = self._net(torch.from_numpy(feat))
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        idx = int(np.argmax(probs))
        mode = MODE_NAMES[idx]
        self._stats["inferences"] += 1
        self._stats["mode_counts"][mode] += 1
        return {
            "mode": mode,
            "mode_index": idx,
            "probs": {MODE_NAMES[i]: float(probs[i]) for i in range(self.num_modes)},
            "features": [float(v) for v in feat[0]],
        }

    @torch.no_grad()
    def observe_and_suggest(self, batch: dict) -> Dict[str, Any]:
        """[P445 G5] 引擎训练回调入口：从 batch 统计口径构造演化-需求状态并调用 suggest_mode。

        由 WholeBrainTrainingEngine.train_component_step 在本组件 train_step 后
        以 hasattr 门控调用（纯观测，@no_grad，不参与 loss/backward），使 suggest_mode
        的调度建议在训练循环中被**真实消费**并回写 metrics（可观测闭环）。
        口径与 train_step 自监督分支一致（复用 _build_self_supervised）。
        """
        X, _ = self._build_self_supervised(batch, self._first_dev())
        counts = dict(self._stats["mode_counts"])
        if X is None or len(X) == 0:
            return {"mode": None, "mode_counts": counts, "note": "ss_unavailable"}
        m = X.mean(dim=0)  # (6,) 批级聚合
        sug = self.suggest_mode(
            demand={"data": float(m[0]), "resources": float(m[1]),
                    "knowledge": float(m[2])},
            grad_norm=float(m[3]), grad_cos=float(m[4]), gen_loss=float(m[5]),
        )
        return {"mode": sug["mode"], "mode_index": sug["mode_index"],
                "probs": sug["probs"], "mode_counts": self.get_stats()["mode_counts"]}

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)
