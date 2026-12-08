# -*- coding: utf-8 -*-
"""四维认知树组件 — FourDimensionalCognitiveTree

定位（P442 §3.3）：概念分类树仅覆盖 z 轴（分类层级），无历史关联(x)/
迭代进化(y)/真假属性(w) 维度。本组件在纵向分类树之上扩展为四维认知树：
  - 四维坐标（x=历史关联/进化距离, y=迭代版本, z=分类层级, w=真假置信度[-1,1]）
  - 真实/生成特征分布统计（均值/方差）→ 高斯负对数似然(NLL)密度比判真假
  - 四维注意力：按任务类型调轴权重（真实性 w×2 / 分类 z×1.5 / 历史 x×1.2）

约束：P373 五项接口；train_step 缺失输入零损失降级；坐标/分布结构只读。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.L1_0_definitions.trainer_types import TrainStepResult

logger = logging.getLogger("FourDimensionalCognitiveTree")


class FourDimensionalCognitiveTree(nn.Module):
    """四维认知树（概念分类树之上扩展 x/y/z/w 四维坐标）

    坐标语义：
      x = 历史关联/进化距离（始祖鸟 → 现代鸟类）
      y = 迭代版本（鸟类_v1 → 鸟类_v3）
      z = 分类层级（生物 → 动物 → 鸟类 → 知更鸟）
      w = 真假置信度 [-1,1]（真实突变 w→1.0；AI 生成 w→-1.0）

    真假判别：分别统计真实/生成特征分布，用 NLL 密度比判断新特征归属
    （高维方差不对称时马氏距离会失真，故用 NLL，见 P442 §10.6）。
    """

    def __init__(self, input_dim: int = 128, proj_dim: int = 64,
                 max_concepts: int = 4096):
        super().__init__()
        self.input_dim = int(input_dim)
        self.proj_dim = int(proj_dim)
        self.max_concepts = int(max_concepts)
        self._nodes: Dict[str, Dict[str, Any]] = {}
        # 特征投影（检测特征 → 认知度量空间）
        self._feat_proj = nn.Linear(input_dim, proj_dim)
        # 真假判别头（投影空间 → 真实性 logit，与 NLL 密度比互补）
        self._auth_head = nn.Linear(proj_dim, 1)
        # 真实/生成特征分布统计
        self._real_stats = {"mean": None, "var": None, "n": 0}
        self._fake_stats = {"mean": None, "var": None, "n": 0}
        self._stats = {"concept_count": 0, "real_seen": 0, "fake_seen": 0,
                       "trained_steps": 0}

    # ── P373 五接口 ──
    def get_component_name(self) -> str:
        return "four_dimensional_cognitive_tree"

    def is_trainable(self) -> bool:
        return True

    def get_train_config(self):
        from common.L1_0_definitions.trainer_types import ComponentTrainConfig
        return ComponentTrainConfig(
            name=self.get_component_name(), enabled=True,
            learning_rate=1e-4, weight_decay=1e-5, freeze=False,
            grad_clip=1.0, loss_weight=1.0,
        )

    def get_default_train_config(self):
        """[P441] 协议4方法契约：默认训练配置"""
        return self.get_train_config()

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def train_step(self, batch: dict, global_step: int) -> TrainStepResult:
        feats = batch.get("detected_features")
        labels = batch.get("authenticity_labels")   # 1=真实, 0=生成
        if feats is None or labels is None or feats.numel() == 0:
            dev = self._first_dev()
            return TrainStepResult(
                loss=torch.zeros(1, device=dev, requires_grad=True) * 0.0,
                metrics={"loss": 0.0, "skipped": "missing_auth_input"})
        proj = self._feat_proj(feats)
        pred = torch.sigmoid(self._auth_head(proj).squeeze(-1))
        loss = F.binary_cross_entropy(pred, labels.float().to(pred.device))
        self._stats["trained_steps"] += 1
        return TrainStepResult(
            loss=loss,
            metrics={"loss": float(loss.detach()),
                     "concepts": len(self._nodes)})

    def _first_dev(self):
        p = next(self.parameters(), None)
        return p.device if p is not None else torch.device("cpu")

    # ── 四维坐标 ──
    def add_concept(self, concept_id: str, x: float = 0.0, y: float = 0.0,
                    z: float = 0.0, w: float = 0.0,
                    embedding: Optional[torch.Tensor] = None) -> str:
        """添加概念（四维坐标 + 可选多模态嵌入）"""
        if len(self._nodes) >= self.max_concepts:
            return ""
        cid = str(concept_id)
        self._nodes[cid] = {
            "coords": torch.tensor([float(x), float(y), float(z), float(w)]),
            "embedding": (embedding.detach() if embedding is not None else None),
        }
        self._stats["concept_count"] = len(self._nodes)
        return cid

    def get_coords(self, concept_id: str) -> Optional[torch.Tensor]:
        """查询概念四维坐标（[x,y,z,w]）"""
        node = self._nodes.get(str(concept_id))
        return node["coords"] if node else None

    # ── 特征分布统计 ──
    def add_real_features(self, features: torch.Tensor) -> None:
        """登记真实特征（自然突变/真实图）"""
        self._update_stats(self._real_stats, features)
        self._stats["real_seen"] += 1

    def add_fake_features(self, features: torch.Tensor) -> None:
        """登记生成特征（AI 生成图）"""
        self._update_stats(self._fake_stats, features)
        self._stats["fake_seen"] += 1

    def _update_stats(self, stats: Dict[str, Any],
                      feats: torch.Tensor) -> None:
        f = feats.detach().float()
        m = f.mean(0)
        v = f.var(0, unbiased=False) + 1e-6
        n = stats["n"]
        if n == 0:
            stats["mean"], stats["var"] = m, v
        else:
            stats["mean"] = (stats["mean"] * n + m) / (n + 1)
            stats["var"] = (stats["var"] * n + v) / (n + 1)
        stats["n"] += 1

    # ── 真假判别（NLL 密度比，勿用直接马氏距离，见 P442 §10.6）──
    def _nll(self, feature: torch.Tensor, stats: Dict[str, Any]) -> float:
        """高斯负对数似然：越小越匹配该分布"""
        if stats["mean"] is None:
            return float("inf")
        d = feature.float() - stats["mean"]
        var = stats["var"] + 1e-6
        nll = 0.5 * (torch.log(2 * torch.pi * var) + d * d / var)
        return float(nll.mean())

    def classify_authenticity(self, feature: torch.Tensor):
        """真假判别 → (是否判真, w值, nll_real, nll_fake)

        w 综合 NLL 密度比：更靠近真实分布 → w 偏正；更靠近生成分布 → w 偏负。
        """
        nll_real = self._nll(feature, self._real_stats)
        nll_fake = self._nll(feature, self._fake_stats)
        score = nll_fake / (nll_real + nll_fake + 1e-8)   # 0~1，越大越真
        w = 2.0 * score - 1.0                              # 映射 [-1,1]
        return score > 0.5, w, nll_real, nll_fake

    # ── 四维注意力 ──
    def four_d_attention(self, task: str = "classification") -> torch.Tensor:
        """四轴注意力权重 [x,y,z,w]（按任务类型调权）"""
        w_vec = torch.ones(4)
        if task == "authenticity":
            w_vec[3] = 2.0    # 真实性判断任务：w 轴权重最高
        elif task == "classification":
            w_vec[2] = 1.5    # 分类任务：z 轴（典型性判断）
        elif task == "history":
            w_vec[0] = 1.2    # 历史关联任务：x 轴
        return w_vec

    def get_stats(self) -> Dict[str, Any]:
        return dict(self._stats)
