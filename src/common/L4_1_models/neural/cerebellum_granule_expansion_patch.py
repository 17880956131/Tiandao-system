# -*- coding: utf-8 -*-
"""
小脑扩展再编码稀疏竞争补丁（P566）
================================================

扩展 Cerebellum.predictor 前置 GranuleExpansionLayer，落地小脑 Marr-Albus
算法三段机制：
  1. 苔藓纤维→颗粒细胞扩展再编码（1:expansion_ratio 高维投影，模式分离）
  2. 高尔基细胞反馈抑制（横向抑制：减批均值 + Tanh 有界）
  3. 竞争网络稀疏化（k-WTA：top-k% 保留，其余置 0，模拟 ~1% 平行纤维活跃）

基类: Cerebellum（src/common/L4_1_models/neural/cerebellum.py）
扩展方式: 函数式扩展（主文件 __init__ 末尾调用 extend_cerebellum_with_granule）
不动 forward 主逻辑，predictor 输入维度从 state_dim*memory_depth 改为 expansion_dim

设计依据：docs/validation/P566_小脑扩展再编码与稀疏竞争机制专项.md
参考来源：知乎 https://www.zhihu.com/question/50651851/answer/2091817482948551321

零回归兜底：
  - cerebellum.yaml → granule_expansion.apply_to_predictor=false 时不接入
  - 配置缺失或加载失败时退回默认值 + 日志警告（不崩溃）

创建时间：2026-10-09（P566）
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# =============================================================================
# GranuleExpansionLayer —— 苔藓纤维→颗粒细胞扩展再编码
# =============================================================================
class GranuleExpansionLayer(nn.Module):
    """颗粒细胞扩展再编码层（Marr-Albus 模式分离）。

    输入: (B, input_dim)   —— 时序状态拼接（state_dim * memory_depth）
    输出: (B, expansion_dim) —— 高维稀疏扩展表示

    机制链（前向）：
      1. Linear 扩展（input_dim → expansion_dim，高维投影）
      2. 横向抑制（减批均值，正交化；可关）
      3. Tanh 有界激活
      4. k-WTA 稀疏（top-k% 保留，其余置 0；仅训练期生效）
    """

    def __init__(
        self,
        input_dim: int,
        expansion_ratio: int = 8,
        k_ratio: float = 0.05,
        inhibition_enabled: bool = True,
    ):
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim 必须 > 0，当前 = {input_dim}")
        if expansion_ratio < 1:
            raise ValueError(
                f"expansion_ratio 必须 >= 1，当前 = {expansion_ratio}"
            )
        if not (0.0 < k_ratio <= 1.0):
            raise ValueError(f"k_ratio 须在 (0,1]，当前 = {k_ratio}")

        self.input_dim = input_dim
        self.expansion_ratio = expansion_ratio
        self.expansion_dim = input_dim * expansion_ratio
        self.k_ratio = k_ratio
        self.inhibition_enabled = inhibition_enabled

        # 扩展投影（无偏置，纯线性投影； bias 由下游 Tanh 非线性补偿）
        self.expansion = nn.Linear(input_dim, self.expansion_dim, bias=False)
        # 初始化：小方差，避免初始扩张后幅度过大引发梯度爆炸
        nn.init.normal_(
            self.expansion.weight,
            std=1.0 / (input_dim ** 0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, input_dim) → 输出 (B, expansion_dim)"""
        # 1. 扩展投影（高维拉开相似模式）
        z = self.expansion(x)

        # 2. 横向抑制（高尔基细胞反馈；减批均值，正交化）
        if self.inhibition_enabled:
            z = z - z.mean(dim=-1, keepdim=True)

        # 3. 有界激活
        z = torch.tanh(z)

        # 4. k-WTA 稀疏（仅训练期；推理期保留全连接，避免信息损失）
        if self.training and self.k_ratio < 1.0:
            k = max(1, int(self.expansion_dim * self.k_ratio))
            # topk 返回 (vals, idx)，沿最后一维取前 k 大
            _, topk_idx = z.topk(k, dim=-1)
            mask = torch.zeros_like(z)
            mask.scatter_(-1, topk_idx, 1.0)
            z = z * mask

        # [P566 L5] 缓存最近一次输出供监控消费（get_granule_activity 读取）
        # detach 避免监控读取触发反向图
        self._last_output = z.detach()

        return z

    def get_activity_stats(self, z: torch.Tensor) -> Dict[str, float]:
        """计算扩展层活跃度统计（供训练监控消费）。"""
        if z.dim() != 2:
            return {}
        with torch.no_grad():
            active_ratio = float((z.abs() > 1e-6).float().mean().item())
            mean_act = float(z.mean().item())
            std_act = float(z.std().item())
        return {
            "active_ratio": active_ratio,
            "mean": mean_act,
            "std": std_act,
        }


# =============================================================================
# 扩展接入函数 —— 主文件 __init__ 末尾调用
# =============================================================================
def extend_cerebellum_with_granule(cerebellum_instance: Any) -> None:
    """给 Cerebellum 实例的 predictor 前置 GranuleExpansionLayer。

    读取 cerebellum.yaml → granule_expansion 段；apply_to_predictor=false
    或配置缺失时直接返回（零回归）。

    接入后 predictor 结构：
      GranuleExpansionLayer(input_dim → expansion_dim)
      → Linear(expansion_dim, 128) → Tanh
      → Linear(128, state_dim) → Tanh
    """
    # --- 1. 读配置（真伪一致：load_yaml_config 是 L2 真实接口） ---
    try:
        from common.L2_0_tools.config.config_router import load_yaml_config
        cfg = load_yaml_config("cerebellum", required=False) or {}
        ge_cfg = cfg.get("granule_expansion", {}) or {}
    except Exception as e:
        logger.warning(
            f"[P566] granule_expansion 配置加载失败，"
            f"回退原 predictor: {e}"
        )
        return

    if not ge_cfg.get("apply_to_predictor", False):
        logger.debug("[P566] granule_expansion.apply_to_predictor=false，跳过")
        return

    # --- 2. 解析超参数（从 yaml 读，禁硬编码） ---
    try:
        expansion_ratio = int(ge_cfg.get("expansion_ratio", 8))
        k_ratio = float(ge_cfg.get("k_ratio", 0.05))
        inhibition = bool(ge_cfg.get("inhibition_enabled", True))
    except (TypeError, ValueError) as e:
        logger.warning(
            f"[P566] granule_expansion 参数解析失败，回退默认值: {e}"
        )
        expansion_ratio, k_ratio, inhibition = 8, 0.05, True

    # --- 3. 计算维度，构造扩展层 ---
    state_dim = cerebellum_instance.state_dim
    memory_depth = cerebellum_instance.memory_depth
    input_dim = state_dim * memory_depth
    expansion_dim = input_dim * expansion_ratio

    granule_layer = GranuleExpansionLayer(
        input_dim=input_dim,
        expansion_ratio=expansion_ratio,
        k_ratio=k_ratio,
        inhibition_enabled=inhibition,
    )

    # --- 4. 重建 predictor（保留原结构，仅改第一层输入维度） ---
    # 原: Linear(in→128)→Tanh→Linear(128→state_dim)→Tanh
    # 新: GranuleLayer(in→exp)→Linear(exp→128)→Tanh→Linear(128→state_dim)→Tanh
    new_predictor = nn.Sequential(
        granule_layer,
        nn.Linear(expansion_dim, 128),
        nn.Tanh(),
        nn.Linear(128, state_dim),
        nn.Tanh(),
    )
    cerebellum_instance.predictor = new_predictor
    # 暴露扩展层引用供外部监控消费（L5）
    cerebellum_instance.granule_expansion = granule_layer

    logger.info(
        "[P566] cerebellum_predictor 扩展接入: "
        f"input={input_dim} → granule_expansion={expansion_dim} "
        f"(ratio={expansion_ratio}, k_ratio={k_ratio}, "
        f"inhibition={inhibition}) → 128 → {state_dim}"
    )


def get_granule_activity(cerebellum_instance: Any) -> Dict[str, float]:
    """供训练监控消费：返回扩展层活跃度统计。

    若未启用扩展层，返回空 dict（不抛异常，零回归）。
    """
    granule = getattr(cerebellum_instance, "granule_expansion", None)
    if granule is None:
        return {}
    # 取最近一次缓存的输出（若有）；无则跑一次空输入
    last_out = getattr(granule, "_last_output", None)
    if last_out is None:
        return {}
    return granule.get_activity_stats(last_out)
