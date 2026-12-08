# -*- coding: utf-8 -*-
r"""
CognitiveWeightStack — 认知权重世代堆栈

多代训练权重不覆盖、迭代加载、形成认知叠加态。

核心思想：
  不同世代的权重在 Hilbert 认知空间中形成"叠加态"
  世代差异 = 认知梯度

用法：
  from common.L2_0_tools.modeling.weights.cognitive_stack import CognitiveWeightStack
  
  stack = CognitiveWeightStack(max_generations=5)
  stack.push(state_dict, generation=1, phase="foundation", loss=0.5)
  stack.push(state_dict2, generation=2, phase="reality_calibration", loss=0.3)
  
  blended = stack.blend(method="weighted_sum")
  grad = stack.cognitive_gradient(gen1=0, gen2=1)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("CognitiveWeightStack")

# ── 方向余弦健康分类（模块级纯函数，供多处复用：本类 / dynamic.py / pretrained_inject.py） ──

# 方向余弦健康分类阈值
DIRECTION_COS_LINEAR = 0.5
DIRECTION_COS_OSCILLATION = -0.5


def classify_direction_cosine(cosine: float) -> str:
    """方向余弦健康分类：>0.5 线性进化；<-0.5 振荡回归；其余 正交偏移"""
    if cosine > DIRECTION_COS_LINEAR:
        return "linear_evolution"
    if cosine < DIRECTION_COS_OSCILLATION:
        return "oscillation_regression"
    return "orthogonal_shift"


def gradient_cosine(grad1: Dict[str, Any], grad2: Dict[str, Any]) -> float:
    """两个梯度 state_dict 之间的方向余弦（cos 相似度）。

    与 gradient_direction_cosine 同源算法，但直接作用于已算好的梯度字典，
    供流式路径（stream_push_from_disk 不保留全部世代）及跨模块复用。
    """
    if not grad1 or not grad2:
        return 0.0

    common_keys = set(grad1.keys()) & set(grad2.keys())
    if not common_keys:
        return 0.0

    dot_product = 0.0
    norm1 = 0.0
    norm2 = 0.0

    for key in common_keys:
        g1 = grad1[key]
        g2 = grad2[key]

        if hasattr(g1, 'flatten'):
            g1_flat = g1.flatten().float()
            g2_flat = g2.flatten().float()
            dot_product += (g1_flat * g2_flat).sum().item()
            norm1 += (g1_flat ** 2).sum().item()
            norm2 += (g2_flat ** 2).sum().item()

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2) ** 0.5


@dataclass
class WeightGeneration:
    """单代权重记录"""
    
    generation: int
    weights: Dict[str, Any] = field(repr=False)
    phase: str = "unknown"
    loss: float = 0.0
    alpha: float = 1.0
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "generation": self.generation,
            "phase": self.phase,
            "loss": self.loss,
            "alpha": self.alpha,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


class IncrementalBlendAccumulator:
    """增量 blend 累加器 — 时空分片 Phase 1 核心（2026-08-21）

    冷启动多世代叠加的 O(N·模型大小) 内存峰值 → O(1·模型大小 + 1·累加器)：
      每次 add(weights, alpha) 只更新累加器（Σαᵢ·Wᵢ）与总权重和（Σαᵢ），
      不保留任何世代完整权重；blend() = 累加器 / 总权重和，随时可输出。

    数学等价：批量加权平均 blend = Σ(αᵢ·Wᵢ)/Σ(αᵢ)
             增量累加器 blend = accumulator / total_alpha（逐代累加结果相同）
    """

    def __init__(self):
        self._acc: Dict[str, Any] = {}
        self._total_alpha = 0.0
        self._count = 0

    @property
    def total_alpha(self) -> float:
        return self._total_alpha

    @property
    def count(self) -> int:
        """已累加世代数"""
        return self._count

    def add(self, weights: Dict[str, Any], alpha: float) -> None:
        """累加一代：acc += α·W（只保留累加器，不保留该代权重）"""
        import torch
        if not weights:
            return
        alpha = float(alpha or 0.0)
        if alpha == 0.0:
            return
        for k, v in weights.items():
            if hasattr(v, "detach"):
                term = v.detach().float().clone() * alpha
            else:
                import numpy as np
                if isinstance(v, np.ndarray):
                    term = torch.from_numpy(np.asarray(v)).float() * alpha
                else:
                    continue
            if k in self._acc:
                self._acc[k] = self._acc[k] + term
            else:
                self._acc[k] = term
        self._total_alpha += alpha
        self._count += 1

    def blend(self) -> Dict[str, Any]:
        """当前 blend：累加器 / 总权重和（O(1·模型大小) 内存输出）"""
        if self._total_alpha <= 0 or not self._acc:
            return {}
        return {k: (v / self._total_alpha) for k, v in self._acc.items()}

    def reset(self) -> None:
        self._acc = {}
        self._total_alpha = 0.0
        self._count = 0


from common.L2_0_tools.modeling.weights.cognitive_stack_persist_mixin import CognitiveStackPersistMixin

class CognitiveWeightStack(CognitiveStackPersistMixin):
    """认知权重世代堆栈
    
    管理多代权重，支持：
      - 世代压入/弹出
      - 权重叠加（多种策略）
      - 认知梯度计算
      - 迭代加载
      - 与 Hilbert 空间集成
    """
    
    def __init__(self, max_generations: int = 5, 
                 blend_method: str = "weighted_sum",
                 alpha_decay: float = 0.8):
        """
        Args:
            max_generations: 最大保留世代数
            blend_method: 叠加方法 (weighted_sum/exponential/ensemble/hilbert)
            alpha_decay: 指数衰减系数 (用于 exponential 方法)
        """
        self._generations: List[WeightGeneration] = []
        self._max_generations = max_generations
        self._blend_method = blend_method
        self._alpha_decay = alpha_decay
        self._current_gen = 0
    
    # ── 基本操作 ──────────────────────────────────────
    
    def push(self, weights: Dict[str, Any], 
             phase: str = "unknown",
             loss: float = 0.0,
             alpha: Optional[float] = None,
             metadata: Optional[Dict[str, Any]] = None) -> int:
        """压入新一代权重
        
        Args:
            weights: state_dict
            phase: 训练阶段名称
            loss: 该代损失值
            alpha: 叠加权重（None则自动计算）
            metadata: 额外元数据
        
        Returns:
            新世代编号
        """
        self._current_gen += 1
        gen = self._current_gen
        
        if alpha is None:
            alpha = self._compute_default_alpha(gen)
        
        generation = WeightGeneration(
            generation=gen,
            weights=weights,
            phase=phase,
            loss=loss,
            alpha=alpha,
            metadata=metadata or {},
        )
        
        self._generations.append(generation)
        
        # 超过最大世代数时移除最老的
        while len(self._generations) > self._max_generations:
            removed = self._generations.pop(0)
            logger.info("移除最老世代: g%d (phase=%s)", removed.generation, removed.phase)
        
        logger.info("压入新世代: g%d (phase=%s, loss=%.4f, alpha=%.3f)", 
                     gen, phase, loss, alpha)
        return gen
    
    def pop(self) -> Optional[WeightGeneration]:
        """弹出最新一代"""
        if not self._generations:
            return None
        return self._generations.pop()
    
    def get(self, generation: int) -> Optional[WeightGeneration]:
        """获取指定世代"""
        for g in self._generations:
            if g.generation == generation:
                return g
        return None
    
    def latest(self) -> Optional[WeightGeneration]:
        """获取最新一代"""
        return self._generations[-1] if self._generations else None
    
    def oldest(self) -> Optional[WeightGeneration]:
        """获取最老一代"""
        return self._generations[0] if self._generations else None
    
    # ── 权重叠加 ──────────────────────────────────────
    
    def blend(self, method: Optional[str] = None) -> Dict[str, Any]:
        """多代权重叠加
        
        Args:
            method: 叠加方法，默认用初始化时的方法
        
        Returns:
            叠加后的 state_dict
        """
        method = method or self._blend_method
        
        if not self._generations:
            return {}
        if len(self._generations) == 1:
            return dict(self._generations[0].weights)
        
        if method == "weighted_sum":
            return self._blend_weighted_sum()
        elif method == "exponential":
            return self._blend_exponential()
        elif method == "equal":
            return self._blend_equal()
        elif method == "latest_only":
            return dict(self.latest().weights)
        else:
            logger.warning("未知叠加方法: %s，使用 weighted_sum", method)
            return self._blend_weighted_sum()
    
    def _blend_weighted_sum(self) -> Dict[str, Any]:
        """加权平均叠加"""
        result = {}
        total_alpha = sum(g.alpha for g in self._generations)
        
        for gen in self._generations:
            w = gen.alpha / total_alpha if total_alpha > 0 else 1.0 / len(self._generations)
            for name, param in gen.weights.items():
                if hasattr(param, 'detach'):
                    p = param.detach().clone() * w
                else:
                    p = param * w
                if name not in result:
                    result[name] = p
                else:
                    result[name] += p
        
        return result
    
    def _blend_exponential(self) -> Dict[str, Any]:
        """指数衰减叠加（越新的权重越大）"""
        result = {}
        n = len(self._generations)
        
        for i, gen in enumerate(self._generations):
            w = self._alpha_decay ** (n - 1 - i)
            for name, param in gen.weights.items():
                if hasattr(param, 'detach'):
                    p = param.detach().clone() * w
                else:
                    p = param * w
                if name not in result:
                    result[name] = p
                else:
                    result[name] += p
        
        total = sum(self._alpha_decay ** (n - 1 - i) for i in range(n))
        if total > 0:
            for name in result:
                result[name] /= total
        
        return result
    
    def _blend_equal(self) -> Dict[str, Any]:
        """等权叠加"""
        result = {}
        n = len(self._generations)
        
        for gen in self._generations:
            for name, param in gen.weights.items():
                if hasattr(param, 'detach'):
                    p = param.detach().clone() / n
                else:
                    p = param / n
                if name not in result:
                    result[name] = p
                else:
                    result[name] += p
        
        return result
    
    # ── 认知梯度 ──────────────────────────────────────
    
    def cognitive_gradient(self, gen_from: int = -2, gen_to: int = -1) -> Dict[str, Any]:
        """计算认知梯度（两世代权重差）
        
        Args:
            gen_from: 起始世代索引（支持负索引）
            gen_to: 目标世代索引（支持负索引）
        
        Returns:
            梯度 state_dict (gen_to - gen_from)
        """
        if len(self._generations) < 2:
            return {}
        
        g_from = self._generations[gen_from]
        g_to = self._generations[gen_to]
        
        gradient = {}
        for name in g_to.weights:
            if name in g_from.weights:
                w_to = g_to.weights[name]
                w_from = g_from.weights[name]
                if hasattr(w_to, 'detach'):
                    gradient[name] = w_to.detach() - w_from.detach()
                else:
                    gradient[name] = w_to - w_from
        
        logger.info("认知梯度: g%d → g%d (%d 个参数有变化)",
                     g_from.generation, g_to.generation, len(gradient))
        return gradient
    
    def gradient_norm(self, gen_from: int = -2, gen_to: int = -1) -> float:
        """计算认知梯度的 L2 范数（认知变化强度）"""
        grad = self.cognitive_gradient(gen_from, gen_to)
        if not grad:
            return 0.0
        
        total = 0.0
        count = 0
        for g in grad.values():
            if hasattr(g, 'norm'):
                total += g.norm().item() ** 2
            else:
                import numpy as np
                total += np.linalg.norm(g.flatten()) ** 2
            count += 1
        
        return (total / max(count, 1)) ** 0.5
    
    def gradient_direction_cosine(self, gen1_from: int = -3, gen1_to: int = -2,
                                    gen2_from: int = -2, gen2_to: int = -1) -> float:
        """计算两个认知梯度方向的余弦相似度（认知演化方向一致性）
        
        返回值：
          1.0 → 方向完全一致（线性演化）
          0.0 → 方向垂直（正交变化）
          -1.0 → 方向相反（振荡/回退）
        """
        import numpy as np  # [P443] 局部导入，兼容 numpy 权重（模块本身不依赖 numpy 顶层）
        grad1 = self.cognitive_gradient(gen1_from, gen1_to)
        grad2 = self.cognitive_gradient(gen2_from, gen2_to)
        
        if not grad1 or not grad2:
            return 0.0
        
        common_keys = set(grad1.keys()) & set(grad2.keys())
        if not common_keys:
            return 0.0
        
        dot_product = 0.0
        norm1 = 0.0
        norm2 = 0.0
        
        for key in common_keys:
            g1 = grad1[key]
            g2 = grad2[key]

            if hasattr(g1, 'flatten'):
                # [P443] 兼容 numpy 与 torch：numpy 无 .float()，统一转成 float32 平铺
                try:
                    g1_flat = g1.flatten().astype(np.float32) \
                        if hasattr(g1, 'astype') else g1.flatten().float()
                    g2_flat = g2.flatten().astype(np.float32) \
                        if hasattr(g2, 'astype') else g2.flatten().float()
                    g1_flat = np.asarray(g1_flat, dtype=np.float32)
                    g2_flat = np.asarray(g2_flat, dtype=np.float32)
                except Exception:
                    continue
                dot_product += float(np.sum(g1_flat * g2_flat))
                norm1 += float(np.sum(g1_flat ** 2))
                norm2 += float(np.sum(g2_flat ** 2))
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2) ** 0.5

    # ── 认知坍塌主动干预（告警 + 可回滚） ──────────────────
    # 方向余弦健康分类 / 梯度余弦相似度：纯算法已下沉为模块级函数
    #（classify_direction_cosine / gradient_cosine），此处不再内联复刻。

    def detect_cognitive_regression(self, gen1_from: int = -3, gen1_to: int = -2,
                                    gen2_from: int = -2, gen2_to: int = -1,
                                    allow_rollback: bool = True) -> Dict[str, Any]:
        """认知坍塌主动干预：度量方向余弦 + 健康判定 + 可选回滚快照。

        检测到「振荡回归」（cosine < -0.5）时：
          - 记录结构化告警日志（不改动任何权重）
          - 若 allow_rollback：附带目标世代权重快照（回滚能力），交调用方决定是否恢复

        返回报告 dict：cosine / state / alert / rollback_available /
                        rollback_weights(可选) / gen_indices
        """
        if len(self._generations) < 3:
            return {
                "cosine": 0.0,
                "state": "insufficient_generations",
                "alert": False,
                "rollback_available": False,
                "rollback_weights": None,
                "gen_indices": (gen1_from, gen1_to, gen2_from, gen2_to),
            }

        cosine = self.gradient_direction_cosine(gen1_from, gen1_to, gen2_from, gen2_to)
        state = classify_direction_cosine(cosine)
        alert = (state == "oscillation_regression")

        rollback_weights = None
        if alert and allow_rollback:
            rollback_gen_idx = gen2_from if gen2_from >= 0 else len(self._generations) + gen2_from
            if 0 <= rollback_gen_idx < len(self._generations):
                rollback_weights = self._generations[rollback_gen_idx].weights

        report: Dict[str, Any] = {
            "cosine": cosine,
            "state": state,
            "alert": alert,
            "rollback_available": rollback_weights is not None,
            "rollback_weights": rollback_weights,
            "gen_indices": (gen1_from, gen1_to, gen2_from, gen2_to),
        }

        if alert:
            logger.warning(
                "认知坍塌预警（振荡回归）: 方向余弦=%.3f, 状态=%s, 世代=%s → 可回滚",
                cosine, state, (gen1_from, gen1_to, gen2_from, gen2_to))
        else:
            logger.info("认知方向健康: 方向余弦=%.3f, 状态=%s", cosine, state)

        return report

    # ── Hilbert 空间投影 ──────────────────────────────
    
    def project_to_hilbert(self, hilbert_projection_fn=None) -> List[Any]:
        """将各代权重投影到 Hilbert 空间
        
        Args:
            hilbert_projection_fn: 投影函数 (state_dict) → state_vector
        
        Returns:
            各代在 Hilbert 空间中的投影向量列表
        """
        if hilbert_projection_fn is None:
            # 默认：使用权重扁平化为向量
            return [self._flatten_weights(g.weights) for g in self._generations]
        
        return [hilbert_projection_fn(g.weights) for g in self._generations]
    
    def _flatten_weights(self, weights: Dict[str, Any]) -> Any:
        """将权重扁平化为向量"""
        import torch
        tensors = []
        for v in weights.values():
            if hasattr(v, 'flatten'):
                tensors.append(v.flatten().float())
        if tensors:
            return torch.cat(tensors)
        return None
    
    def hilbert_overlap(self, gen1: int = -2, gen2: int = -1) -> float:
        """计算两世代在 Hilbert 空间的重叠度（内积）
        
        重叠度 = ⟨ψ_gen1|ψ_gen2⟩
        """
        if len(self._generations) < 2:
            return 0.0
        
        projections = self.project_to_hilbert()
        p1 = projections[gen1]
        p2 = projections[gen2]
        
        if p1 is None or p2 is None:
            return 0.0
        
        if hasattr(p1, 'dot'):
            overlap = p1.dot(p2).item()
            norm1 = p1.norm().item()
            norm2 = p2.norm().item()
        else:
            import numpy as np
            overlap = np.dot(p1, p2)
            norm1 = np.linalg.norm(p1)
            norm2 = np.linalg.norm(p2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return overlap / (norm1 * norm2)
    
    # ── 迭代加载 ──────────────────────────────────────
    
    def iter_load(self, model_state_dict: Dict[str, Any]):
        """迭代加载生成器：逐代加载权重，每次返回当前叠加态
        
        用法：
          for gen_idx, blended_state in stack.iter_load(initial_state):
              model.load_state_dict(blended_state)
              # 做一些计算
              yield  # 继续下一代
        """
        temp_stack = CognitiveWeightStack(
            max_generations=self._max_generations,
            blend_method=self._blend_method,
            alpha_decay=self._alpha_decay,
        )
        
        # 从最老到最新逐代加载
        for gen in self._generations:
            temp_stack._generations.append(gen)
            temp_stack._current_gen = gen.generation
            blended = temp_stack.blend()
            yield gen.generation, blended

    # ── 磁盘持久化（防篡改） ──────────────────────────

    # manifest schema v2.0 — 每代权重带 SHA256 + 精确时间戳 + hash 链签名
    # 防御目标: 类似 DLL 注入的权重注入攻击
    #   1. 文件 SHA256 校验 → 防止替换/篡改权重内容
    #   2. 文件大小校验 → 防止追加恶意数据
    #   3. chain_hash 链 → 篡改任何一代都会断裂整条链
    #   4. manifest_hash → 防止篡改 manifest 本身
    #   5. 未知文件检测 → 防止注入额外 gen_*.safetensors
    #   6. 时间戳合理性 → 防止未来时间戳伪造

    @staticmethod
    def _sha256_file(filepath: str) -> str:
        """计算文件的 SHA256 哈希"""
        import hashlib
        h = hashlib.sha256()
        with open(filepath, "rb") as f:
            while True:
                chunk = f.read(8192 * 1024)  # 8MB chunks
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _utc_timestamp() -> str:
        """生成精确到微秒的 UTC ISO8601 时间戳"""
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    # ──────────────────────────────────────────────────────────────
    #  [P4-fix 2026-07-30] 空间分片: 单代 > SHARD_MB 时自动切多片
    # ──────────────────────────────────────────────────────────────
    SHARD_MB = 500

    @staticmethod
    def _estimate_nbytes(tensor) -> int:
        """估算一个张量占磁盘的近似字节数（按元素字节统计）"""
        if hasattr(tensor, "numel") and hasattr(tensor, "element_size"):
            return tensor.numel() * tensor.element_size()
        if hasattr(tensor, "nbytes"):
            return tensor.nbytes
        import numpy as np
        if isinstance(tensor, np.ndarray):
            return tensor.nbytes
        return 0

    # [P168] 磁盘持久化组已提取到 cognitive_stack_persist_mixin.py

    # ── 查询 ──────────────────────────────────────────

    @property
    def generations(self) -> List[WeightGeneration]:
        """所有世代列表（按时间顺序）"""
        return list(self._generations)
    
    @property
    def size(self) -> int:
        """当前世代数"""
        return len(self._generations)
    
    @property
    def current_generation(self) -> int:
        """当前世代编号"""
        return self._current_gen
    
    def summary(self) -> Dict[str, Any]:
        """堆栈摘要"""
        return {
            "total_generations": len(self._generations),
            "current_generation": self._current_gen,
            "max_generations": self._max_generations,
            "blend_method": self._blend_method,
            "generations": [g.to_dict() for g in self._generations],
        }
    
    # ── 内部方法 ──────────────────────────────────────
    
    def _compute_default_alpha(self, generation: int) -> float:
        """计算默认 alpha 值"""
        # 越新的世代 alpha 越大
        if generation <= 1:
            return 0.3
        return min(1.0, 0.3 + 0.15 * (generation - 1))


__all__ = ["CognitiveWeightStack", "WeightGeneration", "IncrementalBlendAccumulator"]

