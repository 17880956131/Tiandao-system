# -*- coding: utf-8 -*-
"""基因池 (GenePool) — 参数快照的演化管理

P33-4: 利用已有的 save_consciousness() 快照系统（六层结构），
将参数层（L0）作为基因型，用于变异、交叉、繁殖。

基因池是"进化社区"的核心——它存储所有存活个体的基因，
并通过 mutation_rate 和 crossover 产生新基因。
"""
from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

_logger = logging.getLogger("tianqun.gene_pool")


@dataclass
class GeneEntry:
    """基因条目：一个个体的基因型快照"""
    instance_id: str
    generation: int
    parent_ids: List[str] = field(default_factory=list)
    fitness: float = 0.0
    snapshot: Optional[Dict[str, Any]] = None      # 完整的六层快照
    parameters: Optional[Dict[str, Any]] = None    # 仅 L0 参数层（基因型）
    born_tick: int = 0
    death_tick: int = 0                            # 0=存活中
    metadata: Dict[str, Any] = field(default_factory=dict)


class GenePool:
    """基因池：管理所有存活个体的基因型

    职责：
      1. 存储基因条目
      2. 从 assembler 实例提取基因型（参数层）
      3. 应用基因型到 assembler 实例（载入参数）
      4. 变异操作（对参数加噪声）
      5. 交叉操作（两个基因型加权融合）
    """

    _tiandao_meta = {
        "name": "gene_pool",
        "brain_region": "dorsolateral_pfc_gene",
        "brain_function": "背外侧前额叶基因库 — 基因型存储与演化操作",
        "role": "storage",
        "trainable": False,
        "call_method": "extract_gene",
        "description": "基因池管理，变异/交叉/提取/注入操作",
    }

    def __init__(self, pool_size: int = 20):
        self._pool_size = pool_size
        self._genes: Dict[str, GeneEntry] = {}
        self._generation_counter: int = 1
        self._snapshot_dir: Optional[Path] = None

    # ── 基因提取与注入 ──

    def extract_gene(self, instance_id: str, assembler,
                     generation: int = 1,
                     parent_ids: Optional[List[str]] = None,
                     fitness: float = 0.0) -> GeneEntry:
        """从 assembler 实例提取基因型"""
        import torch
        import numpy as np

        params = {}
        try:
            auto_trainables = getattr(assembler, '_auto_trainables', {})
            for name, entry in auto_trainables.items():
                inst = entry.get("instance")
                if inst is None or not hasattr(inst, "parameters"):
                    continue
                param_dict = {}
                for pname, p in inst.named_parameters():
                    if p.requires_grad:
                        param_dict[pname] = {
                            "data": p.data.detach().cpu().clone(),
                            "shape": list(p.shape),
                        }
                if param_dict:
                    params[name] = param_dict
        except Exception as e:
            _logger.warning("基因提取失败(%s): %s", instance_id, e)

        gene = GeneEntry(
            instance_id=instance_id,
            generation=generation,
            parent_ids=list(parent_ids or []),
            fitness=fitness,
            parameters=params,
            born_tick=getattr(assembler, '_tick_count', 0),
            metadata={
                "eci": float(getattr(assembler, '_last_eci', 0.0)),
                "energy": float(getattr(assembler, '_energy_budget', 100.0)),
                "self_p": float(getattr(assembler, '_self_p', 0.0)),
                "awakened": getattr(assembler, '_awakened', False),
            },
        )
        self._genes[instance_id] = gene
        if len(self._genes) > self._pool_size:
            # 淘汰最老的条目（保留幸存者列表的基因型）
            oldest = min(self._genes.keys(),
                        key=lambda k: self._genes[k].born_tick)
            del self._genes[oldest]

        return gene

    def inject_gene(self, gene: GeneEntry, assembler) -> bool:
        """将基因型注入到 assembler 实例（载入参数）"""
        import torch

        if gene.parameters is None:
            return False
        try:
            auto_trainables = getattr(assembler, '_auto_trainables', {})
            for name, param_dict in gene.parameters.items():
                entry = auto_trainables.get(name)
                if entry is None:
                    continue
                inst = entry.get("instance")
                if inst is None or not hasattr(inst, "parameters"):
                    continue
                state_dict = {}
                for pname, p in inst.named_parameters():
                    if pname in param_dict:
                        stored = param_dict[pname]
                        if isinstance(stored, dict):
                            tensor = stored["data"]
                        else:
                            tensor = stored
                        if p.shape == tensor.shape:
                            state_dict[pname] = tensor.to(p.device)
                if state_dict:
                    inst.load_state_dict(state_dict, strict=False)
                    _logger.debug("基因注入: %s -> %s (%d params)", gene.instance_id, name, len(state_dict))
                else:
                    _logger.debug("基因注入: %s -> %s (无匹配参数)", gene.instance_id, name)
            return True
        except Exception as e:
            _logger.warning("基因注入失败(%s): %s", gene.instance_id, e)
            return False

    # ── 变异操作 ──

    def mutate(self, gene: GeneEntry, mutation_rate: float = 0.02) -> GeneEntry:
        """对基因型施加变异（参数加噪声）

        mutation_rate 与父代 fitness 成反比：
          - 高 fitness → 低变异率（优秀基因需保留）
          - 低 fitness → 高变异率（差基因需大胆探索）
        """
        import torch
        import copy

        if gene.parameters is None:
            return gene

        # fitness 越高，变异越小
        fitness_factor = max(0.2, 1.0 - gene.fitness)
        effective_rate = mutation_rate * fitness_factor

        mutated_params = {}
        for name, param_dict in gene.parameters.items():
            module_params = {}
            for pname, pdata in param_dict.items():
                if isinstance(pdata, dict):
                    tensor = pdata["data"].clone()
                else:
                    tensor = pdata.clone() if hasattr(pdata, 'clone') else pdata
                if isinstance(tensor, torch.Tensor):
                    noise = torch.randn_like(tensor) * effective_rate * tensor.std()
                    tensor = tensor + noise
                    module_params[pname] = {"data": tensor, "shape": list(tensor.shape)}
                else:
                    module_params[pname] = pdata
            mutated_params[name] = module_params

        mutated = copy.deepcopy(gene)
        mutated.parameters = mutated_params
        mutated.instance_id = f"{gene.instance_id}_mut"
        mutated.parent_ids = [gene.instance_id]
        mutated.metadata["mutation_rate"] = effective_rate
        mutated.metadata["source"] = "mutation"

        return mutated

    # ── 交叉操作 ──

    def crossover(self, parent_a: GeneEntry, parent_b: GeneEntry,
                  child_id: str, alpha: float = 0.5) -> Optional[GeneEntry]:
        """两个基因型交叉产生子代（权重加权平均）

        alpha=0.5 表示两个父代各贡献 50%。
        """
        import torch
        import copy

        if parent_a.parameters is None or parent_b.parameters is None:
            return None

        child_params = {}
        common_keys = set(parent_a.parameters.keys()) & set(parent_b.parameters.keys())

        for name in common_keys:
            pa_module = parent_a.parameters[name]
            pb_module = parent_b.parameters[name]
            module_params = {}
            common_pnames = set(pa_module.keys()) & set(pb_module.keys())

            for pname in common_pnames:
                pa = pa_module[pname]
                pb = pb_module[pname]
                if isinstance(pa, dict) and isinstance(pb, dict):
                    ta, tb = pa["data"], pb["data"]
                    if isinstance(ta, torch.Tensor) and isinstance(tb, torch.Tensor):
                        if ta.shape == tb.shape:
                            fused = ta * alpha + tb * (1.0 - alpha)
                            module_params[pname] = {"data": fused, "shape": list(fused.shape)}
                        else:
                            module_params[pname] = pa  # 形状不匹配，继承父A
                    else:
                        module_params[pname] = pa
                else:
                    module_params[pname] = pa

            if module_params:
                child_params[name] = module_params

        if not child_params:
            return None

        child = GeneEntry(
            instance_id=child_id,
            generation=max(parent_a.generation, parent_b.generation) + 1,
            parent_ids=[parent_a.instance_id, parent_b.instance_id],
            fitness=0.0,
            parameters=child_params,
            metadata={
                "source": "crossover",
                "parent_a_fitness": parent_a.fitness,
                "parent_b_fitness": parent_b.fitness,
                "alpha": alpha,
            },
        )
        self._genes[child_id] = child
        return child

    # ── [P816] 有界标量基因变异/交叉（目标参数 β/γ/δ/w_main） ──────────────
    # 背景（P814）：现有 tensor mutate(L152) 用 tensor.std() 做自适应噪声尺度。
    # 目标参数 β/γ/δ/w_main 是 float 标量——若硬存 0-d 张量，.std()=0 → 噪声=0
    # → 变异完全失效。此处扩展"有界标量变异"：σ_k=step×(hi-lo)×fitness_factor，
    #   fitness_factor=max(0.2, 1-fitness)（复用 L166 高 fit 小变异语义），
    #   变异后逐维 clip 到 [lo,hi]（不越界）。用显式边界宽度做 σ，不依赖 tensor.std()。
    # 与张量基因正交：以下方法作用于 GeneEntry.parameters 为扁平 {name: float} 的标量基因，
    # 不影响 extract_gene/inject_gene/张量 mutate 的既有行为。
    #
    # [P823 模因层语义澄清] 以下 mutate_scalar_gene/crossover_scalar_genes 操作的
    # "标量基因" = 模因层目标信条（β/γ/δ/w_main，指导训练的权重配比），**不是**模型
    # 权重/架构。本类名为 GenePool 是进化计算工程惯例（P814 起沿用，P823 拍板不重命名）；
    # 真正碰模型张量权重的是上方 tensor mutate(L152)/crossover(L196)/extract_gene/
    # inject_gene 那套通路，与本线目标参数进化正交、互不影响。三层语义：
    #   模因层=β/γ/δ/w_main（本线进化对象）；基因层=模型架构/权重（不经本线遗传算子）；
    #   表型=训练产生的模型本体（由训练得到，不作父代杂交）。

    def mutate_scalar_gene(self, gene: GeneEntry,
                           bounds: Dict[str, Tuple[float, float]],
                           mutation_step: float = 0.15,
                           rng: Optional[Any] = None) -> GeneEntry:
        """有界标量变异——对扁平标量基因字典施加高斯变异并 clip 边界。

        Args:
            gene: GeneEntry，parameters 须为扁平 {name: float} 标量字典。
            bounds: {name: (lo, hi)} 每维边界（变异/交叉都 clip 到此区间）。
            mutation_step: 变异步长占边界宽度比例（默认 0.15=单代噪声量级≤~15% 边界宽度）。
            rng: 可选 numpy.random.Generator（探针可复现）；None → 标准库 random。

        Returns:
            新 GeneEntry（parameters=变异后标量字典，parent_ids=[gene.id]，source="mutation"）。
            无标量 parameters / 无边界 → 原样返回（零副作用）。
        """
        if not isinstance(gene.parameters, dict) or not gene.parameters:
            return gene
        if not bounds:
            return gene
        if rng is None:
            import random
            def _noise(std: float) -> float:
                return random.gauss(0.0, std)
        else:
            def _noise(std: float) -> float:
                return float(rng.normal(0.0, std))

        fitness_factor = max(0.2, 1.0 - gene.fitness)
        effective_step = mutation_step * fitness_factor

        child_params: Dict[str, float] = {}
        for name, val in gene.parameters.items():
            lo, hi = bounds.get(name, (val, val))
            try:
                v = float(val)
                width = float(hi) - float(lo)
                sigma = effective_step * width
                v = v + _noise(sigma)
                # clip 边界——目标参数不越界（硬约束）
                v = min(float(hi), max(float(lo), v))
                child_params[name] = v
            except (TypeError, ValueError):
                child_params[name] = val  # 非数值 → 原样保留

        mutated = copy.deepcopy(gene)
        mutated.parameters = child_params
        mutated.instance_id = f"{gene.instance_id}_mut"
        mutated.parent_ids = [gene.instance_id]
        mutated.fitness = 0.0  # 后代 fitness 待重评
        mutated.metadata["mutation_step"] = effective_step
        mutated.metadata["source"] = "mutation"
        return mutated

    def crossover_scalar_genes(self, parent_a: GeneEntry, parent_b: GeneEntry,
                               child_id: str,
                               bounds: Dict[str, Tuple[float, float]],
                               alpha: Optional[float] = None,
                               rng: Optional[Any] = None) -> Optional[GeneEntry]:
        """标量凸加权交叉：child[k]=a[k]·α + b[k]·(1-α)，α∈[0.3,0.7] 随机，clip 边界。

        Args:
            alpha: 固定凸权重；None → [0.3,0.7] 均匀随机（不固定 0.5——P814 §2.2）。
        Returns:
            新 GeneEntry；双方无公共标量键 → None。
        """
        pa = parent_a.parameters if isinstance(parent_a.parameters, dict) else None
        pb = parent_b.parameters if isinstance(parent_b.parameters, dict) else None
        if not pa or not pb:
            return None
        common = set(pa.keys()) & set(pb.keys())
        if not common:
            return None
        if alpha is None:
            if rng is not None:
                alpha = float(rng.uniform(0.3, 0.7))
            else:
                import random
                alpha = random.uniform(0.3, 0.7)
        child_params: Dict[str, float] = {}
        for name in common:
            lo, hi = bounds.get(name, (pa[name], pa[name]))
            v = float(pa[name]) * alpha + float(pb[name]) * (1.0 - alpha)
            v = min(float(hi), max(float(lo), v))  # clip 边界
            child_params[name] = v
        child = GeneEntry(
            instance_id=child_id,
            generation=max(parent_a.generation, parent_b.generation) + 1,
            parent_ids=[parent_a.instance_id, parent_b.instance_id],
            fitness=0.0,
            parameters=child_params,
            metadata={"source": "crossover", "alpha": round(alpha, 4),
                      "parent_a_fitness": parent_a.fitness,
                      "parent_b_fitness": parent_b.fitness},
        )
        self._genes[child_id] = child
        return child

    # ── 查询 ──

    def get_gene(self, instance_id: str) -> Optional[GeneEntry]:
        return self._genes.get(instance_id)

    def get_top_genes(self, n: int = 4) -> List[GeneEntry]:
        """获取 fitness 最高的 n 个基因"""
        sorted_genes = sorted(self._genes.values(),
                             key=lambda g: g.fitness, reverse=True)
        return sorted_genes[:n]

    def remove_gene(self, instance_id: str):
        self._genes.pop(instance_id, None)

    @property
    def active_count(self) -> int:
        return len(self._genes)

    @property
    def generation(self) -> int:
        return self._generation_counter

    def advance_generation(self):
        self._generation_counter += 1
