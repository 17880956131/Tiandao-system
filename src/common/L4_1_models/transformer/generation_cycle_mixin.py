# -*- coding: utf-8 -*-
"""
GenerationCycleMixin — 世代循环加载（[P189] / [P191]）

功能：世代按需加载/循环切换。
- load_generation_cycle(gen_index)：加载指定世代
  - 单源模式（model_path）：创建模型+加载GGUF（[P189]）
  - 多源融合模式（sources + target_arch）：每个源经 ArchitectureAdapter
    迁移到统一目标架构，加权融合后加载（[P191]）
- next_generation()：循环切换到下一世代
- unload_generation()：释放当前世代（省内存）

依赖：GGUFWeightLoader / FourHeadLanguageModel / ArchitectureAdapter
创建：2026-09-06 [P189]，扩展：2026-09-06 [P191] 多源融合
"""
from __future__ import annotations

import gc
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class GenerationCycleMixin:
    """世代循环加载Mixin（[P189]）"""

    def load_generation_cycle(
        self,
        gen_index: int = 1,
        verbose: bool = True,
        device: str = 'cpu',
    ) -> Dict[str, Any]:
        """加载指定世代（按配置创建模型+加载GGUF权重）

        Args:
            gen_index: 世代索引（1-based，从配置的generations列表取）
            verbose: 是否打印信息
            device: 设备

        Returns:
            {"model": 模型实例, "name": 世代名, "stats": 加载统计}
        """
        gens_cfg = getattr(self, '_generations_config', None)
        if not gens_cfg:
            raise RuntimeError(
                "世代配置为空：请先初始化(language_generations配置段)")
        if gen_index < 1 or gen_index > len(gens_cfg):
            raise ValueError(
                f"世代索引越界: {gen_index} (可用1-{len(gens_cfg)})")

        spec = gens_cfg[gen_index - 1]

        # [P191] 多源融合模式：sources 段存在时走融合加载
        if spec.get('sources'):
            return self._load_fused_generation(
                gen_index, spec, verbose=verbose, device=device)

        # 单源模式（[P189] 原逻辑）
        arch = spec.get('arch', {})
        if verbose:
            print(f"\n[世代{gen_index}] {spec['name']}")
            print(f"  路径: {spec['model_path']}")
            print(f"  架构: d_model={arch.get('d_model')} "
                  f"layers={arch.get('n_layers')} "
                  f"heads={arch.get('n_heads')} "
                  f"head_dim={arch.get('head_dim', arch.get('d_model', 0) // arch.get('n_heads', 1))}")

        # 创建模型（对齐世代架构）
        from common.L4_0_engines.language.four_head_model import (
            FourHeadLanguageModel,
        )
        model = FourHeadLanguageModel(
            vocab_size=arch['vocab_size'],
            d_model=arch['d_model'],
            n_layers=arch['n_layers'],
            n_heads=arch['n_heads'],
            num_kv_heads=arch['num_kv_heads'],
            d_ff=arch['d_ff'],
            max_seq_len=arch['max_seq_len'],
            dropout=0.0,
            num_loops=4,          # [P187] 循环Transformer
            adaptive_loops=False,
            max_loops=8,
            head_dim=arch.get('head_dim'),  # [P189] 显式head_dim
        ).to(device)

        # 加载GGUF权重（尽力加载）
        from common.L4_1_models.transformer.gguf_weight_loader import (
            GGUFWeightLoader,
        )
        stats = GGUFWeightLoader(spec['model_path']).load_to_model(
            model,
            target_num_layers=arch['n_layers'],
            strict=False,
            freeze_loaded=False,
        )
        model.eval()

        # 保存当前世代状态
        self._current_generation = gen_index
        self._current_generation_name = spec['name']

        if verbose:
            print(f"  加载: {stats['loaded_tensors']}张量 "
                  f"(跳过{stats['skipped_mismatch']}个形状不匹配)")
            print(f"  参数: {sum(p.numel() for p in model.parameters()):,}")

        return {"model": model, "name": spec['name'], "stats": stats}

    def next_generation(
        self,
        device: str = 'cpu',
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """循环切换到下一世代（gen_N→gen_1 环形）"""
        gens_cfg = getattr(self, '_generations_config', None)
        if not gens_cfg:
            raise RuntimeError("世代配置为空")
        current = getattr(self, '_current_generation', 0)
        next_idx = (current % len(gens_cfg)) + 1
        if verbose:
            print(f"循环切换: 世代{current or 0} → 世代{next_idx}")
        return self.load_generation_cycle(next_idx, verbose=verbose,
                                          device=device)

    def _load_fused_generation(
        self,
        gen_index: int,
        spec: Dict[str, Any],
        verbose: bool = True,
        device: str = 'cpu',
    ) -> Dict[str, Any]:
        """[P191] 多源融合世代加载

        配置格式：
            target_arch: {vocab_size, d_model, n_layers, n_heads,
                          num_kv_heads, d_ff, max_seq_len, head_dim}
            sources:
              - path: "xxx.gguf"
                alpha: 0.5
                arch: {d_model, n_layers, n_heads, num_kv_heads,
                       d_ff, vocab_size, head_dim}

        流程：创建目标模型 → 每个源GGUF加载+ArchitectureAdapter迁移
              → 加权融合 → 加载到目标模型
        """
        from common.L4_0_engines.language.four_head_model import (
            FourHeadLanguageModel,
        )
        from common.L4_1_models.transformer.gguf_weight_loader import (
            GGUFWeightLoader,
        )
        from common.L4_1_models.transformer.architecture_adapter import (
            ArchitectureDescriptor, ArchitectureAdapter,
        )
        import torch

        target_arch = spec['target_arch']
        sources = spec['sources']
        if verbose:
            print(f"\n[世代{gen_index}] {spec['name']} (多源融合)")
            print(f"  目标架构: d_model={target_arch['d_model']} "
                  f"layers={target_arch['n_layers']} "
                  f"heads={target_arch['n_heads']} "
                  f"hd={target_arch.get('head_dim')} "
                  f"d_ff={target_arch['d_ff']}")
            print(f"  源数量: {len(sources)}")
            for i, s in enumerate(sources):
                print(f"    源{i+1}: alpha={s.get('alpha', 1.0)} "
                      f"path={s['path'].split('/')[-1]}")

        # alpha 归一化
        alphas = [float(s.get('alpha', 1.0)) for s in sources]
        total_alpha = sum(alphas)
        if total_alpha > 0:
            alphas = [a / total_alpha for a in alphas]

        # 创建目标模型
        model = FourHeadLanguageModel(
            vocab_size=target_arch['vocab_size'],
            d_model=target_arch['d_model'],
            n_layers=target_arch['n_layers'],
            n_heads=target_arch['n_heads'],
            num_kv_heads=target_arch['num_kv_heads'],
            d_ff=target_arch['d_ff'],
            max_seq_len=target_arch['max_seq_len'],
            dropout=0.0,
            num_loops=4,
            adaptive_loops=False,
            max_loops=8,
            head_dim=target_arch.get('head_dim'),
        ).to(device)

        target_desc = ArchitectureDescriptor(
            d_model=target_arch['d_model'],
            n_layers=target_arch['n_layers'],
            n_heads=target_arch['n_heads'],
            num_kv_heads=target_arch['num_kv_heads'],
            d_ff=target_arch['d_ff'],
            vocab_size=target_arch['vocab_size'],
            head_dim=target_arch.get('head_dim'),
        )

        # 逐源迁移 + 加权融合
        fused_sd: Dict[str, torch.Tensor] = {}
        source_stats = []
        for i, (s, alpha) in enumerate(zip(sources, alphas)):
            s_arch = s['arch']
            # 加载GGUF
            loader = GGUFWeightLoader(s['path'])
            raw_weights = loader.extract_all_weights()
            src_sd = loader.map_to_whole_brain_keys(
                raw_weights, s_arch['n_layers'])
            # ArchitectureAdapter 迁移到目标架构
            src_desc = ArchitectureDescriptor(
                d_model=s_arch['d_model'],
                n_layers=s_arch['n_layers'],
                n_heads=s_arch['n_heads'],
                num_kv_heads=s_arch['num_kv_heads'],
                d_ff=s_arch['d_ff'],
                vocab_size=s_arch['vocab_size'],
                head_dim=s_arch.get('head_dim'),
            )
            adapter = ArchitectureAdapter(src_desc, target_desc)
            # 用临时模型做迁移（获取迁移后的state_dict）
            tmp_model = FourHeadLanguageModel(
                vocab_size=target_arch['vocab_size'],
                d_model=target_arch['d_model'],
                n_layers=target_arch['n_layers'],
                n_heads=target_arch['n_heads'],
                num_kv_heads=target_arch['num_kv_heads'],
                d_ff=target_arch['d_ff'],
                max_seq_len=target_arch['max_seq_len'],
                dropout=0.0,
                num_loops=4,
                head_dim=target_arch.get('head_dim'),
            )
            report = adapter.load_into(tmp_model, src_sd,
                                        freeze_loaded=False)
            migrated_sd = {k: v.clone() for k, v in tmp_model.state_dict().items()
                           if k in report.get('migrations', []) or True}
            # 只取实际迁移的键（report.migrations 中有记录的）
            migrated_keys = {m['key'] for m in report.get('migrations', [])}
            migrated_sd = {k: v for k, v in tmp_model.state_dict().items()
                           if k in migrated_keys}
            del tmp_model
            st = report['stats']
            source_stats.append({
                'source': i + 1,
                'alpha': alpha,
                'loaded': len(migrated_keys),
                'copy': st.get('copy', 0),
                'extend': st.get('extend', 0),
                'crop': st.get('crop', 0),
                'block_map': st.get('block_map', 0),
                'layer_copy': st.get('layer_copy', 0),
                'layer_init': st.get('layer_init', 0),
            })
            if verbose:
                print(f"  源{i+1}迁移: loaded={len(migrated_keys)} "
                      f"copy={st.get('copy',0)} extend={st.get('extend',0)} "
                      f"block_map={st.get('block_map',0)} "
                      f"layer_copy={st.get('layer_copy',0)}")
            # 加权累加
            for k, v in migrated_sd.items():
                if k in fused_sd:
                    fused_sd[k] = fused_sd[k] + alpha * v
                else:
                    fused_sd[k] = alpha * v.clone()
            del migrated_sd, src_sd, raw_weights

        # 加载融合权重到目标模型
        result = model.load_state_dict(fused_sd, strict=False)
        model.eval()

        # 保存世代状态
        self._current_generation = gen_index
        self._current_generation_name = spec['name']

        if verbose:
            common = len(fused_sd)
            print(f"  融合: {common}键加权融合, "
                  f"缺失={len(result.missing_keys)}")
            print(f"  参数: {sum(p.numel() for p in model.parameters()):,}")

        return {
            "model": model,
            "name": spec['name'],
            "stats": {
                "fused_keys": len(fused_sd),
                "missing_keys": len(result.missing_keys),
                "sources": source_stats,
                "mode": "fused",
            },
        }

    @staticmethod
    def unload_generation(model) -> None:
        """释放世代模型（省内存，供循环切换时卸载旧世代）"""
        if model is None:
            return
        del model
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            logger.warning("unload_generation 执行失败: %s", e)


__all__ = ["GenerationCycleMixin"]
