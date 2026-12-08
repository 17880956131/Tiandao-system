# -*- coding: utf-8 -*-
"""
GenerationEvolutionMixin — 世代进化闭环（[P191]）

打通"融合基底→训练→push新世代→加载新世代→继续进化"的完整闭环。

与 GenerationCycleMixin 的分工：
- GenerationCycleMixin：静态世代配置加载（单源GGUF / 多源融合）
- GenerationEvolutionMixin：动态世代进化（训练产物push / 世代重建加载）

依赖：TrainingGenerationStack（训练世代快照栈）
创建：2026-09-06 [P191]
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# 语言模型权重在世代栈中的前缀（与 four_head./matrix./gs. 区分）
_LANG_PREFIX = "language."


class GenerationEvolutionMixin:
    """世代进化闭环Mixin（[P191]）"""

    # ── 训练产物 → 世代快照 ──

    def push_trained_generation(
        self,
        model: Any,
        name: str,
        loss: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """将训练后的模型权重 push 为新世代快照

        Args:
            model: 训练后的 FourHeadLanguageModel 实例
            name: 世代名称（如 "fused_qwen25_deepseek_trained"）
            loss: 训练损失
            metadata: 额外元数据（训练步数、学习率、数据源等）

        Returns:
            世代ID（push失败返回0）
        """
        try:
            from common.L2_0_tools.modeling.weights.training_generation import (
                TrainingGenerationStack,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("世代进化: TrainingGenerationStack不可用: %s", e)
            return 0

        stack = TrainingGenerationStack()
        if not stack.ok:
            logger.warning("世代进化: 世代栈未激活: %s", stack.failed_reason)
            return 0

        # 提取模型权重，加 language. 前缀（与四头/矩阵/意识态区分）
        weights: Dict[str, Any] = {}
        try:
            sd = model.state_dict()
            for k, v in sd.items():
                weights[f"{_LANG_PREFIX}{k}"] = v.detach().clone()
        except Exception as e:  # noqa: BLE001
            logger.warning("世代进化: 权重提取失败: %s", e)
            return 0

        if not weights:
            logger.warning("世代进化: 权重为空，未push")
            return 0

        meta = dict(metadata or {})
        meta.setdefault("source", "generation_evolution")
        meta.setdefault("param_count", sum(p.numel() for p in model.parameters()))

        gen_id = stack.push_training_generation(
            name=name, weights=weights, loss=float(loss), metadata=meta)

        if gen_id > 0:
            logger.info("世代进化: push成功 g%d (%s, %d键, loss=%.4f)",
                        gen_id, name, len(weights), loss)
        return gen_id

    # ── 世代快照 → 加载模型 ──

    def load_trained_generation(
        self,
        gen_id: int,
        target_arch: Dict[str, Any],
        device: str = 'cpu',
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """从世代栈重建并加载某个世代的权重

        Args:
            gen_id: 世代ID（push_trained_generation返回值）
            target_arch: 目标架构（与push时的模型架构一致）
            device: 设备
            verbose: 是否打印信息

        Returns:
            {"model": 模型实例, "gen_id": 世代ID, "stats": 加载统计}
        """
        try:
            from common.L2_0_tools.modeling.weights.training_generation import (
                TrainingGenerationStack,
            )
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"TrainingGenerationStack不可用: {e}")

        stack = TrainingGenerationStack()
        if not stack.ok:
            raise RuntimeError(f"世代栈未激活: {stack.failed_reason}")

        # 重建世代全量权重
        full_weights = stack.reconstruct_weights(gen_id)
        if not full_weights:
            raise RuntimeError(f"世代g{gen_id}重建失败（无权重）")

        # 过滤出语言模型权重（去掉 language. 前缀）
        lang_weights: Dict[str, Any] = {}
        for k, v in full_weights.items():
            if k.startswith(_LANG_PREFIX):
                lang_weights[k[len(_LANG_PREFIX):]] = v

        if not lang_weights:
            # 兼容：可能是旧格式无前缀
            lang_weights = dict(full_weights)

        if verbose:
            print(f"\n[世代进化] 加载训练世代 g{gen_id}")
            print(f"  重建权重: {len(full_weights)}键, 语言模型: {len(lang_weights)}键")
            print(f"  目标架构: d_model={target_arch['d_model']} "
                  f"layers={target_arch['n_layers']}")

        # 创建目标模型
        from common.L4_0_engines.language.four_head_model import (
            FourHeadLanguageModel,
        )
        model = FourHeadLanguageModel(
            vocab_size=target_arch['vocab_size'],
            d_model=target_arch['d_model'],
            n_layers=target_arch['n_layers'],
            n_heads=target_arch['n_heads'],
            num_kv_heads=target_arch['num_kv_heads'],
            d_ff=target_arch['d_ff'],
            max_seq_len=target_arch.get('max_seq_len', 32768),
            dropout=0.0,
            num_loops=target_arch.get('num_loops', 4),
            adaptive_loops=False,
            max_loops=target_arch.get('max_loops', 8),
            head_dim=target_arch.get('head_dim'),
        ).to(device)

        # 加载世代权重
        result = model.load_state_dict(lang_weights, strict=False)
        model.eval()

        if verbose:
            print(f"  加载: 匹配{len(result.missing_keys) and '部分' or '全部'}, "
                  f"缺失={len(result.missing_keys)}")
            print(f"  参数: {sum(p.numel() for p in model.parameters()):,}")

        return {
            "model": model,
            "gen_id": gen_id,
            "stats": {
                "reconstructed_keys": len(full_weights),
                "language_keys": len(lang_weights),
                "missing_keys": len(result.missing_keys),
                "mode": "trained_generation",
            },
        }

    # ── 进化闭环：训练→push→加载（一步完成） ──

    def evolve_generation(
        self,
        model: Any,
        train_step_fn: Any,
        gen_name: str,
        num_steps: int = 10,
        target_arch: Optional[Dict[str, Any]] = None,
        device: str = 'cpu',
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """进化一步：训练N步 → push世代 → 加载新世代模型

        Args:
            model: 当前模型（融合基底或上一世代）
            train_step_fn: 单步训练函数，签名 fn(model, step) -> loss
            gen_name: 新世代名称
            num_steps: 训练步数
            target_arch: 目标架构（None时从model推断）
            device: 设备
            verbose: 是否打印

        Returns:
            {"model": 新世代模型, "gen_id": 世代ID, "final_loss": 最终loss}
        """
        if verbose:
            print(f"\n[世代进化] 开始进化: {gen_name} ({num_steps}步)")

        # 1. 训练
        model.train()
        final_loss = 0.0
        for step in range(1, num_steps + 1):
            loss = train_step_fn(model, step)
            final_loss = float(loss) if loss is not None else 0.0
            if verbose and step % max(1, num_steps // 5) == 0:
                print(f"  训练 step {step}/{num_steps}: loss={final_loss:.4f}")

        # 2. push 世代
        gen_id = self.push_trained_generation(
            model=model, name=gen_name, loss=final_loss,
            metadata={"train_steps": num_steps, "evolution": True})

        if gen_id == 0:
            logger.warning("世代进化: push失败，返回原模型")
            return {"model": model, "gen_id": 0, "final_loss": final_loss}

        # 3. 推断目标架构
        if target_arch is None:
            target_arch = {
                'vocab_size': getattr(model, 'vocab_size', 151936),
                'd_model': getattr(model, 'd_model', 1024),
                'n_layers': getattr(model, 'n_layers', 28),
                'n_heads': getattr(model, 'n_heads', 16),
                'num_kv_heads': getattr(model, 'num_kv_heads', 8),
                'd_ff': getattr(model, 'd_ff', 3072),
                'max_seq_len': getattr(model, 'max_seq_len', 32768),
                'head_dim': getattr(model, 'head_dim', 128),
                'num_loops': getattr(model, 'num_loops', 4),
            }

        # 4. 加载新世代
        result = self.load_trained_generation(
            gen_id=gen_id, target_arch=target_arch,
            device=device, verbose=verbose)

        if verbose:
            print(f"  进化完成: g{gen_id} → 新模型已加载")

        return {
            "model": result["model"],
            "gen_id": gen_id,
            "final_loss": final_loss,
        }

    # ── 世代栈状态查询 ──

    def evolution_status(self) -> Dict[str, Any]:
        """查询世代进化栈状态"""
        try:
            from common.L2_0_tools.modeling.weights.training_generation import (
                TrainingGenerationStack,
            )
            stack = TrainingGenerationStack()
            return {
                "ok": stack.ok,
                "generation_count": stack.generation_count(),
                "disk_generation_count": stack.disk_generation_count(),
                "max_generations": stack.max_generations,
                "storage_mode": stack.storage_mode,
                "save_dir": stack.save_dir,
                "gradient_norm": stack.gradient_norm(),
                "failed_reason": stack.failed_reason,
            }
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)}


__all__ = ["GenerationEvolutionMixin"]
