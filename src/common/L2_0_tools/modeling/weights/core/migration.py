# -*- coding: utf-8 -*-
"""WeightMigrationToolchain — 权重迁移工具链

核心架构升级时，旧权重不能直接加载到新核心。
三种迁移策略 (按推荐顺序):

  1. 参数映射 (Param Map)        — 新旧参数有对应 → 直接复制 (最快)
  2. 知识蒸馏 (Knowledge Distill) — 旧核心当教师 → 训练新核心 (最稳)
  3. 增量训练 (Incremental)      — 用历史经验池继续训练新核心 (最全)

流程:
  core v1 权重
    ├─ 策略1: param_mapping.json → 直接复制兼容部分 + 随机初始化缺失
    ├─ 策略2: old_core.predict() → 蒸馏数据 → new_core.train()
    └─ 策略3: 历史经验池 → new_core.continue_training()

集成:
  - core_versioning.py:   检测核心版本变更
  - core_weight_store.py: migrate_core_weights() 触发
  - weight_refinery.py:   精炼后自动检查是否需要迁移
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("WeightMigration")


# =============================================================================
# 策略1: 参数映射
# =============================================================================

def load_param_mapping(mapping_file: str,
                        project_root: str = ".") -> Dict[str, str]:
    """加载参数映射表

    mapping.json 格式:
      {
         "old_param_name": "new_param_name",
         "old_core.encoder.weight": "new_core.encoder.w",
         "_comment": "key=旧参数名, value=新参数名, 缺失的不复制"
      }
    """
    mpath = Path(project_root) / mapping_file
    if not mpath.exists():
        return {}

    try:
        with open(mpath, "r", encoding="utf-8") as f:
            mapping = json.load(f)

        clean = {}
        for k, v in mapping.items():
            if k.startswith("_"):
                continue
            clean[k] = v
        return clean
    except Exception as e:
        logger.warning("参数映射加载失败: %s", str(e)[:80])
        return {}


def migrate_by_param_map(
    old_weights: Dict[str, np.ndarray],
    new_param_names: List[str],
    mapping: Dict[str, str] = None,
    random_init_seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], dict]:
    """参数映射迁移: 复制兼容参数, 随机初始化缺失参数"""
    rng = np.random.RandomState(random_init_seed)

    # 建立反向索引: new_param → old_param
    reverse_map: Dict[str, List[str]] = {}
    if mapping:
        for old_key, new_key in mapping.items():
            reverse_map.setdefault(new_key, []).append(old_key)

    migrated: Dict[str, np.ndarray] = {}
    stats = {"copied": 0, "random_init": 0, "total": len(new_param_names)}

    for new_name in new_param_names:
        candidates = reverse_map.get(new_name, [new_name])

        found = False
        for cand in candidates:
            if cand in old_weights:
                migratd_val = old_weights[cand].copy()
                if hasattr(migratd_val, 'astype'):
                    migratd_val = migratd_val.astype(migratd_val.dtype)
                migrated[new_name] = migratd_val
                stats["copied"] += 1
                found = True
                break

        if not found:
            # 用旧权重统计信息初始化
            if old_weights:
                sample = list(old_weights.values())[0]
                std = float(np.std(sample)) if sample.size > 0 else 0.01
                shape = (1, 256)  # 默认 shape
                migrated[new_name] = rng.randn(
                    *shape).astype(np.float32) * std * 0.1
            else:
                migrated[new_name] = rng.randn(1, 256).astype(np.float32) * 0.01
            stats["random_init"] += 1

    logger.info("参数映射迁移完成: 复制 %d, 随机初始化 %d",
                 stats["copied"], stats["random_init"])
    return migrated, stats


# =============================================================================
# 策略2: 知识蒸馏 (教师-学生模式)
# =============================================================================

@dataclass
class DistillConfig:
    temperature: float = 4.0
    alpha: float = 0.7
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001

    def to_dict(self) -> dict:
        return {
            "temperature": self.temperature,
            "alpha": self.alpha,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
        }


def distill_weights(
    old_weights: Dict[str, np.ndarray],
    model_builder: callable = None,
    train_step_fn: callable = None,
    config: DistillConfig = None,
) -> Tuple[Dict[str, np.ndarray], dict]:
    """知识蒸馏: 旧核心(教师) → 新核心(学生)

    Args:
      old_weights:  教师权重 (旧核心版本)
      model_builder:  callable() → 返回新的 (学生) 模型对象
      train_step_fn:  callable(student, teacher_weights, epoch, config) → loss
      config:        蒸馏配置

    Returns:
      (学生权重, 蒸馏报告)
    """
    config = config or DistillConfig()

    if model_builder is None or train_step_fn is None:
        logger.warning("蒸馏跳过: model_builder/train_step_fn 未提供 → "
                        "回退到参数映射")
        return old_weights, {
            "status": "fallback_param_map",
            "reason": "蒸馏函数未实现",
        }

    t0 = time.time()
    student = model_builder()
    losses = []

    for epoch in range(config.epochs):
        loss = train_step_fn(student, old_weights, epoch, config)
        losses.append(float(loss) if hasattr(loss, '__float__') else loss)

        if epoch % 20 == 0:
            logger.debug("蒸馏 epoch %d/%d loss=%.4f",
                          epoch, config.epochs, losses[-1])

    elapsed = time.time() - t0

    try:
        new_weights = student.get_weights() if hasattr(
            student, 'get_weights') else old_weights
    except Exception:
        new_weights = old_weights

    logger.info("知识蒸馏完成: %d epochs loss=%.4f → %.4f, %.1fs",
                 config.epochs, losses[0], losses[-1], elapsed)

    return new_weights, {
        "status": "ok",
        "epochs": config.epochs,
        "temperature": config.temperature,
        "loss_initial": round(losses[0], 4),
        "loss_final": round(losses[-1], 4),
        "elapsed_s": round(elapsed, 2),
    }


# =============================================================================
# 策略3: 增量训练 (用历史经验池)
# =============================================================================

def incremental_train_weights(
    new_weights: Dict[str, np.ndarray],
    experience_pool_fn: callable = None,
    update_fn: callable = None,
    config: dict = None,
) -> Tuple[Dict[str, np.ndarray], dict]:
    """增量训练: 用历史经验池继续训练新核心

    Args:
      new_weights:       新核心的初始权重 (经参数映射或蒸馏后)
      experience_pool_fn: callable() → 返回经验回放缓冲区
      update_fn:          callable(weights, batch) → 更新后的权重 + loss
      config:            {epochs: 50, batch_size: 64, lr: 0.0001}
    """
    config = config or {}

    if experience_pool_fn is None or update_fn is None:
        return new_weights, {
            "status": "skip",
            "reason": "经验池/更新函数未提供",
        }

    try:
        pool = experience_pool_fn()
    except Exception as e:
        return new_weights, {
            "status": "error",
            "reason": "经验池加载失败: %s" % str(e)[:60],
        }

    epochs = config.get("epochs", 50)
    losses = []

    for epoch in range(epochs):
        try:
            batch = pool.sample(config.get("batch_size", 64))
            new_weights, loss = update_fn(new_weights, batch)
            losses.append(float(loss) if hasattr(loss, '__float__') else loss)
        except Exception:
            break

    logger.info("增量训练完成: %d epochs, 最终loss=%.4f",
                 len(losses), losses[-1] if losses else 0)

    return new_weights, {
        "status": "ok",
        "epochs_completed": len(losses),
        "loss_final": round(losses[-1], 4) if losses else None,
    }


# =============================================================================
# 综合迁移: 按优先级依次尝试
# =============================================================================

from common.L4_0_engines.infra.schema.versioned.serializer import MigrationReport


def _resolve_mapping_file(mapping_file: Optional[str] = None) -> Optional[str]:
    """P327: 参数映射表路径优先走智能配置路由；显式传入时尊重调用方，否则路由优先、再降级（L8 不崩）"""
    if mapping_file:
        return mapping_file
    try:
        from common.L3_0_base.config.config_router import get_config_path
        routed = get_config_path("param_mapping", required=False)
        if routed:
            return routed
    except Exception as e:
        logger.warning("_resolve_mapping_file 操作失败: %s", e)
    return mapping_file or "configs/param_mapping.json"


def run_full_migration(
    old_weights: Dict[str, np.ndarray],
    new_param_names: List[str],
    old_version: str = "1.0.0",
    new_version: str = "2.0.0",
    mapping_file: Optional[str] = None,
    project_root: str = ".",
    model_builder: callable = None,
    train_step_fn: callable = None,
    experience_pool_fn: callable = None,
    update_fn: callable = None,
) -> MigrationReport:
    t0 = time.time()
    mapping_file = _resolve_mapping_file(mapping_file)

    # ── 策略1: 参数映射 ──
    mapping = load_param_mapping(mapping_file, project_root)
    weights, pstats = migrate_by_param_map(
        old_weights, new_param_names, mapping)
    strategy = "param_map"

    # ── 策略2: 蒸馏 (如果提供了蒸馏函数且参数映射不完整) ──
    distill_stats = {}
    if model_builder is not None and train_step_fn is not None \
            and pstats["random_init"] > pstats["total"] * 0.3:
        weights, distill_stats = distill_weights(
            weights, model_builder, train_step_fn)
        strategy = "param_map+distill"

    # ── 策略3: 增量训练 (如果提供了经验池) ──
    incr_stats = {}
    if experience_pool_fn is not None and update_fn is not None:
        weights, incr_stats = incremental_train_weights(
            weights, experience_pool_fn, update_fn)
        strategy += "+incremental"

    elapsed = time.time() - t0

    report = MigrationReport(
        status="ok",
        strategy=strategy,
        old_version=old_version,
        new_version=new_version,
        param_map_stats=pstats,
        distill_stats=distill_stats,
        incremental_stats=incr_stats,
        total_elapsed_s=round(elapsed, 2),
    )
    logger.info("权重迁移完成: %s (%.1fs)", strategy, elapsed)
    return report


# =============================================================================
# CLI
# =============================================================================

def _cli():
    import argparse
    p = argparse.ArgumentParser(description="权重迁移 — 核心版本升级工具")
    p.add_argument("--from", dest="from_ver", default="1.0.0")
    p.add_argument("--to", dest="to_ver", default="2.0.0")
    p.add_argument("--mapping", default=None)
    p.add_argument("--root", default=".")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    mapping = load_param_mapping(_resolve_mapping_file(args.mapping), args.root)
    if args.dry_run:
        print(json.dumps({
            "from": args.from_ver,
            "to": args.to_ver,
            "mapping_entries": len(mapping),
            "preview": dict(list(mapping.items())[:10]),
        }, indent=2))
    else:
        print("参数映射加载: %d 条目" % len(mapping))
        for old, new in list(mapping.items())[:10]:
            if not old.startswith("_"):
                print("  %s → %s" % (old, new))


if __name__ == "__main__":
    _cli()


__all__ = [
    "load_param_mapping",
    "migrate_by_param_map",
    "distill_weights",
    "incremental_train_weights",
    "run_full_migration",
    "MigrationReport",
    "DistillConfig",
]
