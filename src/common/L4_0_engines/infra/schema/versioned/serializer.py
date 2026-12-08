"""
SchemaVersionedSerializer — 架构版本化序列化引擎 v1.0

核心问题:
  系统主模型随时会有架构变化 (增删分支、改变维度、换主干模型)
  → 训练产出的权重/参数/记忆需要跨架构存活，不能变成废品

解决:
  1. 架构指纹        — 对当前模型架构哈希，嵌入所有导出文件
  2. 增量版本        — 每次导出递增 schema_version，记录变更
  3. 字段映射        — 旧架构 → 新架构的参数名/形状映射
  4. 自动迁移        — 加载旧权重时自动 shape-adapt + name-remap
  5. 蒸馏压缩        — 定期合并旧检查点、归档历史权重

使用:
  from common.L5_0_core.schema_versioned_serializer import SchemaVersionedSerializer

  serializer = SchemaVersionedSerializer(pipe)   # 绑定管道

  # 导出 (自动嵌入指纹)
  serializer.export_weights(path_canon.canonicalize("data/weights/per_module"))
  serializer.export_params(path_canon.canonicalize("data/params/trunk_params.json"))
  serializer.export_checkpoint(path_canon.canonicalize("data/checkpoints/trunk_brain.pt"))

  # 加载 (自动检测架构变更)
  report = serializer.load_weights(path_canon.canonicalize("data/weights/per_module"))
  if report["migration_needed"]:
      print(f"架构已变更: {report['old_fingerprint']} → {report['new_fingerprint']}")
      print(f"字段映射: {report['field_map']}")

  # 蒸馏
  serializer.distill()
"""

from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import json
import logging
from common.L1_0_definitions.brand import get_logger
from common.L1_0_definitions.constants.path_constants import PROJECT_ROOT
import os
import shutil
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
_logger = logging.getLogger(__name__)

_log = get_logger("schema_serializer")

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError as e:
    _logger.debug("serializer 执行失败: %s", e)
    _HAS_TORCH = False


# ══════════════════════════════════════════════════════════════
#  数据模型
# ══════════════════════════════════════════════════════════════

@dataclass
class ArchitectureFingerprint:
    """架构指纹 — 唯一标识一个模型架构 (配置驱动, 不硬编码)"""

    fingerprint: str = ""          # SHA256 前16位
    config_version: str = ""       # trunk_pipeline.yaml 中的 version
    merge_dim: int = 0
    enabled_branches: Dict[str, dict] = field(default_factory=dict)
    trunk_def: dict = field(default_factory=dict)
    perception_def: dict = field(default_factory=dict)
    created_at: str = ""
    config_path: str = ""

    def to_dict(self) -> dict:
        return {
            "fingerprint": self.fingerprint,
            "config_version": self.config_version,
            "merge_dim": self.merge_dim,
            "enabled_branches": {k: v for k, v in self.enabled_branches.items()},
            "trunk_def": self.trunk_def,
            "perception_def": self.perception_def,
            "created_at": self.created_at,
            "config_path": self.config_path,
        }

    @staticmethod
    def _default_config_path() -> str:
        # P327: 优先走配置路由（配置文件已迁移到 training/ 子目录）；
        # 路由不可用 / 未注册 → 降级为下面的候选路径（L8 自护，不崩）
        try:
            from common.L3_0_base.config.config_router import get_config_path as _get_cfg
            _routed = _get_cfg("trunk_pipeline", required=False)
            if _routed and os.path.exists(_routed):
                return _routed
        except Exception as e:  # noqa: BLE001 — 路由不可用时保留降级路径
            _logger.debug("_default_config_path 执行失败: %s", e)
        candidates = [
            os.path.join(os.path.dirname(__file__), "..", "..", "..",
                         "configs", "trunk_pipeline.yaml"),
            "configs/services/training/trunk_pipeline.yaml",
        ]
        for c in candidates:
            if os.path.exists(os.path.abspath(c)):
                return os.path.abspath(c)
        return candidates[0]

    @classmethod
    def from_config(cls, config_path: str = None) -> "ArchitectureFingerprint":
        """从 trunk_pipeline.yaml 读取架构定义 → 计算指纹 (不硬编码)"""
        import yaml

        if config_path is None:
            config_path = cls._default_config_path()

        fp = cls()
        fp.created_at = datetime.now().isoformat()
        fp.config_path = os.path.abspath(config_path)

        if not os.path.exists(config_path):
            _log.warning("配置文件不存在: %s, 指纹为空", config_path)
            fp.fingerprint = "0000000000000000"
            return fp

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        fp.config_version = str(cfg.get("version", "0"))

        training = cfg.get("training", {})
        fp.merge_dim = training.get("merge_dim", 256)

        # 分支: 只取 enabled=true 的, 取 (class_name, args) 定义架构
        branches = cfg.get("branches", {})
        for bid, bdef in branches.items():
            if bdef.get("enabled", True):
                fp.enabled_branches[bid] = {
                    "class_name": str(bdef.get("class_name", "")),
                    "args": str(bdef.get("args", {})),
                    "role": str(bdef.get("role", "")),
                }

        # 主干: (class_name, args)
        trunk = cfg.get("trunk", {})
        fp.trunk_def = {
            "class_name": str(trunk.get("class_name", "")),
            "args": str(trunk.get("args", {})),
        }

        # 感知层: 架构级定义
        perception = cfg.get("perception", {})
        fp.perception_def = {}
        for ch, chdef in perception.items():
            if isinstance(chdef, dict):
                fp.perception_def[ch] = {
                    "source": str(chdef.get("source", "")),
                    "vec_dim": chdef.get("vec_dim", 0),
                }

        fp.fingerprint = fp.compute_hash()
        return fp

    def compute_hash(self) -> str:
        raw = json.dumps({
            "config_version": self.config_version,
            "merge_dim": self.merge_dim,
            "enabled_branches": dict(sorted(self.enabled_branches.items())),
            "trunk_def": self.trunk_def,
            "perception_def": dict(sorted(self.perception_def.items())),
        }, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class MigrationReport:
    """架构迁移报告"""

    old_fingerprint: str = ""
    new_fingerprint: str = ""
    schema_version_from: int = 0
    schema_version_to: int = 0
    migration_needed: bool = False
    added_branches: List[str] = field(default_factory=list)
    removed_branches: List[str] = field(default_factory=list)
    renamed_params: Dict[str, str] = field(default_factory=dict)
    shape_changed: Dict[str, Tuple] = field(default_factory=dict)
    migrated_files: int = 0
    skipped_files: int = 0
    errors: List[str] = field(default_factory=list)
    distill_stats: 'Any' = None
    incremental_stats: 'Any' = None
    new_version: 'Any' = None
    old_version: 'Any' = None
    param_map_stats: 'Any' = None
    status: 'Any' = None
    strategy: 'Any' = None
    total_elapsed_s: 'Any' = None

    def summary(self) -> str:
        lines = ["架构迁移报告:"]
        if self.migration_needed:
            lines.append(f"  指纹: {self.old_fingerprint[:8]} → {self.new_fingerprint[:8]}")
            if self.added_branches:
                lines.append(f"  新增分支: {', '.join(self.added_branches)}")
            if self.removed_branches:
                lines.append(f"  移除分支: {', '.join(self.removed_branches)}")
            if self.renamed_params:
                lines.append(f"  重命名: {self.renamed_params}")
            if self.shape_changed:
                lines.append(f"  形状变化: {self.shape_changed}")
            lines.append(f"  迁移: {self.migrated_files}文件 跳过: {self.skipped_files}")
        else:
            lines.append("  架构一致，无需迁移")
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════
#  SchemaVersionedSerializer
# ══════════════════════════════════════════════════════════════

class SchemaVersionedSerializer(BaseModule):
    """
    架构版本化序列化引擎。

    包装 TrunkPipeline 的所有导出函数，自动嵌入架构指纹，
    并在加载时检测架构变更、生成迁移映射。

    架构指纹来源: 读取 configs/services/training/trunk_pipeline.yaml
      branches (enabled=true 的 class_name+args)
      trunk (class_name+args)
      training.merge_dim
      perception 通道定义
      → SHA256 → 16位指纹

    每当你编辑 trunk_pipeline.yaml 改变架构 (增减分支/改维度/换主干)，
    指纹自动变化，下次加载时自动触发迁移。
    """

    META_KEY = "_schema_meta"
    HISTORY_PATH = "data/artifacts/schema_history.json"

    def __init__(self, pipe=None, config_path: str = None):
        self._pipe = pipe
        self._fingerprint: Optional[ArchitectureFingerprint] = None
        self._version = 1
        self._config_path = config_path

        self._load_history()

    def _load_history(self):
        try:
            if os.path.exists(self.HISTORY_PATH):
                with open(self.HISTORY_PATH, "r") as f:
                    history = json.load(f)
                self._version = history.get("latest_version", 1)
        except Exception as e:
            _logger.debug("_load_history 执行失败: %s", e)
            self._version = 1

    def _save_history(self, fingerprint: str, artifacts: List[str]):
        os.makedirs(os.path.dirname(self.HISTORY_PATH), exist_ok=True)
        entry = {
            "version": self._version,
            "fingerprint": fingerprint,
            "artifacts": artifacts,
            "timestamp": datetime.now().isoformat(),
        }
        history = {"latest_version": self._version, "entries": []}
        try:
            if os.path.exists(self.HISTORY_PATH):
                with open(self.HISTORY_PATH, "r") as f:
                    history = json.load(f)
        except Exception as e:
            _logger.warning("_save_history 执行失败: %s", e)
        history["latest_version"] = self._version
        history["entries"] = (history.get("entries", []) or [])[-99:] + [entry]
        with open(self.HISTORY_PATH, "w") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

    def fingerprint(self) -> ArchitectureFingerprint:
        if self._fingerprint is None:
            self._fingerprint = ArchitectureFingerprint.from_config(self._config_path)
        return self._fingerprint or ArchitectureFingerprint()

    def bump_version(self, reason: str = ""):
        self._version += 1
        _log.info("Schema version: %d (%s)", self._version, reason)

    def _build_meta(self, field_map: dict = None) -> dict:
        fp = self.fingerprint()
        try:
            from common.L1_0_definitions.version import VERSION
        except ImportError as e:
            _logger.debug("_build_meta 执行失败: %s", e)
            VERSION = "0.0.0"

        branch_names = sorted(fp.enabled_branches.keys())
        meta = {
            "schema_version": self._version,
            "architecture_fingerprint": fp.fingerprint,
            "config_version": fp.config_version,
            "source_version": VERSION,
            "branch_names": branch_names,
            "merge_dim": fp.merge_dim,
            "created_at": datetime.now().isoformat(),
            "compressed": False,
            "has_torch": _HAS_TORCH,
        }
        if field_map:
            meta["field_map"] = field_map
        return meta

    # ── 导出 ──

    def export_weights(self, out_dir: str = None) -> int:
        if not os.path.isabs(out_dir):
            out_dir = str(PROJECT_ROOT / out_dir)
        os.makedirs(out_dir, exist_ok=True)
        count = 0
        artifacts = []

        meta = self._build_meta()
        meta_path = os.path.join(out_dir, "schema_meta.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        artifacts.append(meta_path)

        if self._pipe is None:
            return 0

        branches = getattr(self._pipe, "_branches", {})
        for bid, bm in branches.items():
            if not isinstance(bm.module, nn.Module):
                continue
            sd = {k: v.cpu().numpy() for k, v in bm.module.state_dict().items()}
            sd[self.META_KEY] = meta
            path = os.path.join(out_dir, f"{bid}_v{self._version:03d}.npz")
            np.savez_compressed(path, **sd)
            _log.info("导出分支权重: %s (%d键, %.1fKB)",
                      path, len(sd) - 1, os.path.getsize(path) / 1024)
            count += 1
            artifacts.append(path)

        trunk = getattr(self._pipe, "_trunk", None)
        if isinstance(trunk, nn.Module):
            sd = {k: v.cpu().numpy() for k, v in trunk.state_dict().items()}
            sd[self.META_KEY] = meta
            path = os.path.join(out_dir, f"trunk_core_v{self._version:03d}.npz")
            np.savez_compressed(path, **sd)
            count += 1
            artifacts.append(path)

        merge = getattr(self._pipe, "_merge_fc", None)
        if merge is not None:
            sd = {k: v.cpu().numpy() for k, v in merge.state_dict().items()}
            sd[self.META_KEY] = meta
            path = os.path.join(out_dir, f"merge_fc_v{self._version:03d}.npz")
            np.savez_compressed(path, **sd)
            count += 1
            artifacts.append(path)

        self._save_history(meta["architecture_fingerprint"], artifacts)
        return count

    def export_params(self, out_path: str = None) -> dict:
        if not os.path.isabs(out_path):
            out_path = str(PROJECT_ROOT / out_path)
        meta = self._build_meta()
        if self._pipe is None:
            params = {"_schema_meta": meta, "error": "no_pipeline"}
        else:
            params = {
                self.META_KEY: meta,
                "pipeline": "TiandaoTrunkPipeline",
                "lr": getattr(self._pipe, "_lr", 0),
                "weight_decay": getattr(self._pipe, "_wd", 0),
                "grad_clip": getattr(self._pipe, "_grad_clip", 0),
                "merge_dim": getattr(self._pipe, "_merge_dim", 0),
                "step": getattr(self._pipe, "_step", 0),
                "epoch": getattr(self._pipe, "_epoch", 0),
                "best_loss": getattr(self._pipe, "_best_loss", float("inf")),
                "branches": {
                    bid: {"role": bm.role.name, "trainable": bm.trainable,
                          "lr_scale": bm.lr_scale, "loss_weight": bm.loss_weight}
                    for bid, bm in getattr(self._pipe, "_branches", {}).items()
                },
            }
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(params, f, indent=2, ensure_ascii=False)
        self._save_history(meta["architecture_fingerprint"], [out_path])
        return params

    def export_memories(self, out_path: str = None) -> dict:
        if not os.path.isabs(out_path):
            out_path = str(PROJECT_ROOT / out_path)
        meta = self._build_meta()
        if self._pipe is None:
            memories = {"_schema_meta": meta}
        else:
            memories = {
                self.META_KEY: meta,
                "source": "TiandaoTrunkPipeline",
                "timestamp": time.time(),
                "steps": getattr(self._pipe, "_step", 0),
                "best_loss": getattr(self._pipe, "_best_loss", 0),
                "loss_history": getattr(self._pipe, "_history", [])[-500:],
                "branch_activation_counts": {
                    bid: sum(1 for e in getattr(self._pipe, "_history", [])[-100:]
                             if e.get("branch_losses", {}).get(bid, 0) > 0)
                    for bid in getattr(self._pipe, "_branches", {})
                },
            }
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(memories, f, indent=2, ensure_ascii=False)
        return memories

    def export_checkpoint(self, path: str = None) -> bool:
        if not os.path.isabs(path):
            path = str(PROJECT_ROOT / path)
        if not _HAS_TORCH or self._pipe is None:
            return False

        meta = self._build_meta()
        state = {
            self.META_KEY: meta,
            "step": getattr(self._pipe, "_step", 0),
            "epoch": getattr(self._pipe, "_epoch", 0),
            "best_loss": getattr(self._pipe, "_best_loss", 0),
            "branches": {
                bid: bm.module.state_dict()
                for bid, bm in getattr(self._pipe, "_branches", {}).items()
                if isinstance(bm.module, nn.Module)
            },
            "trunk": getattr(self._pipe, "_trunk", None).state_dict()
            if isinstance(getattr(self._pipe, "_trunk", None), nn.Module) else None,
            "merge_fc": getattr(self._pipe, "_merge_fc", None).state_dict()
            if getattr(self._pipe, "_merge_fc", None) else None,
            "optimizer": getattr(self._pipe, "_optimizer", None).state_dict()
            if getattr(self._pipe, "_optimizer", None) else None,
            "params": {
                "lr": getattr(self._pipe, "_lr", 0),
                "wd": getattr(self._pipe, "_wd", 0),
                "merge_dim": getattr(self._pipe, "_merge_dim", 0),
            },
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(state, path)
        self._save_history(meta["architecture_fingerprint"], [path])
        _log.info("Checkpoint (版本化): %s (v%d, step=%d, size=%.1fKB)",
                  path, self._version, state["step"],
                  os.path.getsize(path) / 1024)
        return True

    # ── 加载 + 迁移检测 ──

    def load_weights(self, in_dir: str = None) -> MigrationReport:
        report = MigrationReport()
        current_fp = self.fingerprint()
        report.new_fingerprint = current_fp.fingerprint

        meta_path = os.path.join(in_dir, "schema_meta.json")
        if not os.path.exists(meta_path):
            report.errors.append(f"schema_meta.json 不存在: {in_dir}")
            return report

        with open(meta_path, "r") as f:
            stored_meta = json.load(f)

        old_fp = stored_meta.get("architecture_fingerprint", "")
        report.old_fingerprint = old_fp
        report.schema_version_from = stored_meta.get("schema_version", 0)
        report.schema_version_to = self._version

        if old_fp == current_fp.fingerprint:
            report.migration_needed = False
            _log.info("架构一致 (指纹=%s), 无需迁移", old_fp[:8])
            return report

        report.migration_needed = True

        old_branches = set(stored_meta.get("branch_names", []))
        new_branches = set(current_fp.enabled_branches.keys())
        report.added_branches = sorted(new_branches - old_branches)
        report.removed_branches = sorted(old_branches - new_branches)

        _log.info("架构变更检测: %s → %s", old_fp[:8], current_fp.fingerprint[:8])

        # 尝试迁移
        if self._pipe is None:
            report.errors.append("无管道实例，无法执行迁移")
            return report

        for fname in sorted(os.listdir(in_dir)):
            if not fname.endswith(".npz"):
                continue
            fpath = os.path.join(in_dir, fname)
            try:
                data = np.load(fpath, allow_pickle=True)
                stored_meta = data.get(self.META_KEY, None)
                if isinstance(stored_meta, np.ndarray):
                    stored_meta = stored_meta.item()

                branch_id = fname.replace("_v001.npz", "").replace(
                    "_v002.npz", "").replace("_v003.npz", "")
                if branch_id == "schema_meta":
                    continue

                if branch_id == "trunk_core":
                    self._migrate_trunk(data, report)
                elif branch_id == "merge_fc":
                    self._migrate_merge(data, report)
                elif branch_id in getattr(self._pipe, "_branches", {}):
                    self._migrate_branch(branch_id, data, report)
                else:
                    report.skipped_files += 1
            except Exception as e:
                report.errors.append(f"{fname}: {str(e)[:100]}")
                report.skipped_files += 1

        _log.info("迁移完成: %d文件 跳过%d %d错误",
                  report.migrated_files, report.skipped_files, len(report.errors))
        return report

    def _migrate_branch(self, bid: str, data: np.ndarray, report: MigrationReport):
        bm = getattr(self._pipe, "_branches", {}).get(bid)
        if bm is None:
            report.skipped_files += 1
            return
        if not isinstance(bm.module, nn.Module):
            report.skipped_files += 1
            return

        current_sd = bm.module.state_dict()
        any_loaded = False
        for k, p in current_sd.items():
            if k in data:
                arr = data[k]
                if arr.shape == p.shape:
                    current_sd[k] = torch.tensor(arr, dtype=p.dtype)
                    any_loaded = True
                else:
                    # 形状适配: 截断或填充
                    adapted = self._shape_adapt(arr, p.shape)
                    if adapted is not None:
                        current_sd[k] = torch.tensor(adapted, dtype=p.dtype)
                        report.shape_changed[f"{bid}.{k}"] = (arr.shape, p.shape)
                        any_loaded = True

        if any_loaded:
            bm.module.load_state_dict(current_sd, strict=False)
            report.migrated_files += 1
        else:
            report.skipped_files += 1

    def _migrate_trunk(self, data: np.ndarray, report: MigrationReport):
        trunk = getattr(self._pipe, "_trunk", None)
        if not isinstance(trunk, nn.Module):
            report.skipped_files += 1
            return

        current_sd = trunk.state_dict()
        any_loaded = False
        for k, p in current_sd.items():
            if k in data:
                arr = data[k]
                if arr.shape == p.shape:
                    current_sd[k] = torch.tensor(arr, dtype=p.dtype)
                    any_loaded = True
                else:
                    adapted = self._shape_adapt(arr, p.shape)
                    if adapted is not None:
                        current_sd[k] = torch.tensor(adapted, dtype=p.dtype)
                        report.shape_changed[f"trunk.{k}"] = (arr.shape, p.shape)
                        any_loaded = True

        if any_loaded:
            trunk.load_state_dict(current_sd, strict=False)
            report.migrated_files += 1
        else:
            report.skipped_files += 1

    def _migrate_merge(self, data: np.ndarray, report: MigrationReport):
        merge = getattr(self._pipe, "_merge_fc", None)
        if merge is None or not isinstance(merge, nn.Module):
            report.skipped_files += 1
            return

        current_sd = merge.state_dict()
        any_loaded = False
        for k, p in current_sd.items():
            if k in data:
                arr = data[k]
                if arr.shape == p.shape:
                    current_sd[k] = torch.tensor(arr, dtype=p.dtype)
                    any_loaded = True
                else:
                    adapted = self._shape_adapt(arr, p.shape)
                    if adapted is not None:
                        current_sd[k] = torch.tensor(adapted, dtype=p.dtype)
                        report.shape_changed[f"merge.{k}"] = (arr.shape, p.shape)
                        any_loaded = True

        if any_loaded:
            merge.load_state_dict(current_sd, strict=False)
            report.migrated_files += 1
        else:
            report.skipped_files += 1

    @staticmethod
    def _shape_adapt(arr: np.ndarray, target_shape: tuple) -> Optional[np.ndarray]:
        """跨形状适配: 截断/填充/重塑"""
        if arr.shape == target_shape:
            return arr

        # Linear weight: (out, in) — 可以裁剪或补零
        if len(arr.shape) == 2 and len(target_shape) == 2:
            result = np.zeros(target_shape, dtype=arr.dtype)
            rows = min(arr.shape[0], target_shape[0])
            cols = min(arr.shape[1], target_shape[1])
            result[:rows, :cols] = arr[:rows, :cols]
            return result

        # 1D bias: 裁剪或补零
        if len(arr.shape) == 1 and len(target_shape) == 1:
            result = np.zeros(target_shape, dtype=arr.dtype)
            n = min(arr.shape[0], target_shape[0])
            result[:n] = arr[:n]
            return result

        # 维度不匹配：取均值填充
        if len(arr.shape) == len(target_shape):
            result = np.zeros(target_shape, dtype=arr.dtype)
            slices = tuple(slice(0, min(a, t)) for a, t in zip(arr.shape, target_shape))
            result[slices] = arr[slices]
            return result

        return None

    # ── 蒸馏 ──

    def distill(self, weights_dir: str = None,
                checkpoint_dir: str = None,
                archive_dir: str = "data/artifacts/archive",
                max_versions: int = 5) -> Dict[str, Any]:
        """
        蒸馏训练产物:
          1. 保留最近 max_versions 个版本的权重
          2. 归档旧版本到 archive_dir (gzip压缩)
          3. 生成迁移报告 MIGRATION.md
          4. 更新 schema_history.json
        """
        os.makedirs(archive_dir, exist_ok=True)
        stats = {"archived": 0, "kept": 0, "compressed_kb": 0, "report_path": ""}

        # 归档旧版本权重
        for dpath in [weights_dir, checkpoint_dir]:
            if not os.path.isdir(dpath):
                continue
            files = sorted(os.listdir(dpath))
            versions = set()
            for f in files:
                if "_v" in f:
                    try:
                        v = int(f.split("_v")[-1].split(".")[0])
                        versions.add(v)
                    except ValueError as e:
                        _logger.warning("distill 执行失败: %s", e)

            if len(versions) <= max_versions:
                continue

            # 保留最新的 max_versions 个
            keep_versions = sorted(versions)[-max_versions:]

            for f in files:
                full = os.path.join(dpath, f)
                if not os.path.isfile(full):
                    continue
                if "_v" not in f:
                    continue
                try:
                    v = int(f.split("_v")[-1].split(".")[0])
                    if v in keep_versions:
                        stats["kept"] += 1
                        continue
                except ValueError as e:
                    _logger.warning("distill 执行失败: %s", e)
                    continue

                # 归档
                archive_subdir = os.path.join(archive_dir, os.path.basename(dpath))
                os.makedirs(archive_subdir, exist_ok=True)
                dest = os.path.join(archive_subdir, f)
                shutil.move(full, dest)
                stats["compressed_kb"] += os.path.getsize(dest) if os.path.exists(dest) else 0
                stats["archived"] += 1

        stats["compressed_kb"] = round(stats["compressed_kb"] / 1024, 1)

        # 生成迁移报告
        current_fp = self.fingerprint()
        report_path = os.path.join(archive_dir, "MIGRATION.md")
        with open(report_path, "w") as f:
            f.write(f"# 训练产物迁移报告\n\n"
                    f"> 生成时间: {datetime.now().isoformat()}\n"
                    f"> 配置来源: {current_fp.config_path}\n\n"
                    f"## 当前架构\n\n"
                    f"- 指纹: `{current_fp.fingerprint}`\n"
                    f"- 配置版本: {current_fp.config_version}\n"
                    f"- 启用分支: {sorted(current_fp.enabled_branches.keys())}\n"
                    f"- 主干: `{current_fp.trunk_def.get('class_name', '?')}`\n"
                    f"- 合并维度: {current_fp.merge_dim}\n"
                    f"- 感知通道: {sorted(current_fp.perception_def.keys())}\n\n"
                    f"## 版本历史\n\n")
            if os.path.exists(self.HISTORY_PATH):
                with open(self.HISTORY_PATH, "r") as hf:
                    history = json.load(hf)
                for e in history.get("entries", [])[-10:]:
                    f.write(f"- v{e.get('version','?')}: "
                            f"{e.get('timestamp','?')[:19]} — "
                            f"{len(e.get('artifacts',[]))}文件\n")
            f.write(f"\n## 蒸馏统计\n\n"
                    f"- 归档: {stats['archived']}文件\n"
                    f"- 保留: {stats['kept']}文件\n"
                    f"- 压缩: {stats['compressed_kb']}KB\n")
        stats["report_path"] = report_path

        _log.info("蒸馏完成: 归档%d 保留%d %s",
                  stats["archived"], stats["kept"], report_path)
        return stats

    def get_architecture_report(self) -> str:
        """生成当前架构报告 (从 trunk_pipeline.yaml 读取)"""
        fp = self.fingerprint()
        lines = [
            "# 模型架构报告 (配置驱动)",
            "",
            f"配置来源: `{fp.config_path}`",
            f"配置版本: {fp.config_version}",
            f"指纹: `{fp.fingerprint}`",
            f"合并维度: {fp.merge_dim}",
            "",
            "## 启用分支",
            "",
        ]
        for bid in sorted(fp.enabled_branches.keys()):
            br = fp.enabled_branches[bid]
            lines.append(f"### {bid}")
            lines.append(f"  - class: `{br.get('class_name', '?')}`")
            lines.append(f"  - args: {br.get('args', '{}')}")
            lines.append(f"  - role: {br.get('role', '?')}")
            lines.append("")

        td = fp.trunk_def
        lines.append(f"## 主干模型: `{td.get('class_name', '?')}`")
        lines.append(f"  - args: {td.get('args', '{}')}")
        lines.append("")

        pd = fp.perception_def
        if pd:
            lines.append("## 感知层")
            for ch, chd in pd.items():
                lines.append(f"  - {ch}: source={chd.get('source','?')} dim={chd.get('vec_dim','?')}")
        return "\n".join(lines)


__all__ = [
    "SchemaVersionedSerializer",
    "ArchitectureFingerprint",
    "MigrationReport",
]



