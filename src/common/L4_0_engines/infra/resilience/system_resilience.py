# -*- coding: utf-8 -*-
"""
系统韧性桥接层 - 串联已有8个防御组件为统一自愈系统

复用已有的（不重复实现）:
  - ProductionManager._backup_current()  → 权重备份
  - ParameterManager.rollback()          → 参数版本回滚
  - HotReloadManager                     → 文件热加载+变更回滚
  - ModelIntegrityVerifier               → 模型SHA-256完整性校验
  - DataManager.validate_data_integrity() → 数据哈希验证
  - WeightManager                        → 权重CRUD（启用未使用的checksum）
  - HotReloadBridge                      → 热加载连接器
  - LoadableModule                       → 参数/权重/数据分离接口

本文件只做一件事: 连接 → 验证 → 降级 → 恢复
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Callable

from common.L1_0_definitions.constants.path_constants import WEIGHTS_DIR, DATA_DIR
from common.L2_0_tools.plugins.packages.weight import WeightMetadata
import logging
_logger = logging.getLogger(__name__)


def _resolve_weights_root() -> str:
    try:
        from common.L2_0_tools.modeling.weights.weight_registry import WeightRegistry
        wr = WeightRegistry()
        wr.load()
        root = wr._config.get("global", {}).get("weights_root", str(WEIGHTS_DIR))
        return wr._expand_path(root)
    except Exception as e:
        _logger.warning("_resolve_weights_root 执行失败: %s", e)
        return str(WEIGHTS_DIR)


class IntegrityGuard(BaseModule):
    """完整性守护——统一校验所有关键文件，启用已有checksum机制"""

    def __init__(self):
        self._manifest: Dict[str, str] = {}
        self._manifest_path = DATA_ROOT / "integrity_manifest.json"

    def register(self, file_path: str, tag: str = "") -> str:
        """注册文件并返回SHA-256哈希"""
        path = Path(file_path)
        if not path.exists():
            return ""
        sha = self._hash_file(path)
        self._manifest[file_path] = sha
        return sha

    def register_dir(self, directory: str, pattern: str = "*.npy") -> int:
        """注册目录下所有匹配文件"""
        count = 0
        for f in Path(directory).glob(pattern):
            if f.is_file():
                self.register(str(f))
                count += 1
        return count

    def verify(self, file_path: str) -> Tuple[bool, str]:
        """验证单个文件完整性"""
        path = Path(file_path)
        if not path.exists():
            return False, "missing"
        current = self._hash_file(path)
        saved = self._manifest.get(file_path, "")
        if not saved:
            return True, "unregistered"
        if current != saved:
            return False, "mismatch"
        return True, "ok"

    def verify_all(self) -> Dict[str, List[str]]:
        """验证所有已注册文件，返回 {status: [file_list]}"""
        result: Dict[str, List[str]] = {"ok": [], "missing": [], "mismatch": []}
        for file_path in self._manifest:
            ok, status = self.verify(file_path)
            result[status].append(file_path)
        return result

    @staticmethod
    def _hash_file(path: Path) -> str:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    def save_manifest(self):
        self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._manifest_path, "w", encoding="utf-8") as f:
            json.dump(self._manifest, f, indent=2)

    def load_manifest(self):
        if self._manifest_path.exists():
            with open(self._manifest_path, "r", encoding="utf-8") as f:
                self._manifest = json.load(f)

    def update_hash(self, file_path: str):
        """文件更新后刷新哈希"""
        path = Path(file_path)
        if path.exists():
            self._manifest[file_path] = self._hash_file(path)
            self.save_manifest()


class Snapshooter(BaseModule):
    """快照管理器——关键操作前自动保存完整状态"""

    def __init__(self, backup_root: str = "backups"):
        self.backup_root = Path(backup_root)
        self.backup_root.mkdir(parents=True, exist_ok=True)
        self.max_snapshots = 20

    def snapshot(self, tag: str = "") -> str:
        """创建完整快照，返回快照路径"""
        ts = time.strftime("%Y%m%d_%H%M%S")
        name = f"{tag}_{ts}" if tag else ts
        snapshot_dir = self.backup_root / name
        snapshot_dir.mkdir(parents=True, exist_ok=True)

        dirs_to_backup = [
            (_resolve_weights_root(), "weights"),
            (str(DATA_ROOT), "data_files"),
        ]
        for src, dst_name in dirs_to_backup:
            src_path = Path(src)
            if src_path.exists():
                dst_path = snapshot_dir / dst_name
                dst_path.mkdir(exist_ok=True)
                for f in src_path.glob("*"):
                    if f.is_file():
                        shutil.copy2(f, dst_path / f.name)

        self._cleanup()
        return str(snapshot_dir)

    def restore(self, snapshot_dir: str, target_dirs: Optional[List[str]] = None) -> int:
        """从快照恢复，返回恢复的文件数"""
        src = Path(snapshot_dir)
        if not src.exists():
            return 0

        if target_dirs is None:
            target_dirs = [_resolve_weights_root(), str(DATA_ROOT)]

        restored = 0
        for subdir_name, target in [("weights", target_dirs[0]), ("data_files", target_dirs[-1])]:
            sub_src = src / subdir_name
            if not sub_src.exists():
                continue
            sub_dst = Path(target)
            sub_dst.mkdir(parents=True, exist_ok=True)
            for f in sub_src.glob("*"):
                if f.is_file():
                    shutil.copy2(f, sub_dst / f.name)
                    restored += 1
        return restored

    def list_snapshots(self) -> List[str]:
        return sorted(
            [str(d) for d in self.backup_root.iterdir() if d.is_dir()],
            reverse=True
        )

    def _cleanup(self):
        snapshots = sorted(
            [d for d in self.backup_root.iterdir() if d.is_dir()],
            key=lambda d: d.stat().st_mtime
        )
        while len(snapshots) > self.max_snapshots:
            shutil.rmtree(snapshots.pop(0))


class DegradationController(BaseModule):
    """降级控制器——组件损坏时自动切换运行模式"""

    MODE_FULL = "full"
    MODE_DEGRADED = "degraded"
    MODE_EMERGENCY = "emergency"
    MODE_SAFE = "safe"

    def __init__(self):
        self.mode = self.MODE_FULL
        self.damaged_components: List[str] = []
        self._mode_handlers: Dict[str, Callable] = {}

    def assess(self, integrity_report: Dict[str, List[str]]) -> str:
        """根据完整性报告评估应进入的模式"""
        missing = integrity_report.get("missing", [])
        mismatch = integrity_report.get("mismatch", [])
        all_damaged = missing + mismatch

        has_weight_damage = any("weights" in f for f in all_damaged)
        has_knowledge_damage = any("concepts" in f or "knowledge" in f for f in all_damaged)
        has_source_damage = any(".py" in f for f in all_damaged)

        self.damaged_components = all_damaged

        if has_source_damage:
            self.mode = self.MODE_SAFE
        elif has_weight_damage and has_knowledge_damage:
            self.mode = self.MODE_EMERGENCY
        elif has_weight_damage or has_knowledge_damage:
            self.mode = self.MODE_DEGRADED
        else:
            self.mode = self.MODE_FULL

        return self.mode

    def register_handler(self, mode: str, handler: Callable):
        self._mode_handlers[mode] = handler

    def execute(self) -> Any:
        handler = self._mode_handlers.get(self.mode)
        if handler:
            return handler(self.mode, self.damaged_components)
        return None

    def get_capabilities(self) -> Dict[str, bool]:
        return {
            "learning_enabled": self.mode in (self.MODE_FULL, self.MODE_DEGRADED),
            "inference_enabled": self.mode != self.MODE_SAFE,
            "knowledge_available": self.mode in (self.MODE_FULL,),
            "experience_replay": self.mode in (self.MODE_FULL, self.MODE_DEGRADED),
            "weight_update": self.mode == self.MODE_FULL,
            "readonly": self.mode == self.MODE_SAFE,
        }


class SystemResilience(BaseModule):
    """系统韧性——串联完整性验证→降级评估→自动恢复的一站式入口

    不创建新机制，只串联已有的:
      IntegrityGuard     → 统一校验所有关键文件
      Snapshooter        → 关键操作前自动快照
      DegradationController → 组件损坏时自动降级
      + 已有的 ProductionManager / ParameterManager / HotReloadManager
    """

    def __init__(self, backup_root: str = "backups",
                 weights_dir: str = None,
                 data_dir: str = None):
        self.guard = IntegrityGuard()
        self.snapshooter = Snapshooter(backup_root)
        self.controller = DegradationController()

        self.weights_dir = weights_dir or _resolve_weights_root()
        self.data_dir = data_dir or str(DATA_ROOT)

        self._boot_snapshot_done = False

    def bootstrap(self):
        """系统启动时: 注册关键文件→加载清单→完整性校验→按需恢复"""
        self.guard.load_manifest()

        if Path(self.weights_dir).exists():
            self.guard.register_dir(self.weights_dir, "*.npy")
        else:
            pass

        json_files = list(Path(self.data_dir).glob("*.json"))
        for f in json_files:
            self.guard.register(str(f))

        report = self.guard.verify_all()
        mode = self.controller.assess(report)

        if report["missing"] or report["mismatch"]:
            self._attempt_recovery(report)

        self.guard.save_manifest()

        if not self._boot_snapshot_done:
            self.snapshooter.snapshot("boot")
            self._boot_snapshot_done = True

        return {
            "mode": mode,
            "integrity": {k: len(v) for k, v in report.items()},
            "damaged": self.controller.damaged_components,
            "capabilities": self.controller.get_capabilities(),
        }

    def pre_op_snapshot(self, tag: str):
        """关键操作前创建快照"""
        self.snapshooter.snapshot(tag)

    def _attempt_recovery(self, report: Dict[str, List[str]]) -> int:
        """自动恢复: 从最新快照恢复损坏文件"""
        damaged = report.get("missing", []) + report.get("mismatch", [])
        if not damaged:
            return 0

        snapshots = self.snapshooter.list_snapshots()
        if not snapshots:
            return 0

        latest = snapshots[0]
        restored = self.snapshooter.restore(latest)

        for fp in damaged:
            if Path(fp).exists():
                self.guard.update_hash(fp)

        return restored

    def check_and_repair(self) -> Dict[str, Any]:
        """运行时检查: 校验→按需修复"""
        report = self.guard.verify_all()
        mode = self.controller.assess(report)

        if report["missing"] or report["mismatch"]:
            restored = self._attempt_recovery(report)
            report = self.guard.verify_all()
            mode = self.controller.assess(report)
        else:
            restored = 0

        return {
            "mode": mode,
            "integrity": {k: len(v) for k, v in report.items()},
            "restored": restored,
            "capabilities": self.controller.get_capabilities(),
        }

    def update_manifest(self, file_path: str):
        """文件更新后刷新清单哈希"""
        self.guard.update_hash(file_path)

    def get_health(self) -> Dict[str, Any]:
        """健康报告"""
        report = self.guard.verify_all()
        return {
            "mode": self.controller.mode,
            "files_ok": len(report["ok"]),
            "files_missing": len(report["missing"]),
            "files_mismatch": len(report["mismatch"]),
            "snapshots": len(self.snapshooter.list_snapshots()),
            "capabilities": self.controller.get_capabilities(),
        }


def enable_weight_checksum(weight_manager, enable: bool = True):
    """启用 WeightManager 的 checksum 字段"""
    import pickle

    original_save = weight_manager.save_weights

    def save_with_checksum(model_id, weights, metadata=None, format=None):
        if metadata is None:
            metadata = WeightMetadata(model_id=model_id)
        serialized = pickle.dumps(weights)
        metadata.checksum = hashlib.sha256(serialized).hexdigest()
        metadata.size_bytes = len(serialized)
        return original_save(model_id, weights, metadata, format)

    weight_manager.save_weights = save_with_checksum

    original_load = weight_manager.load_weights

    def load_with_verify(model_id, format=None):
        entry = original_load(model_id, format)
        if entry and entry.metadata and entry.metadata.checksum:
            serialized = pickle.dumps(entry.weights)
            current = hashlib.sha256(serialized).hexdigest()
            if current != entry.metadata.checksum:
                raise ValueError(
                    f"Weight checksum mismatch for {model_id}: "
                    f"expected {entry.metadata.checksum[:8]}..., got {current[:8]}..."
                )
        return entry

    weight_manager.load_weights = load_with_verify


def create_resilience_system(
    backup_root: str = "backups",
    weights_dir: str = None,
    data_dir: str = None,
) -> SystemResilience:
    """工厂函数——一键创建完整韧性系统"""
    resilience = SystemResilience(
        backup_root=backup_root,
        weights_dir=weights_dir,
        data_dir=data_dir,
    )
    return resilience


__all__ = [
    "IntegrityGuard",
    "Snapshooter",
    "DegradationController",
    "SystemResilience",
    "enable_weight_checksum",
    "create_resilience_system",
]
