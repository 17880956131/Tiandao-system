#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
天道系统数据完整性与恢复工具
针对云盘同步（如WPS云盘）可能造成的文件损坏问题
提供完整性校验、自动修复、数据导出导入功能
"""

import os
import json
import hashlib
import gzip
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import argparse


import logging
_logger = logging.getLogger(__name__)
class HashComputationError(Exception):
    """哈希计算异常"""
    pass


class ManifestLoadError(Exception):
    """清单加载异常"""
    pass


class BackupNotFoundError(Exception):
    """备份不存在异常"""
    pass


class FileHashService:
    """文件哈希计算服务"""

    def __init__(self, algorithm: str = 'sha256', chunk_size: int = 4096):
        self.algorithm = algorithm
        self.chunk_size = chunk_size
        self._cache = {}

    def compute_hash(self, filepath: Path) -> str:
        """计算单个文件的哈希值"""
        filepath_str = str(filepath)
        if filepath_str in self._cache:
            return self._cache[filepath_str]

        hash_func = hashlib.new(self.algorithm)

        try:
            self._update_hash_from_file(hash_func, filepath)
            result = hash_func.hexdigest()
            self._cache[filepath_str] = result
            return result
        except Exception as e:
            raise HashComputationError(f"无法计算文件哈希: {filepath}") from e

    def _update_hash_from_file(self, hash_func, filepath: Path):
        """根据文件类型更新哈希"""
        if filepath.suffix == '.gz':
            with gzip.open(filepath, 'rb') as f:
                for chunk in iter(lambda: f.read(self.chunk_size), b""):
                    hash_func.update(chunk)
        else:
            with open(filepath, 'rb') as f:
                for chunk in iter(lambda: f.read(self.chunk_size), b""):
                    hash_func.update(chunk)

    def compute_directory_hash(self, dirpath: Path,
                               file_patterns: Optional[List[str]] = None) -> Dict[str, str]:
        """计算目录中所有文件的哈希值"""
        results = {}
        for filepath in dirpath.rglob('*'):
            if filepath.is_file():
                if file_patterns and filepath.suffix not in file_patterns:
                    continue
                try:
                    rel_path = str(filepath.relative_to(dirpath))
                    results[rel_path] = self.compute_hash(filepath)
                except HashComputationError:
                    continue
        return results

    def clear_cache(self):
        """清空哈希缓存"""
        self._cache.clear()


class ManifestManager:
    """数据完整性清单管理器"""

    def __init__(self, manifest_path: Path, hash_service: FileHashService):
        self.manifest_path = manifest_path
        self.hash_service = hash_service

    def generate_manifest(self, files: List[Path],
                          base_dir: Optional[Path] = None) -> Dict[str, Any]:
        """生成文件清单"""
        manifest = {
            "version": "1.0",
            "generated_at": datetime.now().isoformat(),
            "files": {}
        }

        base_dir = base_dir or files[0].parent if files else Path.cwd()

        for filepath in files:
            try:
                file_hash = self.hash_service.compute_hash(filepath)
                rel_path = str(filepath.relative_to(base_dir))
                manifest["files"][rel_path] = {
                    "hash": file_hash,
                    "size": filepath.stat().st_size,
                    "modified": datetime.fromtimestamp(filepath.stat().st_mtime).isoformat()
                }
            except HashComputationError:
                continue

        return manifest

    def save_manifest(self, manifest: Dict[str, Any]) -> None:
        """保存清单到文件"""
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    def load_manifest(self) -> Optional[Dict[str, Any]]:
        """从文件加载清单"""
        if not self.manifest_path.exists():
            return None

        try:
            with open(self.manifest_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            raise ManifestLoadError(f"无法加载清单: {e}") from e


class BackupManager:
    """数据备份管理器"""

    def __init__(self, backup_dir: Path):
        self.backup_dir = backup_dir
        self.backup_dir.mkdir(parents=True, exist_ok=True)

    def create_backup(self, files: List[Path],
                      base_dir: Path,
                      name: Optional[str] = None) -> Path:
        """创建备份"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = name or f"backup_{timestamp}"
        backup_path = self.backup_dir / backup_name

        backup_path.mkdir(parents=True, exist_ok=True)

        for filepath in files:
            rel_path = filepath.relative_to(base_dir)
            dest_path = backup_path / rel_path
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(filepath, dest_path)

        self._save_backup_metadata(backup_path, files, base_dir)

        return backup_path

    def _save_backup_metadata(self, backup_path: Path,
                              files: List[Path], base_dir: Path):
        """保存备份元数据"""
        backup_info = {
            "name": backup_path.name,
            "created_at": datetime.now().isoformat(),
            "file_count": len(files),
            "files": [str(f.relative_to(base_dir)) for f in files]
        }

        with open(backup_path / "backup_info.json", 'w', encoding='utf-8') as f:
            json.dump(backup_info, f, indent=2, ensure_ascii=False)

    def _load_backup_metadata(self, backup_path: Path) -> Dict[str, Any]:
        """加载备份元数据"""
        info_path = backup_path / "backup_info.json"
        if info_path.exists():
            try:
                with open(info_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                _logger.debug("_load_backup_metadata 操作失败: %s", e)
        return {}

    def restore_backup(self, backup_name: str, target_dir: Path) -> bool:
        """从备份恢复"""
        backup_path = self.backup_dir / backup_name

        if not backup_path.exists():
            raise BackupNotFoundError(f"备份不存在: {backup_name}")

        metadata = self._load_backup_metadata(backup_path)

        for rel_path in metadata.get("files", []):
            src = backup_path / rel_path
            dest = target_dir / rel_path

            if src.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)

        return True

    def list_backups(self) -> List[Dict[str, Any]]:
        """列出所有备份"""
        backups = []

        if not self.backup_dir.exists():
            return backups

        for backup_dir in sorted(self.backup_dir.iterdir(),
                                key=lambda x: x.stat().st_mtime, reverse=True):
            if backup_dir.is_dir():
                metadata = self._load_backup_metadata(backup_dir)
                backups.append({
                    "name": backup_dir.name,
                    "created_at": metadata.get("created_at"),
                    "file_count": metadata.get("file_count", 0)
                })

        return backups


class DataIntegrityManager:
    """数据完整性管理器（重构版）"""

    def __init__(self, project_root: Optional[str] = None):
        self.project_root = Path(project_root) if project_root else Path.cwd()
        self.data_dir = self.project_root / "data"

        self.hash_service = FileHashService(algorithm='sha256')
        self.manifest_manager = ManifestManager(
            self.data_dir / "integrity_manifest.json",
            self.hash_service
        )
        self.backup_manager = BackupManager(self.data_dir / "backups" / "integrity")

        self.critical_paths = [
            "states/",
            "knowledge/",
            "params/",
            "process_flows/",
            "system_state/",
        ]

    def _collect_critical_files(self) -> List[Path]:
        """收集需要监控的关键文件"""
        files = []
        for pattern in self.critical_paths:
            search_dir = self.data_dir / pattern.rstrip('/')
            if not search_dir.exists():
                continue

            for filepath in search_dir.rglob('*'):
                if filepath.is_file() and filepath.suffix in ['.json', '.gz', '.db']:
                    files.append(filepath)
        return files

    def compute_file_hash(self, filepath: Path) -> str:
        """计算文件的SHA-256哈希值（保持向后兼容）"""
        try:
            return self.hash_service.compute_hash(filepath)
        except HashComputationError as e:
            print(f"  ⚠️  {e}")
            return ""

    def generate_manifest(self) -> Dict[str, Any]:
        """生成完整性清单（保持向后兼容）"""
        print("📋 生成数据完整性清单...")
        files = self._collect_critical_files()
        manifest = self.manifest_manager.generate_manifest(files, self.data_dir)
        manifest["project_root"] = str(self.project_root)
        return manifest

    def save_manifest(self, manifest: Optional[Dict] = None):
        """保存清单（保持向后兼容）"""
        if manifest is None:
            manifest = self.generate_manifest()

        self.manifest_manager.save_manifest(manifest)
        print(f"✅ 清单已保存到: {self.manifest_manager.manifest_path}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = self.backup_manager.backup_dir / f"manifest_{timestamp}.json"
        shutil.copy2(self.manifest_manager.manifest_path, backup_path)
        print(f"✅ 备份已保存到: {backup_path}")

    def load_manifest(self) -> Optional[Dict]:
        """加载清单（保持向后兼容）"""
        try:
            return self.manifest_manager.load_manifest()
        except ManifestLoadError as e:
            print(f"❌ {e}")
            return None

    def verify_integrity(self, verbose: bool = True) -> Tuple[List[str], List[str]]:
        """验证数据完整性"""
        if verbose:
            print("🔍 验证数据完整性...")

        manifest = self.load_manifest()
        if manifest is None:
            if verbose:
                print("⚠️  没有找到清单文件，无法验证")
            return [], []

        corrupted = []
        missing = []

        for rel_path, info in manifest["files"].items():
            filepath = self.data_dir / rel_path

            if not filepath.exists():
                if verbose:
                    print(f"❌ 缺失: {rel_path}")
                missing.append(rel_path)
                continue

            try:
                current_hash = self.hash_service.compute_hash(filepath)
                if current_hash != info["hash"]:
                    if verbose:
                        print(f"❌ 损坏: {rel_path}")
                    corrupted.append(rel_path)
                else:
                    if verbose:
                        print(f"✅ 正常: {rel_path}")
            except HashComputationError:
                if verbose:
                    print(f"❌ 无法计算: {rel_path}")
                corrupted.append(rel_path)

        if verbose:
            total_files = len(manifest['files'])
            print(f"\n📊 验证结果:")
            print(f"   正常文件: {total_files - len(corrupted) - len(missing)}")
            print(f"   损坏文件: {len(corrupted)}")
            print(f"   缺失文件: {len(missing)}")

        return corrupted, missing

    def create_smart_backup(self, name: Optional[str] = None):
        """创建智能备份（保持向后兼容）"""
        files = self._collect_critical_files()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = name or f"backup_{timestamp}"

        print(f"💾 创建智能备份: {backup_name}")

        backup_path = self.backup_manager.create_backup(files, self.data_dir, backup_name)
        print(f"✅ 备份完成，共 {len(files)} 个文件")

        return backup_path

    def restore_from_backup(self, backup_name: str):
        """从备份恢复（保持向后兼容）"""
        try:
            print(f"🔄 从备份恢复: {backup_name}")

            self.create_smart_backup("pre_restore_" + datetime.now().strftime("%Y%m%d_%H%M%S"))

            self.backup_manager.restore_backup(backup_name, self.data_dir)
            print("✅ 恢复完成")
            return True
        except BackupNotFoundError as e:
            print(f"❌ {e}")
            return False

    def list_backups(self):
        """列出所有备份（保持向后兼容）"""
        print("📦 可用备份:")

        backups = self.backup_manager.list_backups()

        if not backups:
            print("  没有备份")
            return

        for i, backup in enumerate(backups, 1):
            time_str = backup.get("created_at", "")
            if time_str:
                try:
                    dt = datetime.fromisoformat(time_str)
                    time_str = dt.strftime("%Y-%m-%d %H:%M:%S")
                except Exception as e:
                    _logger.debug("list_backups 操作失败: %s", e)
            file_count = backup.get("file_count", "?")
            print(f"  {i}. {backup['name']} - {time_str} ({file_count} 文件)")


def main():
    parser = argparse.ArgumentParser(description="天道系统数据完整性与恢复工具")
    parser.add_argument("command", choices=["check", "backup", "restore", "list", "manifest"],
                       help="命令: check(检查), backup(备份), restore(恢复), list(列表), manifest(生成清单)")
    parser.add_argument("--name", help="备份名称（用于backup/restore）")
    parser.add_argument("--root", help="项目根目录路径")

    args = parser.parse_args()

    manager = DataIntegrityManager(args.root)

    if args.command == "check":
        manager.verify_integrity()
    elif args.command == "backup":
        manager.create_smart_backup(args.name)
        manager.save_manifest()
    elif args.command == "restore":
        if args.name:
            manager.restore_from_backup(args.name)
        else:
            print("❌ 请指定要恢复的备份名称，使用 --name 参数")
            manager.list_backups()
    elif args.command == "list":
        manager.list_backups()
    elif args.command == "manifest":
        manager.save_manifest()


if __name__ == "__main__":
    main()