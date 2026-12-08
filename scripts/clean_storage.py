
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
天道系统存储清理工具

清理旧的权重文件、检查点、日志等，释放磁盘空间。
支持分级清理策略，避免误删重要数据。
"""

import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple
import argparse
import json


import logging
_logger = logging.getLogger(__name__)
class StorageCleaner:
    """存储清理器"""
    
    def __init__(self, project_root: str = None):
        self.project_root = Path(project_root) if project_root else Path.cwd()
        self.data_dir = self.project_root / "data"
        
        # 清理规则
        self.rules = {
            # 目录清理规则
            "directories": {
                "temp": {
                    "path": "data/temp/",
                    "max_age_days": 1,
                    "description": "临时文件（1天前清理）"
                },
                "cache": {
                    "path": "data/cache/",
                    "max_age_days": 7,
                    "description": "缓存文件（7天前清理）"
                },
                "logs": {
                    "path": "data/logs/",
                    "max_age_days": 14,
                    "keep_count": 5,
                    "description": "日志文件（14天前清理，保留最近5个）"
                },
                "versions": {
                    "path": "data/versions/",
                    "max_age_days": 30,
                    "keep_count": 10,
                    "description": "版本快照（30天前清理，保留最近10个）"
                },
                "backups_integrity": {
                    "path": "data/backups/integrity/",
                    "max_age_days": 7,
                    "keep_count": 5,
                    "description": "完整性备份（7天前清理，保留最近5个）"
                },
            },
            
            # 文件扩展名清理规则
            "extensions": {
                ".tmp": {
                    "max_age_days": 1,
                    "description": "临时文件"
                },
                ".temp": {
                    "max_age_days": 1,
                    "description": "临时文件"
                },
                ".log": {
                    "max_age_days": 14,
                    "keep_count": 5,
                    "description": "日志文件"
                },
                ".pyc": {
                    "max_age_days": 0,
                    "description": "Python字节码（立即清理）"
                },
                ".pyo": {
                    "max_age_days": 0,
                    "description": "Python优化字节码（立即清理）"
                },
            },
            
            # 权重文件清理规则
            "weights": {
                "patterns": ["*.npy", "*.npz", "*.pkl", "*.pth", "*.pt"],
                "max_age_days": 30,
                "keep_count": 10,
                "keep_best": 5,
                "description": "权重文件（保留最近的、最好的）"
            },
            
            # 检查点清理规则
            "checkpoints": {
                "path": "data/checkpoints/",
                "max_age_days": 30,
                "keep_count": 5,
                "keep_best": 3,
                "description": "检查点（保留最好的5个）"
            },
        }
        
        # 统计信息
        self.stats = {
            "files_scanned": 0,
            "files_deleted": 0,
            "bytes_freed": 0,
            "errors": [],
        }
    
    def format_size(self, size_bytes: int) -> str:
        """格式化文件大小"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.2f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.2f} TB"
    
    def get_file_age_days(self, filepath: Path) -> float:
        """获取文件年龄（天）"""
        mtime = filepath.stat().st_mtime
        age_seconds = time.time() - mtime
        return age_seconds / (24 * 3600)
    
    def scan_directory(self, pattern: str = "*", recursive: bool = True) -> List[Path]:
        """扫描目录获取文件列表"""
        path = self.data_dir / pattern
        if recursive:
            return list(path.rglob("*"))
        else:
            return list(path.glob("*"))
    
    def clean_by_extension(self, extension: str, max_age_days: int = 0,
                          keep_count: int = 0) -> Tuple[int, int]:
        """按扩展名清理文件"""
        files_deleted = 0
        bytes_freed = 0
        
        pattern = f"**/*{extension}"
        for filepath in self.data_dir.rglob(pattern):
            if not filepath.is_file():
                continue
            
            self.stats["files_scanned"] += 1
            age_days = self.get_file_age_days(filepath)
            
            # 检查是否应该删除
            should_delete = False
            
            if max_age_days == 0:
                # 立即删除（如 .pyc）
                should_delete = True
            elif age_days > max_age_days:
                # 超过最大年龄
                if keep_count > 0:
                    # 保留最新的N个
                    all_files = sorted(
                        [f for f in self.data_dir.rglob(pattern) if f.is_file()],
                        key=lambda f: f.stat().st_mtime,
                        reverse=True
                    )
                    if filepath not in all_files[:keep_count]:
                        should_delete = True
                else:
                    should_delete = True
            
            if should_delete:
                try:
                    size = filepath.stat().st_size
                    filepath.unlink()
                    files_deleted += 1
                    bytes_freed += size
                    print(f"  🗑️  删除: {filepath.relative_to(self.project_root)} ({self.format_size(size)})")
                except Exception as e:
                    self.stats["errors"].append(f"删除失败 {filepath}: {e}")
        
        self.stats["files_deleted"] += files_deleted
        self.stats["bytes_freed"] += bytes_freed
        
        return files_deleted, bytes_freed
    
    def clean_weights(self, max_age_days: int = 30, keep_count: int = 10) -> Tuple[int, int]:
        """清理权重文件"""
        files_deleted = 0
        bytes_freed = 0
        
        print("\n📦 清理权重文件...")
        
        for ext in [".npy", ".npz", ".pkl", ".pth", ".pt"]:
            pattern = f"**/*{ext}"
            
            # 收集所有权重文件
            all_files = []
            for filepath in self.data_dir.rglob(pattern):
                if filepath.is_file():
                    # 排除特殊目录
                    if "cloud_sync" in filepath.parts:
                        continue
                    all_files.append(filepath)
            
            if not all_files:
                continue
            
            # 按修改时间排序（最新的在前）
            all_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
            
            # 确定要保留的文件
            files_to_keep = set(all_files[:keep_count])
            
            # 删除旧文件
            for filepath in all_files[keep_count:]:
                age_days = self.get_file_age_days(filepath)
                
                if age_days > max_age_days:
                    try:
                        size = filepath.stat().st_size
                        filepath.unlink()
                        files_deleted += 1
                        bytes_freed += size
                        print(f"  🗑️  删除旧权重: {filepath.name} ({age_days:.1f}天前)")
                    except Exception as e:
                        self.stats["errors"].append(f"删除失败 {filepath}: {e}")
        
        self.stats["files_deleted"] += files_deleted
        self.stats["bytes_freed"] += bytes_freed
        
        print(f"  权重清理完成: 删除{files_deleted}个文件，释放{self.format_size(bytes_freed)}")
        return files_deleted, bytes_freed
    
    def clean_directory(self, dir_path: str, max_age_days: int = 7,
                       keep_count: int = 0) -> Tuple[int, int]:
        """清理目录中的旧文件"""
        files_deleted = 0
        bytes_freed = 0
        
        full_path = self.project_root / dir_path
        if not full_path.exists():
            return 0, 0
        
        # 收集所有文件
        all_files = [f for f in full_path.iterdir() if f.is_file()]
        
        if not all_files:
            return 0, 0
        
        # 按修改时间排序
        all_files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        
        # 确定保留的文件
        if keep_count > 0:
            files_to_keep = set(all_files[:keep_count])
        else:
            files_to_keep = set()
        
        # 删除旧文件
        for filepath in all_files:
            age_days = self.get_file_age_days(filepath)
            
            should_delete = False
            if filepath in files_to_keep:
                should_delete = False
            elif keep_count == 0 and age_days > max_age_days:
                should_delete = True
            
            if should_delete:
                try:
                    size = filepath.stat().st_size
                    filepath.unlink()
                    files_deleted += 1
                    bytes_freed += size
                    print(f"  🗑️  删除: {filepath.name} ({age_days:.1f}天前)")
                except Exception as e:
                    self.stats["errors"].append(f"删除失败 {filepath}: {e}")
        
        return files_deleted, bytes_freed
    
    def clean_checkpoints(self, max_age_days: int = 30,
                         keep_count: int = 5) -> Tuple[int, int]:
        """清理检查点文件"""
        return self.clean_directory("data/checkpoints", max_age_days, keep_count)
    
    def clean_logs(self, max_age_days: int = 14,
                   keep_count: int = 5) -> Tuple[int, int]:
        """清理日志文件"""
        files_deleted = 0
        bytes_freed = 0
        
        for log_dir in ["data/logs", "logs"]:
            f_del, b_free = self.clean_directory(log_dir, max_age_days, keep_count)
            files_deleted += f_del
            bytes_freed += b_free
        
        return files_deleted, bytes_freed
    
    def clean_temp_files(self) -> Tuple[int, int]:
        """清理临时文件"""
        return self.clean_by_extension(".tmp", max_age_days=0) + \
               self.clean_by_extension(".temp", max_age_days=0) + \
               self.clean_by_extension(".pyc", max_age_days=0) + \
               self.clean_by_extension(".pyo", max_age_days=0)
    
    def clean_all(self, aggressive: bool = False) -> Dict:
        """执行全部清理"""
        print("="*70)
        print("🧹 天道系统存储清理工具")
        print("="*70)
        print(f"项目目录: {self.project_root}")
        print(f"清理模式: {'激进' if aggressive else '保守'}")
        print("="*70)
        
        start_time = time.time()
        
        # 重置统计
        self.stats = {
            "files_scanned": 0,
            "files_deleted": 0,
            "bytes_freed": 0,
            "errors": [],
        }
        
        # 1. 清理临时文件（立即删除）
        print("\n📄 清理临时文件...")
        self.clean_temp_files()
        
        # 2. 清理权重文件
        max_age = 7 if aggressive else 30
        keep_count = 3 if aggressive else 10
        self.clean_weights(max_age_days=max_age, keep_count=keep_count)
        
        # 3. 清理检查点
        max_age = 7 if aggressive else 30
        keep_count = 3 if aggressive else 5
        self.clean_checkpoints(max_age_days=max_age, keep_count=keep_count)
        
        # 4. 清理日志
        max_age = 7 if aggressive else 14
        keep_count = 3 if aggressive else 5
        self.clean_logs(max_age_days=max_age, keep_count=keep_count)
        
        # 5. 清理缓存
        print("\n💾 清理缓存目录...")
        self.clean_directory("data/cache", max_age_days=7)
        
        # 6. 清理版本快照
        print("\n📸 清理版本快照...")
        self.clean_directory("data/versions", max_age_days=30, keep_count=10)
        
        # 清理空目录
        print("\n📂 清理空目录...")
        self._clean_empty_directories()
        
        # 输出统计
        elapsed_time = time.time() - start_time
        print("\n" + "="*70)
        print("📊 清理统计")
        print("="*70)
        print(f"  扫描文件数: {self.stats['files_scanned']}")
        print(f"  删除文件数: {self.stats['files_deleted']}")
        print(f"  释放空间: {self.format_size(self.stats['bytes_freed'])}")
        print(f"  耗时: {elapsed_time:.2f}秒")
        
        if self.stats['errors']:
            print(f"\n⚠️  错误数: {len(self.stats['errors'])}")
            for error in self.stats['errors'][:5]:
                print(f"  - {error}")
        
        print("="*70)
        
        return self.stats
    
    def _clean_empty_directories(self):
        """清理空目录"""
        for dirpath, dirnames, filenames in os.walk(self.data_dir, topdown=False):
            for dirname in dirnames:
                dir_full = os.path.join(dirpath, dirname)
                try:
                    if not os.listdir(dir_full):  # 目录为空
                        os.rmdir(dir_full)
                        print(f"  🗂️  删除空目录: {os.path.relpath(dir_full, self.project_root)}")
                except Exception as e:
                    _logger.debug("_clean_empty_directories 操作失败: %s", e)  # 忽略无法删除的目录
    
    def get_storage_usage(self) -> Dict:
        """获取存储使用情况"""
        usage = {}
        
        # 统计主要目录
        important_dirs = [
            "data/checkpoints",
            "data/models",
            "data/weights",
            "data/local_fast",
            "data/local_backup",
            "data/cloud_sync",
            "data/knowledge",
            "data/states",
        ]
        
        print("\n📊 存储使用情况")
        print("-"*70)
        
        total_size = 0
        for dir_path in important_dirs:
            full_path = self.project_root / dir_path
            if not full_path.exists():
                continue
            
            size = sum(f.stat().st_size for f in full_path.rglob("*") if f.is_file())
            total_size += size
            
            if size > 0:
                print(f"  {dir_path:<30} {self.format_size(size):>15}")
                usage[dir_path] = size
        
        print("-"*70)
        print(f"  {'总计':<30} {self.format_size(total_size):>15}")
        print("="*70)
        
        return usage


def main():
    parser = argparse.ArgumentParser(description="天道系统存储清理工具")
    parser.add_argument("--mode", choices=["safe", "aggressive"], default="safe",
                       help="清理模式: safe(保守) 或 aggressive(激进)")
    parser.add_argument("--scan-only", action="store_true",
                       help="仅扫描，不实际删除")
    parser.add_argument("--usage", action="store_true",
                       help="显示存储使用情况")
    
    args = parser.parse_args()
    
    cleaner = StorageCleaner()
    
    if args.usage:
        cleaner.get_storage_usage()
        return
    
    if args.scan_only:
        print("🔍 扫描模式，不执行删除")
        # 可以在这里添加扫描功能
        cleaner.get_storage_usage()
        return
    
    # 执行清理
    aggressive = (args.mode == "aggressive")
    cleaner.clean_all(aggressive=aggressive)


if __name__ == "__main__":
    main()
