
# -*- coding: utf-8 -*-
"""
异步存储管理器 - 解决云盘同步问题

核心功能：
1. 异步保存：不阻塞主循环
2. 分级存储：本地SSD高速 + 云盘备份
3. 权重版本控制：哈希命名 + 自动清理
4. 网络容错：临时文件 + 重试机制
5. 本地缓存：云盘同步前先存本地
"""
from common.L2_0_tools.tools_core.tool_base import ToolBase

import hashlib
import json
import pickle
import shutil
import threading
import time
from pathlib import Path
from queue import Queue, Empty
from typing import Any, Callable, Dict, List, Optional
import numpy as np

from ._types import SaveRequest, StorageTier, WeightVersion


import logging
_logger = logging.getLogger(__name__)
class AsyncStorageManager(ToolBase):
    """异步存储管理器"""
    
    def __init__(
        self,
        project_root: Optional[str] = None,
        local_fast_dir: Optional[str] = None,
        local_backup_dir: Optional[str] = None,
        cloud_dir: Optional[str] = None,
        max_queue_size: int = 100,
        save_interval: float = 10.0,  # 每10秒批量保存一次
        max_versions: int = 10,
    ):
        self.project_root = Path(project_root) if project_root else Path.cwd()
        
        # 配置存储路径
        self.local_fast_dir = Path(local_fast_dir) if local_fast_dir else \
            self.project_root / "data" / "local_fast"
        self.local_backup_dir = Path(local_backup_dir) if local_backup_dir else \
            self.project_root / "data" / "local_backup"
        self.cloud_dir = Path(cloud_dir) if cloud_dir else \
            self.project_root / "data" / "cloud_sync"
        
        # 确保目录存在
        for d in [self.local_fast_dir, self.local_backup_dir, self.cloud_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        # 异步队列
        self.save_queue: Queue[SaveRequest] = Queue(maxsize=max_queue_size)
        self.worker_thread: Optional[threading.Thread] = None
        self.running = False
        
        # 配置
        self.save_interval = save_interval
        self.max_versions = max_versions
        
        # 版本管理
        self.versions: Dict[str, List[WeightVersion]] = {}
        self._load_version_index()
        
        # 统计
        self.stats = {
            "total_saves": 0,
            "successful_saves": 0,
            "failed_saves": 0,
            "bytes_saved": 0,
        }
    
    def _get_version_index_path(self) -> Path:
        return self.local_fast_dir / ".version_index.json"
        
    def _save_version_index(self):
        """保存版本索引"""
        idx_path = self._get_version_index_path()
        data = {}
        for key, versions in self.versions.items():
            data[key] = []
            for v in versions:
                # 转换为可序列化的格式
                version_dict = {}
                for k in v.__dataclass_fields__:
                    val = getattr(v, k)
                    if isinstance(val, StorageTier):
                        val = val.value  # 枚举转字符串
                    version_dict[k] = val
                data[key].append(version_dict)
        
        with open(idx_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def _load_version_index(self):
        """加载版本索引"""
        idx_path = self._get_version_index_path()
        if not idx_path.exists():
            return
        
        try:
            with open(idx_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for key, versions in data.items():
                    self.versions[key] = []
                    for v_dict in versions:
                        # 转换字符串回枚举
                        if 'tier' in v_dict and isinstance(v_dict['tier'], str):
                            v_dict['tier'] = StorageTier(v_dict['tier'])
                        self.versions[key].append(WeightVersion(**v_dict))
        except Exception as e:
            print(f"⚠️  加载版本索引失败: {e}")
    
    def _compute_hash(self, data: Any) -> str:
        """计算数据的哈希值"""
        try:
            if isinstance(data, np.ndarray):
                data_bytes = data.tobytes()
            elif isinstance(data, bytes):
                data_bytes = data
            else:
                data_bytes = pickle.dumps(data)
            return hashlib.sha256(data_bytes).hexdigest()[:16]  # 取前16位
        except Exception:
            return f"{int(time.time() * 1000):x}"
    
    def _save_with_retry(
        self,
        data: Any,
        full_path: Path,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> bool:
        """带重试机制的保存"""
        temp_path = full_path.with_suffix('.tmp')
        
        for attempt in range(max_retries):
            try:
                # 先保存到临时文件
                if full_path.suffix == '.npy':
                    np.save(temp_path, data)
                elif full_path.suffix == '.npz':
                    if isinstance(data, dict):
                        np.savez_compressed(temp_path, **data)
                    else:
                        np.savez_compressed(temp_path, data=data)
                elif full_path.suffix in ['.pkl', '.pickle']:
                    with open(temp_path, 'wb') as f:
                        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
                elif full_path.suffix == '.json':
                    with open(temp_path, 'w', encoding='utf-8') as f:
                        json.dump(data, f, ensure_ascii=False, indent=2)
                else:
                    # 其他格式直接写入
                    with open(temp_path, 'wb') as f:
                        if isinstance(data, bytes):
                            f.write(data)
                        else:
                            f.write(str(data).encode('utf-8'))
                
                # 原子重命名
                shutil.move(str(temp_path), str(full_path))
                return True
                
            except Exception as e:
                print(f"⚠️  保存失败 (尝试 {attempt+1}/{max_retries}): {e}")
                if temp_path.exists():
                    temp_path.unlink(missing_ok=True)
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (2 ** attempt))  # 指数退避
        
        return False
    
    def _worker_loop(self):
        """工作线程主循环"""
        last_batch_time = time.time()
        
        while self.running:
            try:
                # 等待任务或超时
                request: Optional[SaveRequest] = None
                try:
                    request = self.save_queue.get(timeout=0.5)
                except Empty as e:
                    _logger.debug("_worker_loop 操作失败: %s", e)
                
                current_time = time.time()
                should_process = request is not None
                should_process |= (current_time - last_batch_time) > self.save_interval
                
                if should_process:
                    if request:
                        self._process_request(request)
                    
                    # 定期将本地数据同步到备份
                    if (current_time - last_batch_time) > self.save_interval:
                        self._sync_local_to_backup()
                        last_batch_time = current_time
                
            except Exception as e:
                print(f"❌ 存储工作线程错误: {e}")
                import traceback
                traceback.print_exc()
    
    def _process_request(self, request: SaveRequest):
        """处理单个保存请求"""
        self.stats["total_saves"] += 1
        
        try:
            # 生成文件名（包含时间和哈希）
            data_hash = self._compute_hash(request.data)
            timestamp_str = time.strftime("%Y%m%d_%H%M%S")
            base_name = Path(request.path).stem
            ext = Path(request.path).suffix or '.pkl'
            
            if base_name:
                filename = f"{base_name}_{timestamp_str}_{data_hash}{ext}"
            else:
                filename = f"{timestamp_str}_{data_hash}{ext}"
            
            # 根据存储层级选择保存位置
            if request.tier == StorageTier.LOCAL_FAST:
                save_dir = self.local_fast_dir
            elif request.tier == StorageTier.LOCAL_BACKUP:
                save_dir = self.local_backup_dir
            else:  # CLOUD
                save_dir = self.cloud_dir
            
            save_dir.mkdir(parents=True, exist_ok=True)
            full_path = save_dir / filename
            
            # 保存
            success = self._save_with_retry(request.data, full_path)
            
            if success:
                self.stats["successful_saves"] += 1
                self.stats["bytes_saved"] += full_path.stat().st_size
                
                # 记录版本
                version = WeightVersion(
                    version_id=data_hash,
                    path=str(full_path.relative_to(self.project_root)),
                    tier=request.tier,
                    timestamp=request.timestamp,
                    metadata=request.metadata,
                    file_size=full_path.stat().st_size,
                    is_cloud_synced=(request.tier == StorageTier.CLOUD),
                )
                
                key = request.path or "default"
                if key not in self.versions:
                    self.versions[key] = []
                self.versions[key].append(version)
                
                # 清理旧版本
                self._cleanup_old_versions(key)
                
                # 回调
                if request.callback:
                    try:
                        request.callback(True, full_path)
                    except Exception as e:
                        _logger.debug("_process_request 操作失败: %s", e)
                
                # 低优先级数据自动同步到备份
                if request.tier == StorageTier.LOCAL_FAST and request.priority < 5:
                    self._promote_to_backup(full_path, request)
                
                print(f"✅ 已保存: {full_path}")
            else:
                self.stats["failed_saves"] += 1
                if request.callback:
                    try:
                        request.callback(False, None)
                    except Exception as e:
                        _logger.debug("_process_request 操作失败: %s", e)
        
        except Exception as e:
            print(f"❌ 处理保存请求失败: {e}")
            self.stats["failed_saves"] += 1
    
    def _cleanup_old_versions(self, key: str):
        """清理旧版本"""
        if key not in self.versions:
            return
        
        versions = self.versions[key]
        if len(versions) > self.max_versions:
            # 保留最新的max_versions个
            versions.sort(key=lambda v: -v.timestamp)
            to_delete = versions[self.max_versions:]
            self.versions[key] = versions[:self.max_versions]
            
            # 删除文件
            for v in to_delete:
                try:
                    path = self.project_root / v.path
                    if path.exists():
                        path.unlink()
                        print(f"🗑️  已删除旧版本: {path.name}")
                except Exception as e:
                    print(f"⚠️  删除旧版本失败: {e}")
            
            self._save_version_index()
    
    def _promote_to_backup(self, fast_path: Path, request: SaveRequest):
        """将本地高速存储的数据提升到备份层"""
        try:
            backup_path = self.local_backup_dir / fast_path.name
            shutil.copy2(fast_path, backup_path)
            
            # 更新版本信息
            key = request.path or "default"
            for v in self.versions.get(key, []):
                if Path(v.path).name == fast_path.name:
                    v.tier = StorageTier.LOCAL_BACKUP
                    self._save_version_index()
                    break
        except Exception as e:
            print(f"⚠️  同步到备份失败: {e}")
    
    def _sync_local_to_backup(self):
        """将本地高速数据同步到备份（增量：仅复制 fast 中存在、
        backup 缺失或更新的文件；与 _promote_to_backup 的 copy2 风格一致）"""
        try:
            if not self.local_fast_dir.is_dir() or not self.local_backup_dir.is_dir():
                return
            copied = 0
            for src in self.local_fast_dir.iterdir():
                if not src.is_file() or src.name.startswith("."):
                    continue
                dst = self.local_backup_dir / src.name
                try:
                    if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
                        shutil.copy2(src, dst)
                        copied += 1
                except OSError:
                    continue  # 单个文件失败不影响整批同步
            self.stats["syncs_to_backup"] = self.stats.get("syncs_to_backup", 0) + 1
            self.stats["sync_copied"] = self.stats.get("sync_copied", 0) + copied
        except Exception as e:
            print(f"⚠️  同步到备份失败: {e}")
    
    def start(self):
        """启动异步存储管理器"""
        if self.running:
            return
        
        self.running = True
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()
        print("🚀 异步存储管理器已启动")
    
    def stop(self, wait: bool = True):
        """停止异步存储管理器"""
        self.running = False
        
        if wait and self.worker_thread:
            self.worker_thread.join(timeout=5.0)
        
        self._save_version_index()
        print("🛑 异步存储管理器已停止")
    
    def save_async(
        self,
        data: Any,
        path: str,
        tier: StorageTier = StorageTier.LOCAL_FAST,
        metadata: Optional[Dict] = None,
        priority: int = 5,
        callback: Optional[Callable] = None,
    ):
        """异步保存数据"""
        if not self.running:
            self.start()
        
        request = SaveRequest(
            data=data,
            path=path,
            tier=tier,
            metadata=metadata or {},
            priority=priority,
            callback=callback,
        )
        
        try:
            self.save_queue.put(request, block=False)
        except Exception:
            print("⚠️  保存队列已满，降级为同步保存")
            self._process_request(request)
    
    def save_sync(
        self,
        data: Any,
        path: str,
        tier: StorageTier = StorageTier.LOCAL_FAST,
        metadata: Optional[Dict] = None,
    ) -> Optional[Path]:
        """同步保存数据（紧急情况使用）"""
        request = SaveRequest(
            data=data,
            path=path,
            tier=tier,
            metadata=metadata or {},
        )
        
        # 临时禁用队列处理，直接处理
        old_running = self.running
        self.running = False
        self._process_request(request)
        self.running = old_running
        
        # 查找保存的文件
        key = path or "default"
        if key in self.versions and self.versions[key]:
            return self.project_root / self.versions[key][-1].path
        return None
    
    def load_latest(
        self,
        path: str,
        tier_preference: Optional[StorageTier] = None,
    ) -> Optional[Any]:
        """加载最新版本"""
        key = path or "default"
        if key not in self.versions or not self.versions[key]:
            return None
        
        versions = sorted(self.versions[key], key=lambda v: -v.timestamp)
        
        for v in versions:
            if tier_preference and v.tier != tier_preference:
                continue
            
            full_path = self.project_root / v.path
            if full_path.exists():
                try:
                    if full_path.suffix == '.npy':
                        return np.load(full_path, mmap_mode='r')
                    elif full_path.suffix == '.npz':
                        data = np.load(full_path)
                        if 'data' in data:
                            return data['data']
                        return dict(data)
                    elif full_path.suffix in ['.pkl', '.pickle']:
                        with open(full_path, 'rb') as f:
                            return pickle.load(f)
                    elif full_path.suffix == '.json':
                        with open(full_path, 'r', encoding='utf-8') as f:
                            return json.load(f)
                except Exception as e:
                    print(f"⚠️  加载版本失败: {e}")
        
        return None
    
    def promote_to_cloud(self, path: str, version_id: Optional[str] = None):
        """将指定版本提升到云盘层"""
        key = path or "default"
        if key not in self.versions:
            return
        
        versions = self.versions[key]
        target_version = None
        
        if version_id:
            for v in versions:
                if v.version_id == version_id:
                    target_version = v
                    break
        elif versions:
            target_version = versions[-1]
        
        if target_version and not target_version.is_cloud_synced:
            src_path = self.project_root / target_version.path
            cloud_path = self.cloud_dir / src_path.name
            
            try:
                shutil.copy2(src_path, cloud_path)
                target_version.is_cloud_synced = True
                target_version.tier = StorageTier.CLOUD
                target_version.path = str(cloud_path.relative_to(self.project_root))
                self._save_version_index()
                print(f"☁️  已同步到云盘: {cloud_path.name}")
            except Exception as e:
                print(f"❌ 同步到云盘失败: {e}")
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            **self.stats,
            "queue_size": self.save_queue.qsize(),
            "total_versions": sum(len(v) for v in self.versions.values()),
            "running": self.running,
        }


# 全局单例
_default_manager: Optional[AsyncStorageManager] = None


def get_storage_manager() -> AsyncStorageManager:
    """获取全局存储管理器"""
    global _default_manager
    if _default_manager is None:
        _default_manager = AsyncStorageManager()
    return _default_manager


def init_storage_manager(**kwargs):
    """初始化全局存储管理器"""
    global _default_manager
    _default_manager = AsyncStorageManager(**kwargs)
    return _default_manager
